"""Does more varied training data fix the viewpoint shortcut?

The same three models are trained on three training sets of about 100 images per class:
    kth    100 + 100 from KTH (25 people, standers face the camera, walkers side-on)
    jaad   88 standing + 100 walking from JAAD (148 different people, every angle)
    mix    50 + 50 from each

Each is tested on two sets it never trained on:
    jaad_test   422 images, 255 people, 106 JAAD test videos (JAAD's own split)
    commons     90 images from the 7 Wikimedia Commons clips

The final training set was fixed before running this (mix), so the test sets are not used
to pick it. Scores are balanced accuracy (the mean of standing accuracy and walking accuracy),
because the JAAD test has more walkers than standers. 95% intervals come from resampling
people (JAAD) or images (Commons) 2,000 times.

Outputs: reports/data_comparison.md, reports/data_comparison.json,
models/<model>_<set>_seed*.pt (pose and DINOv3 heads)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.models import DinoEncoder, Head  # noqa: E402
from scripts.train_eval import DinoProbe, MobileNet, PoseMLP, load, prepare, subset  # noqa: E402

FINAL_SET = "mix"          # chosen before testing
SEED = 0
REPORTS, MODELS = ROOT / "reports", ROOT / "models"


def balanced(y, p) -> float:
    pred = p >= 0.5
    return float(np.mean([(pred[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))


def per_class(y, p) -> tuple[float, float]:
    pred = p >= 0.5
    return float((~pred[y == 0]).mean()), float(pred[y == 1].mean())


def boot_ci(y, p, groups, n=2000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    uniq = np.unique(g)
    idx = {u: np.where(g == u)[0] for u in uniq}
    vals = []
    for _ in range(n):
        take = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        if len(set(y[take])) == 2:
            vals.append(balanced(y[take], p[take]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def make_sets(kth: dict, jaad: dict, rng) -> dict:
    """Index lists into the combined pool for each training set."""
    nk = len(kth["y"])
    sets = {"kth": np.arange(nk), "jaad": nk + np.arange(len(jaad["y"]))}
    mix = []
    for c in (0, 1):
        k = np.where(kth["y"] == c)[0]
        j = np.where(jaad["y"] == c)[0]
        # balanced across KTH people: 2 of each person's 4 scenes
        kdf = kth["df"].iloc[k]
        kpick = kdf.groupby("person", group_keys=False).apply(lambda g: g.sample(2, random_state=SEED)).index
        mix += list(kpick)
        mix += list(nk + rng.choice(j, min(50, len(j)), replace=False))
    sets["mix"] = np.array(sorted(mix))
    return sets


def concat(a: dict, b: dict) -> dict:
    out = {}
    for k in a:
        if k == "df":
            out[k] = pd.concat([a[k], b[k]], ignore_index=True)
        elif isinstance(a[k], list):
            out[k] = a[k] + b[k]
        else:
            out[k] = np.concatenate([a[k], b[k]])
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    tqdm.write("Loading images and encoding DINOv3 features ...")
    dino = DinoEncoder()
    kth = prepare(*load("kth"), dino)
    jaad = prepare(*load("jaad_train"), dino)
    tests = {"jaad_test": prepare(*load("jaad_test"), dino), "commons": prepare(*load("stock_test"), dino)}
    pool = concat(kth, jaad)
    # folds: KTH by person (0-4), JAAD by video (0-4); they never share people
    pool["df"]["cvfold"] = pool["df"]["fold"].astype(int)
    sets = make_sets(kth, jaad, rng)

    methods = [(PoseMLP("pose_legs"), [0, 1, 2]), (DinoProbe(), [0, 1, 2]), (MobileNet("crops"), [0])]
    results, rows = {}, []
    bar = tqdm(total=len(sets) * len(methods), desc="Overall", unit="job")
    for sname, idx in sets.items():
        tr_all = subset(pool, idx)
        counts = tr_all["df"].label.value_counts().to_dict()
        for m, seeds in methods:
            bar.set_postfix_str(f"{m.name} on {sname}")
            # cross-validation inside the training set
            folds = tr_all["df"].cvfold.values
            cv = []
            for f in sorted(set(folds)):
                tr, te = subset(tr_all, np.where(folds != f)[0]), subset(tr_all, np.where(folds == f)[0])
                p = np.mean([m.predict(m.fit(tr, s), te) for s in seeds], axis=0)
                cv.append(balanced(te["y"], p))
            fitted = [m.fit(tr_all, s) for s in seeds]
            r = {"train_counts": counts, "cv": [float(np.mean(cv)), float(np.std(cv))]}
            for tname, te in tests.items():
                p = np.mean([m.predict(h, te) for h in fitted], axis=0)
                groups = te["df"].ped.values if tname == "jaad_test" else np.arange(len(p))
                st, wk = per_class(te["y"], p)
                r[tname] = {"balanced": balanced(te["y"], p), "ci95": boot_ci(te["y"], p, groups),
                            "standing_acc": st, "walking_acc": wk}
                pd.DataFrame({"id": te["df"].id, "y": te["y"], "p_walking": p}).to_csv(
                    REPORTS / "predictions" / f"cmp_{m.name}_{sname}_{tname}.csv", index=False)
            results[f"{m.name}|{sname}"] = r
            if isinstance(fitted[0], Head):
                for s, h in zip(seeds, fitted):
                    h.save(MODELS / f"{m.name}_{sname}_seed{s}.pt")
            j, c = r["jaad_test"], r["commons"]
            tqdm.write(f"  {m.name:14} trained on {sname:4}: CV {100 * r['cv'][0]:.1f}% | JAAD test "
                       f"{100 * j['balanced']:.1f}% [{100 * j['ci95'][0]:.0f}-{100 * j['ci95'][1]:.0f}] | "
                       f"Commons {100 * c['balanced']:.1f}% [{100 * c['ci95'][0]:.0f}-{100 * c['ci95'][1]:.0f}]")
            rows.append((m.name, sname, r))
            bar.update()
    bar.close()

    (REPORTS / "data_comparison.json").write_text(json.dumps({"final_set": FINAL_SET, "results": results}, indent=1))
    pct = lambda v: f"{100 * v:.1f}%"
    ci = lambda d: f"{pct(d['balanced'])} ({100 * d['ci95'][0]:.0f}–{100 * d['ci95'][1]:.0f})"
    lines = ["Balanced accuracy, 95% interval in brackets. Every training set has about 100 images per class.", "",
             "| Model | Trained on | CV inside training set | JAAD test (422 images, 255 people) | Commons clips (90 images) |",
             "|---|---|---|---|---|"]
    for name, sname, r in rows:
        lines.append(f"| {name} | {sname} | {pct(r['cv'][0])} | {ci(r['jaad_test'])} | {ci(r['commons'])} |")
    lines += ["", "Standing / walking accuracy on the JAAD test", "", "| Model | Trained on | Standing | Walking |", "|---|---|---|---|"]
    for name, sname, r in rows:
        lines.append(f"| {name} | {sname} | {pct(r['jaad_test']['standing_acc'])} | {pct(r['jaad_test']['walking_acc'])} |")
    (REPORTS / "data_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
