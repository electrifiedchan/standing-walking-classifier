"""The single, pre-registered JAAD test run (docs/PREREGISTRATION.md).

1. Finds and tracks people in the 126 test videos once, with exactly the settings of the training cache.
2. Replays the cached detections with the locked final judges (models/final/), using the same replay,
   fusion and smoothing code that was used for selection (parity with the live VideoAnalyzer: 100% on
   441 person-frames of training videos).
3. Scores primary, secondary and the photo-only reference on every matched labelled frame.

Refuses to run twice: if reports/test_result.md exists it stops, so the test stays a one-time check.

Usage: python scripts/test_once.py
Outputs: reports/test_result.md, reports/test_result.json, reports/jaad_video/test_rows.csv.gz
"""

from __future__ import annotations

import glob
import hashlib
import json
import time
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.models import Head  # noqa: E402
from standwalk.motion import MotionModel  # noqa: E402
from standwalk.video import VideoAnalyzer  # noqa: E402
import scripts.select_oof as S  # noqa: E402
from scripts.build_tracklets import attributes, compact  # noqa: E402
from scripts.eval_jaad_video import OUT, detect_video, load_labels, videos_for  # noqa: E402

RESULT = ROOT / "reports" / "test_result.md"
SMALL_PX = 150


def fuse_equal(img, mot):
    zs = np.stack([S.logit(np.nan_to_num(img, nan=.5)), S.logit(np.nan_to_num(mot, nan=.5))])
    w = np.stack([~np.isnan(img), ~np.isnan(mot)]).astype(float)
    return np.where(w.sum(0) > 0, 1 / (1 + np.exp(-(zs * w).sum(0) / np.maximum(w.sum(0), 1))), np.nan)


def metrics(d: pd.DataFrame, pred: np.ndarray, boot_idx) -> dict:
    y = (d.label.values == "walking").astype(int)
    hard = np.where(pred < 0, 1 - y, pred)        # no answer yet = wrong
    ok = hard == y
    per_class = [ok[y == c].mean() if (y == c).any() else np.nan for c in (0, 1)]
    g = pd.DataFrame({"ped": d.ped.values, "y": y, "ok": ok, "v": d.video.values})
    person = g.groupby(["ped", "y"]).ok.mean().reset_index().groupby("y").ok.mean()
    c = g.groupby(["v", "y"]).ok.agg(["sum", "count"]).unstack(fill_value=0)
    s = c["sum"].reindex(columns=[0, 1], fill_value=0).values
    n = c["count"].reindex(columns=[0, 1], fill_value=0).values
    vids = list(c.index)
    bb = []
    for w in boot_idx(len(vids)):
        S_, N_ = (s * w[:, None]).sum(0), (n * w[:, None]).sum(0)
        if (N_ > 0).all():
            bb.append(np.mean(S_ / N_))
    return {"frames": int(len(d)), "people": int(d.ped.nunique()), "standing_people": int(d[y == 0].ped.nunique()),
            "videos": len(vids), "balanced": float(np.mean(per_class)), "boot_kept": len(bb),
            "ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))] if bb else [np.nan, np.nan],
            "standing_acc": float(per_class[0]), "walking_acc": float(per_class[1]),
            "person_balanced": float(person.mean()) if len(person) == 2 else float("nan"),
            "accuracy": float(ok.mean()), "majority_baseline": float(max(y.mean(), 1 - y.mean())),
            "macro_f1": float(f1_score(y, hard, average="macro"))}


STARTED = ROOT / "reports" / "test_started.json"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def preflight() -> dict:
    """Stop unless this is the first start, the code is committed and the models match the manifest."""
    if RESULT.exists() or STARTED.exists():
        sys.exit("The pre-registered test has already been started. Report any new run separately.")
    dirty = subprocess.run(["git", "status", "--porcelain", "-uno"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    if dirty:
        sys.exit(f"Uncommitted changes to tracked files; commit first:\n{dirty}")
    man = json.loads((ROOT / "models" / "final" / "manifest.json").read_text())
    now = {p.name: sha(p) for p in sorted((ROOT / "models" / "final").glob("*")) if p.name != "manifest.json"}
    if now != man["files"] or sha(ROOT / "models" / "motion_body.json") != man["motion_body.json"]:
        sys.exit("Model files do not match models/final/manifest.json.")
    import torch
    import ultralytics
    info = {"git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "model_hashes": now, "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    STARTED.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main() -> None:
    info = preflight()
    t_start = time.time()
    git = info["git"]
    ann = load_labels()
    vids = [v for v in videos_for("test") if v in set(ann.video)]

    cache_file = OUT / "cache_test_cam.pkl"
    if cache_file.exists():
        cache = pickle.loads(cache_file.read_bytes())
    else:
        va = VideoAnalyzer(imgsz=960, camera=True)
        cache = {v: compact(detect_video(va, v, 2)) for v in tqdm(vids, desc="Finding and tracking people, test videos (once)", unit="video")}
        cache_file.write_bytes(pickle.dumps(cache))

    heads = [Head.load(p) for p in sorted(glob.glob(str(ROOT / "models" / "final" / "photo_*.pt")))]
    m1 = MotionModel.load(ROOT / "models" / "motion_body.json")
    bob = MotionModel.load(ROOT / "models" / "final" / "motion_bob2s.json")
    rows = []
    for v in tqdm(vids, desc="Labelling test videos with the locked judges", unit="video"):
        rows += S.replay(v, cache[v], ann[ann.video == v], [heads], m1, {"bob2s": bob})
    df = pd.DataFrame(rows)
    for c in ("img0", "kth1s", "bob2s", "label", "ped"):
        if c not in df:
            df[c] = np.nan
    img, m_bob, m_kth = (df[c].values.astype(float) for c in ("img0", "bob2s", "kth1s"))
    preds = {"primary: equal vote photo + bob2s": S.smooth(df, fuse_equal(img, m_bob)),
             "secondary: kth1s (photo until motion exists)": S.smooth(df, np.where(np.isnan(m_kth), img, m_kth)),
             "reference: photo only": S.smooth(df, img)}
    for k, p in preds.items():
        df[k] = p
    df.to_csv(OUT / "test_rows.csv.gz", index=False)

    lab = df[df.label.notna()].copy()
    direction, _ = attributes()
    lab["direction"] = lab.ped.map(direction).fillna("NA")
    hgt = ann.set_index(["ped", "frame"])
    lab["ann_h"] = [float(hgt.loc[(p, f), "y2"] - hgt.loc[(p, f), "y1"]) if (p, f) in hgt.index else np.nan
                    for p, f in zip(lab.ped, lab.frame)]
    seen = set(pd.read_csv(ROOT / "data" / "processed" / "jaad_test" / "metadata.csv").video)
    # the same resamples for every option within a subset (paired), reproducible
    boot = lambda n: np.random.default_rng(0).multinomial(n, np.ones(n) / n, size=2000).astype(float)
    untouched = sorted(set(lab.video) - seen)
    subsets = {"all": np.ones(len(lab), bool), "crossing (LAT)": lab.direction.values == "LAT",
               "toward / away (LONG)": lab.direction.values == "LONG", "small (< 150 px)": lab.ann_h.values < SMALL_PX,
               f"untouched by compare_data ({len(untouched)} labelled of 20 videos)": lab.video.isin(untouched).values}
    dup = int(lab.duplicated(["ped", "frame"]).sum())
    res = {**info, "videos_in_split": len(videos_for("test")), "videos_with_labels": int(lab.video.nunique()),
           "videos_without_matches": len(vids) - int(lab.video.nunique()), "duplicate_matches": dup,
           "direction_counts": lab.direction.value_counts().to_dict(), "cache_sha": sha(cache_file),
           "runtime_s": round(time.time() - t_start), "results": {}}
    for name in preds:
        res["results"][name] = {s: metrics(lab[m], lab[name].values[m], boot) for s, m in subsets.items() if m.any()}
    (ROOT / "reports" / "test_result.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    P = lambda x: "n/a" if x != x else f"{100 * x:.1f}%"
    a = res["results"]
    lines = [f"# JAAD test result (pre-registered, run once)", "",
             f"Code at git `{git}`. {res['videos_with_labels']} of {res['videos_in_split']} test videos have labelled, matched pedestrians. See docs/PREREGISTRATION.md. Model hashes, versions and runtime are in reports/test_result.json.", "",
             "## All test frames", "",
             "| Option | Balanced accuracy | 95% range (videos) | Standing | Walking | Per-person balanced | Accuracy | Always-walking baseline | Macro-F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in a.items():
        x = r["all"]
        lines.append(f"| {name} | **{P(x['balanced'])}** | {100 * x['ci95'][0]:.0f}–{100 * x['ci95'][1]:.0f} | {P(x['standing_acc'])} | "
                     f"{P(x['walking_acc'])} | {P(x['person_balanced'])} | {P(x['accuracy'])} | {P(x['majority_baseline'])} | {P(x['macro_f1'])} |")
    x = a[next(iter(a))]["all"]
    lines += ["", f"{x['frames']} labelled frames, {x['people']} people ({x['standing_people']} standing).", "",
              "## Subsets (balanced accuracy, 95% range)", "", "| Subset | " + " | ".join(a) + " | frames / people / standing people |",
              "|---|" + "---|" * (len(a) + 1)]
    for s in subsets:
        if s not in a[next(iter(a))]:
            continue
        cells = [f"{P(a[n][s]['balanced'])} ({100 * a[n][s]['ci95'][0]:.0f}–{100 * a[n][s]['ci95'][1]:.0f})" for n in a]
        z = a[next(iter(a))][s]
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {z['frames']} / {z['people']} / {z['standing_people']} |")
    RESULT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
