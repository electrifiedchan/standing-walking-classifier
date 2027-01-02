"""Phase 2 selection: does a motion judge trained with PIE's standing people help, on BOTH JAAD and PIE?

Motion judges compared (photo judge unchanged: same recipe as the locked one, about 100 images per class):
  M0  legs + bob, JAAD training windows only                 (= the locked judge's recipe)
  M1  legs + bob, JAAD + PIE training windows
  M2  legs + bob + movement on screen and vs background, JAAD + PIE (lets the model learn camera effects)
Each (source, class) gets equal total weight in training.

Two out-of-fold evaluations, judges never see the scored videos:
  JAAD  5 folds by training video (same folds as select_oof.py); PIE windows always allowed in training
  PIE   leave one PIE set out (set01 / set02 / set05); all JAAD training data allowed
PIE set03 (the held-out test) is never touched.

Options: photo only; equal vote photo + Mk; photo until motion exists, then Mk. EMA + hysteresis as locked.
Scores: frame balanced accuracy; paired bootstrap over PEDESTRIANS (2,000) for differences against the
locked recipe (equal vote photo + M0). Adoption rule (PROJECT_HANDBOOK 9e): a change must help on both.

Usage: python scripts/select_oof_pie.py
Outputs: reports/selection_pie.md, reports/selection_pie.json, reports/jaad_video/selection_pie_rows.csv.gz
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.motion import MotionModel  # noqa: E402
from standwalk.temporal import GROUPS  # noqa: E402
import scripts.select_oof as S  # noqa: E402
from scripts.eval_jaad_video import OUT, load_labels, videos_for  # noqa: E402

DRAWS = 3
COLS = {"M0": GROUPS["legs"] + GROUPS["bob"], "M1": GROUPS["legs"] + GROUPS["bob"],
        "M2": GROUPS["legs"] + GROUPS["bob"] + GROUPS["drift"] + GROUPS["drift_raw"]}
TRACKS = ROOT / "data" / "processed" / "tracklets"
PIE_TEST_SETS = {"set03"}


def fit(win: pd.DataFrame, cols) -> MotionModel:
    y = (win.label == "walking").values.astype(int)
    src = win.source.values
    w = np.ones(len(win))
    for s in np.unique(src):
        for c in (0, 1):
            m = (src == s) & (y == c)
            if m.any():
                w[m] = 1.0 / m.sum()
    w *= len(w) / w.sum()
    return MotionModel.fit(win[cols].fillna(0).values, y, cols, sample_weight=w)


def judges(jw: pd.DataFrame, pw: pd.DataFrame) -> dict:
    both = pd.concat([jw, pw], ignore_index=True)
    return {"M0": fit(jw, COLS["M0"]), "M1": fit(both, COLS["M1"]), "M2": fit(both, COLS["M2"])}


def opts(df: pd.DataFrame, d: int) -> dict:
    img = df[f"img{d}"].values.astype(float)
    o = {"photo only": img}
    for k in COLS:
        mot = df[k].values.astype(float)
        zs = np.stack([S.logit(np.nan_to_num(img, nan=.5)), S.logit(np.nan_to_num(mot, nan=.5))])
        w = np.stack([~np.isnan(img), ~np.isnan(mot)]).astype(float)
        o[f"equal vote: photo + {k}"] = np.where(w.sum(0) > 0, 1 / (1 + np.exp(-(zs * w).sum(0) / np.maximum(w.sum(0), 1))), np.nan)
        o[f"motion first: {k}"] = np.where(np.isnan(mot), img, mot)
    return o


def ped_counts(lab: pd.DataFrame, pred: np.ndarray):
    y = (lab.label.values == "walking").astype(int)
    ok = np.where(pred < 0, False, pred == y)
    g = pd.DataFrame({"p": lab.ped.values, "y": y, "ok": ok}).groupby(["p", "y"]).ok.agg(["sum", "count"]).unstack(fill_value=0)
    return g["sum"].reindex(columns=[0, 1], fill_value=0).values, g["count"].reindex(columns=[0, 1], fill_value=0).values


def score(df: pd.DataFrame, preds: dict, ref: str) -> dict:
    lab = df.label.notna().values
    L = df[lab]
    cnt = {n: [ped_counts(L, p[lab]) for p in ps] for n, ps in preds.items()}
    npd = len(cnt[ref][0][0])
    W = np.random.default_rng(0).multinomial(npd, np.ones(npd) / npd, size=2000).astype(float)

    def ba(s, n, w=None):
        w = np.ones(len(s)) if w is None else w
        return np.mean((s * w[:, None]).sum(0) / np.maximum((n * w[:, None]).sum(0), 1))

    def boot(name):
        return np.mean([[ba(s, n, w) for w in W] for s, n in cnt[name]], axis=0)

    rb, pb = boot(ref), boot("photo only")
    out = {}
    for n in preds:
        b = boot(n)
        st = np.mean([s[:, 0].sum() / n_[:, 0].sum() for s, n_ in cnt[n]])
        wk = np.mean([s[:, 1].sum() / n_[:, 1].sum() for s, n_ in cnt[n]])
        out[n] = {"ba": float(np.mean([ba(s, n_) for s, n_ in cnt[n]])), "standing": float(st), "walking": float(wk),
                  "vs_locked": [float((b - rb).mean()), float(np.percentile(b - rb, 2.5)), float(np.percentile(b - rb, 97.5))],
                  "vs_photo": [float((b - pb).mean()), float(np.percentile(b - pb, 2.5)), float(np.percentile(b - pb, 97.5))]}
    y = (L.label.values == "walking")
    out["_counts"] = {"frames": int(lab.sum()), "people": int(L.ped.nunique()),
                      "standing_people": int(L[~y].ped.nunique()), "videos": int(L.video.nunique())}
    return out


def main() -> None:
    ann_j = load_labels()
    ann_p = pd.read_csv(ROOT / "data" / "raw" / "pie" / "index.csv")
    assert not set(ann_p.set) & PIE_TEST_SETS
    kth = pd.read_csv(S.DATA / "kth" / "metadata.csv")
    jaad = pd.read_csv(S.DATA / "jaad_train" / "metadata.csv")
    jw = pd.read_csv(TRACKS / "train_windows.csv").assign(source="jaad")
    pw = pd.read_csv(TRACKS / "pie_windows.csv").assign(source="pie")
    assert not set(pw.set) & PIE_TEST_SETS
    cj = pickle.loads((OUT / "cache_train_cam.pkl").read_bytes())
    cp = pickle.loads((OUT / "cache_pie_cam.pkl").read_bytes())
    m1 = MotionModel.load(ROOT / "models" / "motion_body.json")
    jv = sorted(v for v in videos_for("train") if v in cj)
    order = jv[:]
    np.random.default_rng(0).shuffle(order)
    fold_of = {v: i % S.N_FOLDS for i, v in enumerate(order)}

    rows_file = OUT / "selection_pie_rows.csv.gz"
    if rows_file.exists():
        rows = pd.read_csv(rows_file)
    else:
        rows = []
        for k in range(S.N_FOLDS):                                       # JAAD out-of-fold
            allowed = {v for v in jv if fold_of[v] != k}
            photos = [S.photo_heads(kth, jaad, allowed, d) for d in range(DRAWS)]
            ms = judges(jw[jw.video.isin(allowed)], pw)
            for v in tqdm([v for v in jv if fold_of[v] == k], desc=f"JAAD fold {k + 1}/{S.N_FOLDS}", unit="video"):
                for r in S.replay(v, cj[v], ann_j[ann_j.video == v], photos, m1, ms):
                    rows.append({**r, "eval": "jaad", "fold": k})
        photos = [S.photo_heads(kth, jaad, set(jv), d) for d in range(DRAWS)]
        for s in sorted(pw.set.unique()):                                  # PIE leave-one-set-out
            ms = judges(jw, pw[pw.set != s])
            for v in tqdm(sorted(x for x in cp if x.split("_")[1] == s), desc=f"PIE held-out {s}", unit="video"):
                for r in S.replay(v, cp[v], ann_p[ann_p.video == v], photos, m1, ms):
                    rows.append({**r, "eval": "pie", "fold": s})
        rows = pd.DataFrame(rows)
        rows.to_csv(rows_file, index=False)
    for c in [f"img{d}" for d in range(DRAWS)] + list(COLS) + ["label", "ped"]:
        if c not in rows:
            rows[c] = np.nan

    ref = "equal vote: photo + M0"
    res = {}
    for ev in ("jaad", "pie"):
        df = rows[rows["eval"] == ev].reset_index(drop=True)
        preds = {}
        for d in tqdm(range(DRAWS), desc=f"Fusion + smoothing ({ev})", unit="draw"):
            for n, p in opts(df, d).items():
                preds.setdefault(n, []).append(S.smooth(df, p))
        res[ev] = score(df, preds, ref)
    (ROOT / "reports" / "selection_pie.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    P = lambda x: f"{100 * x:.1f}%"
    D = lambda v: f"{100 * v[0]:+.1f} ({100 * v[1]:+.1f} to {100 * v[2]:+.1f})"
    lines = ["Phase 2 out-of-fold selection. Frame balanced accuracy, mean of photo-judge draws. Differences: paired "
             "bootstrap over pedestrians, in points. 'Locked' = equal vote photo + M0 (the JAAD-only recipe).", ""]
    for ev, title in (("jaad", "JAAD training videos (5 folds by video)"), ("pie", "PIE set01 / set02 / set05 (leave one set out)")):
        c = res[ev]["_counts"]
        lines += [f"## {title}", "", f"{c['frames']} labelled frames, {c['people']} people ({c['standing_people']} standing), {c['videos']} videos.", "",
                  "| Option | Balanced acc. | Standing | Walking | vs locked | vs photo only |", "|---|---|---|---|---|---|"]
        for n, r in sorted(((n, r) for n, r in res[ev].items() if not n.startswith("_")), key=lambda kv: -kv[1]["ba"]):
            lines.append(f"| {n} | {P(r['ba'])} | {P(r['standing'])} | {P(r['walking'])} | {D(r['vs_locked'])} | {D(r['vs_photo'])} |")
        lines.append("")
    (ROOT / "reports" / "selection_pie.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
