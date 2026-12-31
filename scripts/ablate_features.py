"""T2c: which motion features actually help? An ablation on JAAD training + validation tracklets.

Each feature set trains the same model (logistic regression, standardised inputs, classes weighted
equally). Scores come from 5-fold cross-validation grouped by VIDEO, so a video's windows are never
in both training and scoring. The JAAD test videos are not used.

Reported per feature set (balanced accuracy, 95% range from resampling people):
  all windows; toward/away (JAAD direction LONG); crossing (LAT); long clothes; and the share of
  standing windows wrongly called walking (false alarms).

Usage: python scripts/ablate_features.py
Outputs: reports/ablation.md, reports/ablation.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.temporal import GROUPS  # noqa: E402

TRACKS = ROOT / "data" / "processed" / "tracklets"
REPORTS = ROOT / "reports"
G = GROUPS
SETS = {
    "legs (current motion judge)": G["legs"],
    "legs + leg rhythm": G["legs"] + G["legbeat"],
    "legs + upper-body bob (idea 1)": G["legs"] + G["bob"],
    "legs + movement, on screen": G["legs"] + G["drift_raw"],
    "legs + movement, vs background": G["legs"] + G["drift"],
    "legs + bob + movement vs background": G["legs"] + G["bob"] + G["drift"],
    "everything": G["legs"] + G["legbeat"] + G["bob"] + G["roll"] + G["boxbeat"] + G["drift"],
    "bob only": G["bob"],
    "bob + movement vs background (no legs)": G["bob"] + G["drift"],
}


def balanced(y, p) -> float:
    vals = [(p[y == c] == c).mean() for c in (0, 1) if (y == c).any()]
    return float(np.mean(vals)) if len(vals) == 2 else float("nan")


def boot(y, p, g, n=1000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    u = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in u}
    vals = []
    for _ in range(n):
        t = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        if len(set(y[t])) == 2:
            vals.append(balanced(y[t], p[t]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"),) * 2


def model(kind: str):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced",
                                          random_state=0)


def oof(df: pd.DataFrame, cols, kind: str) -> np.ndarray:
    X, y, g = df[cols].fillna(0).values, (df.label == "walking").values.astype(int), df.video.values
    p = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        p[te] = model(kind).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def summarise(df, p) -> dict:
    y, pred, ped = (df.label == "walking").values.astype(int), (p >= 0.5).astype(int), df.ped.values
    out = {}
    for name, m in (("all", np.ones(len(df), bool)), ("toward_away", df.direction.values == "LONG"),
                    ("crossing", df.direction.values == "LAT"), ("long_clothes", df.long_clothes.values == 1)):
        out[name] = {"balanced": balanced(y[m], pred[m]), "ci95": boot(y[m], pred[m], ped[m]),
                     "n": int(m.sum()), "standing_n": int((y[m] == 0).sum())}
    s = y == 0
    out["false_alarm"] = float(pred[s].mean())
    out["missed_walkers"] = float(1 - pred[~s].mean())
    return out


def main() -> None:
    df = pd.concat([pd.read_csv(TRACKS / f"{s}_windows.csv") for s in ("train", "val")], ignore_index=True)
    counts = {"windows": len(df), "people": int(df.ped.nunique()), "videos": int(df.video.nunique()),
              "per_class": df.label.value_counts().to_dict(),
              "direction_x_label": {f"{a}/{b}": int(n) for (a, b), n in df.groupby(["direction", "label"]).size().items()},
              "long_clothes_windows": int((df.long_clothes == 1).sum())}
    print(json.dumps(counts, indent=1))

    results = {}
    jobs = [(name, cols, "logistic") for name, cols in SETS.items()] + [("everything, boosted trees", SETS["everything"], "trees")]
    for name, cols, kind in tqdm(jobs, desc="Ablation (5-fold by video)", unit="set"):
        results[name] = summarise(df, oof(df, cols, kind))
        r = results[name]
        tqdm.write(f"  {name:42} all {100 * r['all']['balanced']:.1f}%  toward/away {100 * r['toward_away']['balanced']:.1f}%  "
                   f"long clothes {100 * r['long_clothes']['balanced']:.1f}%  false alarms {100 * r['false_alarm']:.0f}%")

    (REPORTS / "ablation.json").write_text(json.dumps({"counts": counts, "results": results}, indent=1))
    f = lambda d: f"{100 * d['balanced']:.1f}% ({100 * d['ci95'][0]:.0f}–{100 * d['ci95'][1]:.0f})"
    lines = [f"JAAD training + validation tracklets: {counts['windows']} two-second windows, {counts['people']} people, "
             f"{counts['videos']} videos. 5-fold cross-validation grouped by video. Balanced accuracy, 95% range.", "",
             "| Features | All | Toward / away | Crossing | Long clothes | Standers called walking | Walkers missed |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {f(r['all'])} | {f(r['toward_away'])} | {f(r['crossing'])} | {f(r['long_clothes'])} | "
                     f"{100 * r['false_alarm']:.0f}% | {100 * r['missed_walkers']:.0f}% |")
    (REPORTS / "ablation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
