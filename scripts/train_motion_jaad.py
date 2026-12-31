"""Train the 2-second motion judge on JAAD tracklets (human labels).

Two feature sets, chosen from the ablation (reports/ablation.md):
    legs      the original leg features over 2 s
    legs_bob  legs + upper-body vertical rhythm (idea 1)

--use train      fit on training-video windows only (used while choosing settings on validation)
--use trainval   fit on training + validation windows (the final model, after settings are locked)

Classes get equal total weight (there are about 13 walking windows per standing window).
Outputs: models/motion2s_<set>_<use>.json (plain JSON, see standwalk/motion.py MotionModel)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.motion import MotionModel  # noqa: E402
from standwalk.temporal import GROUPS  # noqa: E402

SETS = {"legs": GROUPS["legs"], "legs_bob": GROUPS["legs"] + GROUPS["bob"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--use", choices=["train", "trainval"], default="train")
    a = ap.parse_args()
    splits = ["train"] if a.use == "train" else ["train", "val"]
    df = pd.concat([pd.read_csv(ROOT / "data" / "processed" / "tracklets" / f"{s}_windows.csv") for s in splits])
    y = (df.label == "walking").values.astype(int)
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    for name, cols in SETS.items():
        m = MotionModel.fit(df[cols].fillna(0).values, y, cols, sample_weight=w)
        path = ROOT / "models" / f"motion2s_{name}_{a.use}.json"
        m.save(path)
        print(f"{path.name}: {len(df)} windows ({int((y == 0).sum())} standing), weights {dict(zip(cols, m.coef.round(2)))}")


if __name__ == "__main__":
    main()
