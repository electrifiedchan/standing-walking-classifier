"""POST-HOC diagnosis (hypotheses only, nothing is tuned): why did the 2-s motion judge fail on JAAD
test standers (63% right) when it was 87% right on out-of-fold training standers?

Compares standing frames that have a motion answer, test vs out-of-fold, split by:
  ego vehicle state (JAAD vehicle annotations: stopped / moving), person box height, track age,
  JAAD motion direction. Reports motion-judge and photo-judge accuracy in each slice.

Usage: python scripts/diagnose_standers.py
Output: reports/diagnosis_standers.md
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from scripts.build_jaad import JAAD  # noqa: E402
from scripts.build_tracklets import attributes  # noqa: E402


def ego_states() -> dict:
    out = {}
    for x in (JAAD / "annotations_repo" / "annotations_vehicle").glob("*.xml"):
        v = x.stem.replace("_vehicle", "")
        for f in ET.parse(x).getroot().iter("frame"):
            out[(v, int(f.get("id")))] = f.get("action")
    return out


def main() -> None:
    ego = ego_states()
    direction, _ = attributes()
    test = pd.read_csv(ROOT / "reports" / "jaad_video" / "test_rows.csv.gz")
    oof = pd.read_csv(ROOT / "reports" / "jaad_video" / "selection_oof_rows.csv.gz")
    oof = oof.rename(columns={"img0": "img"}) if "img" not in oof else oof
    test = test.rename(columns={"img0": "img"})
    rows = []
    for name, d in (("test", test), ("out-of-fold", oof)):
        d = d[(d.label == "standing") & d.bob2s.notna() & d.img.notna()].copy()
        d = d.sort_values(["video", "track", "t"])
        d["age"] = d.t - d.groupby(["video", "track"]).t.transform("min")
        d["ego"] = [ego.get((v, int(f)), "NA") for v, f in zip(d.video, d.frame)]
        d["ego2"] = np.where(d.ego == "stopped", "car stopped", np.where(d.ego == "NA", "unknown", "car moving"))
        d["hbin"] = pd.cut(d.height, [0, 150, 250, 400, 5000], labels=["<150", "150-250", "250-400", ">400"])
        d["dir"] = d.ped.map(direction).fillna("NA")
        d["motion_ok"] = d.bob2s < 0.5
        d["photo_ok"] = d.img < 0.5
        d["split"] = name
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    lines = ["POST-HOC. Standing frames where the 2-s motion judge has an answer. "
             "'motion right' / 'photo right' = share of frames called standing.", ""]
    d["all"] = "all"
    for col, title in (("all", "Overall"), ("ego2", "Ego vehicle"), ("hbin", "Box height (px)"), ("dir", "JAAD direction")):
        g = d.groupby(["split", col], observed=True).agg(frames=("ped", "size"), people=("ped", "nunique"),
                                                          motion=("motion_ok", "mean"), photo=("photo_ok", "mean")).reset_index()
        lines += [f"### {title}", "", "| Split | Slice | Frames | People | Motion right | Photo right |", "|---|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| {r.split} | {getattr(r, col)} | {r.frames} | {r.people} | {100 * r.motion:.0f}% | {100 * r.photo:.0f}% |")
        lines.append("")
    # which test standers drive it
    t = d[d.split == "test"].groupby("ped").agg(frames=("ped", "size"), motion=("motion_ok", "mean"), photo=("photo_ok", "mean"),
                                                 ego=("ego2", lambda s: s.mode().iat[0]), h=("height", "median")).sort_values("frames", ascending=False)
    lines += ["### Test standers with the most frames", "", "| Person | Frames | Motion right | Photo right | Ego | Median height |", "|---|---|---|---|---|---|"]
    for p, r in t.head(12).iterrows():
        lines.append(f"| {p} | {r.frames} | {100 * r.motion:.0f}% | {100 * r.photo:.0f}% | {r.ego} | {r.h:.0f} |")
    (ROOT / "reports" / "diagnosis_standers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
