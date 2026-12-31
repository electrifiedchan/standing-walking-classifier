"""Index the JAAD annotations: one row per (pedestrian, frame) with the action label.

Only pedestrians with behaviour labels (ids ending in 'b') are used, since only they have the
standing / walking tag. Boxes that are occluded or smaller than MIN_H pixels are dropped.

Output: data/raw/jaad/index.csv and a short summary printed to the console.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402

JAAD = ROOT / "data" / "raw" / "jaad"
ANN = JAAD / "annotations_repo" / "annotations"
MIN_H = 120   # pixels in the 1920x1080 frame; smaller people give unreliable leg keypoints


def main() -> None:
    rows = []
    for xml in tqdm(sorted(ANN.glob("video_*.xml")), desc="Reading JAAD annotations", unit="video"):
        root = ET.parse(xml).getroot()
        for track in root.iter("track"):
            if track.get("label") != "pedestrian":
                continue
            for box in track.iter("box"):
                a = {at.get("name"): at.text for at in box.iter("attribute")}
                pid = a.get("id", "")
                if not pid.endswith("b") or a.get("action") not in ("standing", "walking"):
                    continue
                if box.get("outside") == "1" or box.get("occluded") == "1" or a.get("occlusion") != "none":
                    continue
                x1, y1, x2, y2 = (float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
                if y2 - y1 < MIN_H:
                    continue
                rows.append({"video": xml.stem, "ped": pid, "frame": int(box.get("frame")),
                             "label": a["action"], "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    df = pd.DataFrame(rows)
    df.to_csv(JAAD / "index.csv", index=False)
    per_ped = df.groupby(["ped", "label"]).size().unstack(fill_value=0)
    lines = [
        f"usable boxes: {len(df)} ({df.label.value_counts().to_dict()})",
        f"videos with usable people: {df.video.nunique()}",
        f"pedestrians with usable standing frames: {(per_ped.get('standing', 0) > 0).sum()}",
        f"pedestrians with usable walking frames: {(per_ped.get('walking', 0) > 0).sum()}",
        f"person height px: median {(df.y2 - df.y1).median():.0f}",
    ]
    (JAAD / "index_summary.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
