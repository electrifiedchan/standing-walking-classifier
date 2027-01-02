"""PIE (York University, MIT licence) tracklets for the motion judge: phase 2, more standing people.

PIE set03 is the held-out test and is refused here (PROJECT_HANDBOOK.md 9e). Allowed: set01, set02,
set04, set05, set06 (whichever are downloaded).

1. Index: every labelled pedestrian box (standing / walking, not occluded, >= 120 px) from the
   annotation XML, same rules as scripts/jaad_index.py; "stable" = same label +/- 15 frames.
2. Detect and track only around labelled frames: contiguous segments (gaps < 2 s merged, 1 s lead-in),
   every 2nd frame, the same detector, tracker and camera estimate as the JAAD cache.
3. Cut 2-second windows and compute features with scripts/build_tracklets.windows (same code as JAAD).

Usage: python scripts/pie_tracklets.py
Outputs: data/raw/pie/index.csv, reports/jaad_video/cache_pie_cam.pkl,
         data/processed/tracklets/pie_windows.csv
"""

from __future__ import annotations

import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.pose import result_to_people  # noqa: E402
from standwalk.video import VideoAnalyzer  # noqa: E402
from scripts.build_tracklets import TRACKS, tracks_of, windows  # noqa: E402
from scripts.eval_jaad_video import OUT  # noqa: E402

PIE = ROOT / "data" / "raw" / "pie"
PIE_TEST_SETS = {"set03"}
MIN_H, STABLE, STRIDE = 120, 15, 2
GAP, LEAD = 60, 30
MIN_SPAN = 1.3   # PIE standers are labelled for 1.6 s (median); the live system answers from 1.2 s


def allowed_sets() -> list[str]:
    sets = sorted(p.name for p in (PIE / "clips").iterdir() if p.is_dir())
    bad = [s for s in sets if s in PIE_TEST_SETS]
    if bad:
        raise SystemExit(f"Refusing held-out PIE test set(s) {bad}. See PROJECT_HANDBOOK.md 9e.")
    return sets


def index(sets) -> pd.DataFrame:
    rows = []
    for s in sets:
        for xml in sorted((PIE / "ann" / "annotations" / s).glob("video_*_annt.xml")):
            vid = f"pie_{s}_{xml.stem.replace('_annt', '')}"
            if not (PIE / "clips" / s / f"{xml.stem.replace('_annt', '')}.mp4").exists():
                continue
            for tr in ET.parse(xml).getroot().iter("track"):
                if tr.get("label") != "pedestrian":
                    continue
                for b in tr.iter("box"):
                    a = {x.get("name"): x.text for x in b.iter("attribute")}
                    if a.get("action") not in ("standing", "walking") or b.get("outside") == "1" \
                            or b.get("occluded") == "1" or a.get("occlusion") != "none":
                        continue
                    x1, y1, x2, y2 = (float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
                    if y2 - y1 < MIN_H:
                        continue
                    rows.append({"video": vid, "set": s, "ped": f"pie_{a['id']}", "frame": int(b.get("frame")),
                                 "label": a["action"], "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    df = pd.DataFrame(rows)
    key = dict(zip(zip(df.ped, df.frame), df.label))
    df["stable"] = [key.get((p, f - STABLE)) == l and key.get((p, f + STABLE)) == l
                    for p, f, l in zip(df.ped, df.frame, df.label)]
    return df


def segments(frames) -> list[tuple[int, int]]:
    f = np.unique(frames)
    out, start, prev = [], f[0], f[0]
    for x in f[1:]:
        if x - prev > GAP:
            out.append((max(0, start - LEAD), prev))
            start = x
        prev = x
    out.append((max(0, start - LEAD), prev))
    return out


def detect_segments(va: VideoAnalyzer, path: Path, segs) -> list:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out = []
    for si, (a, b) in enumerate(segs):
        va.reset()
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for i in range(a, b + 1):
            ok, frame = cap.read()
            if not ok:
                break
            if (i - a) % STRIDE:
                continue
            people = va.detect(frame)
            out.append((i, i / fps, [(p.track_id + 100000 * si, p.box, p.kpts, p.extra["kref"], p.extra["cam_ok"])
                                     for p in people if p.track_id is not None]))
    cap.release()
    return out


def main() -> None:
    sets = allowed_sets()
    ann = index(sets)
    ann.to_csv(PIE / "index.csv", index=False)
    print(f"PIE sets {sets}: {len(ann)} usable boxes, {ann.ped.nunique()} people "
          f"(standing {ann[ann.label == 'standing'].ped.nunique()}, walking {ann[ann.label == 'walking'].ped.nunique()})")
    cache_file = OUT / "cache_pie_cam.pkl"
    cache = pickle.loads(cache_file.read_bytes()) if cache_file.exists() else {}
    va = VideoAnalyzer(imgsz=960, camera=True)
    todo = [v for v in sorted(ann.video.unique()) if v not in cache]
    for v in tqdm(todo, desc="Finding and tracking people around labelled frames (PIE)", unit="video"):
        s, name = v.split("_")[1], "_".join(v.split("_")[2:])
        cache[v] = detect_segments(va, PIE / "clips" / s / f"{name}.mp4", segments(ann[ann.video == v].frame.values))
        cache_file.write_bytes(pickle.dumps(cache))           # save after every video (long run)
    rows = []
    for v in tqdm(sorted(cache), desc="Cutting 2-second windows", unit="video"):
        rows += windows(v, tracks_of(cache[v], ann[ann.video == v]), {}, {}, min_span=MIN_SPAN)
    df = pd.DataFrame(rows)
    df["set"] = df.video.str.split("_").str[1]
    df.to_csv(TRACKS / "pie_windows.csv", index=False)
    print(f"PIE windows: {len(df)} from {df.ped.nunique()} people; per class {df.label.value_counts().to_dict()}; "
          f"standing people {df[df.label == 'standing'].ped.nunique()}; per set {df.groupby('set').size().to_dict()}")


if __name__ == "__main__":
    main()
