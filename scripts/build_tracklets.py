"""T2a: JAAD tracklets with human labels, for training and comparing motion features.

For each video of a split, people are found and tracked once (every 2nd frame, 15 FPS) with the
camera-motion estimate switched on. Each track is matched frame by frame to JAAD's labelled
pedestrians (box overlap >= 0.5). Tracks are cut into 2-second windows every 0.4 s; a window gets
a label only if every labelled frame in it has the same label and its last frame is "stable"
(unchanged for +/- 0.5 s). Features from standwalk/temporal.py are computed for each window.

Hard-case tags per window (from JAAD's attribute and appearance files):
  direction  LAT = crossing the road, mostly side view; LONG = along the road, toward or away
  long_clothes  clothes below the knee in that frame (only where appearance is annotated)
  small      person shorter than 150 px

Usage: python scripts/build_tracklets.py --split train   (then val; test only at the very end)
Outputs: reports/jaad_video/cache_<split>_cam.pkl, data/processed/tracklets/<split>_windows.csv
"""

from __future__ import annotations

import argparse
import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.temporal import window_features  # noqa: E402
from standwalk.video import VideoAnalyzer  # noqa: E402
from scripts.build_jaad import JAAD, iou  # noqa: E402
from scripts.eval_jaad_video import OUT, detect_video, load_labels, videos_for  # noqa: E402

STRIDE = 2
FS = 30 / STRIDE
WIN_S, STEP_S = 2.0, 0.4
SMALL_PX = 150
TRACKS = ROOT / "data" / "processed" / "tracklets"


def attributes() -> tuple[dict, dict]:
    direction, clothes = {}, {}
    A = JAAD / "annotations_repo"
    for x in (A / "annotations_attributes").glob("*.xml"):
        for p in ET.parse(x).getroot().iter("pedestrian"):
            direction[p.get("id")] = p.get("motion_direction")
    for x in (A / "annotations_appearance").glob("*.xml"):
        for tr in ET.parse(x).getroot().iter("track"):
            pid = tr.get("id")
            for bx in tr.iter("box"):
                clothes[(pid, int(bx.get("frame")))] = int(bx.get("clothes_below_knee", 0))
    return direction, clothes


def compact(cached):
    """Keep only what is needed: per frame, (track id, box, kpts, kref, cam_ok)."""
    return [(i, t, [(p.track_id, p.box, p.kpts, p.extra["kref"], p.extra["cam_ok"]) for p in people
                    if p.track_id is not None]) for i, t, people, _ in cached]


def tracks_of(video_cache, ann_v: pd.DataFrame) -> dict:
    by_frame = {f: g for f, g in ann_v.groupby("frame")}
    tracks = {}
    for i, t, people in video_cache:
        gts = by_frame.get(i)
        for tid, box, k, kr, ok in people:
            lab = ped = stable = None
            if gts is not None:
                best = max(gts.itertuples(), key=lambda r: iou(box, (r.x1, r.y1, r.x2, r.y2)))
                if iou(box, (best.x1, best.y1, best.x2, best.y2)) >= 0.5:
                    lab, ped, stable = best.label, best.ped, bool(best.stable)
            tracks.setdefault(tid, []).append((i, t, box, k, kr, ok, lab, ped, stable))
    return tracks


def windows(video: str, tracks: dict, direction: dict, clothes: dict, min_span: float | None = None) -> list[dict]:
    """min_span=None: fixed 2-s windows (the original recipe). min_span=1.3: windows end every 0.4 s and
    cover the last min(2 s, available) seconds, at least min_span long - the same history the live
    system feeds the motion judge (it answers from 1.2 s on)."""
    rows = []
    for tid, obs in tracks.items():
        t = np.array([o[1] for o in obs])
        if t[-1] - t[0] < (WIN_S * 0.8 if min_span is None else min_span):
            continue
        if min_span is None:
            spans, start = [], t[0]
            while start + WIN_S <= t[-1] + 1e-6:
                spans.append((start, start + WIN_S))
                start += STEP_S
        else:
            ends = np.arange(t[0] + min_span, t[-1] + 1e-6, STEP_S)
            spans = [(max(t[0], e - WIN_S), e) for e in ends]
        for s0, s1 in spans:
            sel = [o for o in obs if s0 <= o[1] <= s1]
            labs = {o[6] for o in sel if o[6] is not None}
            peds = {o[7] for o in sel if o[7] is not None}
            last = sel[-1]
            if len(labs) != 1 or len(peds) != 1 or not last[8]:
                continue
            good = [o for o in sel if o[3][[11, 12, 13, 14, 15, 16], 2].mean() >= 0.5]
            f = window_features([o[1] for o in good], [o[3] for o in good], [o[4] for o in good],
                                [o[2] for o in good], fs=FS)
            if f is None:
                continue
            ped = peds.pop()
            rows.append({"video": video, "track": tid, "ped": ped, "label": labs.pop(), "t_end": round(last[1], 2),
                         "frame_end": last[0], "direction": direction.get(ped, "NA"),
                         "long_clothes": clothes.get((ped[:-1] if ped.endswith("b") else ped, last[0]),
                                                     clothes.get((ped, last[0]), -1)),
                         "small": int(f["height_px"] < SMALL_PX),
                         "cam_ok": float(np.mean([o[5] for o in sel])), **f})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    TRACKS.mkdir(parents=True, exist_ok=True)
    ann = load_labels()
    vids = [v for v in videos_for(a.split) if v in set(ann.video)]
    cache_file = OUT / f"cache_{a.split}_cam.pkl"
    if cache_file.exists():
        cache = pickle.loads(cache_file.read_bytes())
    else:
        va = VideoAnalyzer(imgsz=960, camera=True)
        cache = {}
        for v in tqdm(vids, desc=f"Finding and tracking people, {a.split} videos (once)", unit="video"):
            cache[v] = compact(detect_video(va, v, STRIDE))
        cache_file.write_bytes(pickle.dumps(cache))
    direction, clothes = attributes()
    rows = []
    for v in tqdm(vids, desc="Cutting 2-second windows and computing features", unit="video"):
        rows += windows(v, tracks_of(cache[v], ann[ann.video == v]), direction, clothes)
    df = pd.DataFrame(rows)
    df.to_csv(TRACKS / f"{a.split}_windows.csv", index=False)
    print(f"\n{a.split}: {len(df)} windows from {df.ped.nunique()} people in {df.video.nunique()} videos")
    print("  per class:", df.label.value_counts().to_dict())
    print("  direction:", df.groupby(["direction", "label"]).size().to_dict())
    print("  long clothes (1 = yes, -1 = not annotated):", df.long_clothes.value_counts().to_dict())
    print("  small people:", int(df.small.sum()))


if __name__ == "__main__":
    main()
