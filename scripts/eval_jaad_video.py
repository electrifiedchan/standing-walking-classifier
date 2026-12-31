"""Score the full video pipeline against JAAD's per-frame human labels.

For every frame, each annotated pedestrian (behaviour label, not occluded, at least 120 px tall) is
matched to the tracked person whose box overlaps it most (overlap >= 0.5). We then compare four
answers with the human label: one frame only, motion only, the fused value, and the final label
the demo shows (smoothed, with hysteresis).

Use --split val while improving the system and --split test only once, with the settings locked.
Videos are processed at every 2nd frame (15 FPS), which keeps tracking and motion reliable.

Scores: balanced accuracy (mean of standing and walking accuracy), 95% interval by resampling
pedestrians. "Stable" frames are those whose label is unchanged for +/- 0.5 s.

Usage:  python scripts/eval_jaad_video.py --split val [--name baseline] [--fusion equal] ...
Outputs: reports/jaad_video/<split>_<name>.csv (per matched frame) and .json (scores)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.video import VideoAnalyzer  # noqa: E402
from scripts.build_jaad import JAAD, STABLE, iou  # noqa: E402

OUT = ROOT / "reports" / "jaad_video"


def videos_for(split: str) -> list[str]:
    s = JAAD / "annotations_repo" / "split_ids" / "all_videos"
    return sorted((s / f"{split}.txt").read_text().split())


def balanced(y, pred) -> float:
    return float(np.mean([(pred[y == c] == c).mean() for c in (0, 1) if (y == c).any()]))


def boot(y, pred, groups, n=2000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    uniq = np.unique(groups)
    idx = {u: np.where(groups == u)[0] for u in uniq}
    vals = []
    for _ in range(n):
        t = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))])
        if len(set(y[t])) == 2:
            vals.append(balanced(y[t], pred[t]))
    if not vals:   # only one class present (tiny subsets)
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def score(df: pd.DataFrame) -> dict:
    out = {"matched_frames": int(len(df)), "people": int(df.ped.nunique()),
           "per_class_frames": df.label.value_counts().to_dict()}
    for subset_name, d in (("all", df), ("stable", df[df.stable])):
        y = (d.label == "walking").values.astype(int)
        res = {}
        for name, col in (("one_frame", "p_image"), ("motion", "p_motion"), ("fused", "p_fused")):
            m = d[col].notna().values
            pred = (d[col].values[m] >= 0.5).astype(int)
            res[name] = {"balanced": balanced(y[m], pred), "ci95": boot(y[m], pred, d.ped.values[m]),
                         "coverage": float(m.mean())}
        m = (d.state != "unsure").values
        pred = (d.state.values[m] == "walking").astype(int)
        yy = y[m]
        res["final"] = {"balanced": balanced(yy, pred), "ci95": boot(yy, pred, d.ped.values[m]),
                        "coverage": float(m.mean()),
                        "standing_acc": float((pred[yy == 0] == 0).mean()),
                        "walking_acc": float((pred[yy == 1] == 1).mean())}
        out[subset_name] = res
    return out


def detect_video(va: VideoAnalyzer, video: str, stride: int) -> list[tuple]:
    """Run detection + tracking once. Returns [(frame index, time, people, frame shape)]."""
    cap = cv2.VideoCapture(str(JAAD / "JAAD_clips" / f"{video}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    va.reset()
    out, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            out.append((i, i / fps, va.detect(frame), frame.shape))
        i += 1
    cap.release()
    return out


def replay(va: VideoAnalyzer, video: str, cached: list[tuple], ann: pd.DataFrame) -> list[dict]:
    """Label the cached detections with the analyzer's current settings and match them to the labels."""
    by_frame = {f: g for f, g in ann.groupby("frame")}
    va.tracks.clear()
    rows = []
    for i, t, people, shape in cached:
        dets = va.update(people, shape, t)
        for r in by_frame.get(i, pd.DataFrame()).itertuples():
            gt = (r.x1, r.y1, r.x2, r.y2)
            best = max(dets, key=lambda d: iou(d.box, gt), default=None)
            if best is not None and iou(best.box, gt) >= 0.5:
                rows.append({"video": video, "frame": i, "ped": r.ped, "label": r.label, "stable": r.stable,
                             "track_id": best.track_id, "p_image": best.p_image, "p_motion": best.p_motion,
                             "p_fused": best.p_fused, "p_smooth": best.p_smooth, "state": best.state,
                             "leg_conf": float(best.kpts[[11, 12, 13, 14, 15, 16], 2].mean())})
    return rows


def run_video(va: VideoAnalyzer, video: str, ann: pd.DataFrame, stride: int) -> list[dict]:
    return replay(va, video, detect_video(va, video, stride), ann)


def load_labels() -> pd.DataFrame:
    ann = pd.read_csv(JAAD / "index.csv")
    # a frame is "stable" if the same pedestrian has the same label STABLE frames before and after
    key = dict(zip(zip(ann.ped, ann.frame), ann.label))
    ann["stable"] = [key.get((p, f - STABLE)) == l and key.get((p, f + STABLE)) == l
                     for p, f, l in zip(ann.ped, ann.frame, ann.label)]
    return ann


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test", "train"], default="val")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fusion", default="motion_first", choices=["motion_first", "equal"])
    ap.add_argument("--motion-model", default="motion_body.json")
    ap.add_argument("--image-model", default="pose_legs_mlp_mix_seed*.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--motion-min-conf", type=float, default=None,
                    help="trust leg movement only if leg keypoint confidence over the window is at least this")
    ap.add_argument("--fallback", default="equal", choices=["equal", "image"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (for a quick check)")
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    ann = load_labels()
    vids = [v for v in videos_for(a.split) if v in set(ann.video)]
    if a.limit:
        vids = vids[: a.limit]
    va = VideoAnalyzer(imgsz=a.imgsz, fusion=a.fusion, motion_model=a.motion_model, image_model=a.image_model,
                       motion_min_conf=a.motion_min_conf, fallback=a.fallback)

    rows = []
    for v in tqdm(vids, desc=f"JAAD {a.split} videos ({a.name})", unit="video"):
        rows += run_video(va, v, ann[ann.video == v], a.stride)
    df = pd.DataFrame(rows)
    tag = f"{a.split}_{a.name}"
    df.to_csv(OUT / f"{tag}.csv", index=False)
    res = {"settings": vars(a), "videos": len(vids), **score(df)}
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1, default=int))

    f = res["all"]
    line = lambda k: f"{k:9}: {100 * f[k]['balanced']:.1f}% ({100 * f[k]['ci95'][0]:.0f}-{100 * f[k]['ci95'][1]:.0f})"
    print(f"\n{tag}: {res['videos']} videos, {res['people']} people, {res['matched_frames']} matched frames")
    for k in ("one_frame", "motion", "fused", "final"):
        print("  " + line(k))
    print(f"  final, stable frames only: {100 * res['stable']['final']['balanced']:.1f}%  "
          f"(standing {100 * f['final']['standing_acc']:.0f}%, walking {100 * f['final']['walking_acc']:.0f}%)")


if __name__ == "__main__":
    main()
