"""Compare motion judges inside the full video system, on the JAAD VALIDATION videos only.

Uses the cached detections (with camera estimate) from build_tracklets.py, so every setting sees
exactly the same people and tracks. The motion judges here were trained on TRAINING videos only.
The best setting is written to models/video_settings.json.

Usage: python scripts/tune_video2.py
Outputs: reports/jaad_video/tune2_val.md, reports/jaad_video/tune2_val.json
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.pose import Person  # noqa: E402
from standwalk.video import VideoAnalyzer  # noqa: E402
from scripts.eval_jaad_video import OUT, load_labels, replay, score, videos_for  # noqa: E402

SHAPE = (1080, 1920, 3)
SETTINGS = [
    ("1-s leg judge (KTH), equal vote", None, "equal"),
    ("1-s leg judge (KTH), motion decides", None, "motion_first"),
    ("2-s legs (JAAD), equal vote", "motion2s_legs_train.json", "equal"),
    ("2-s legs (JAAD), motion decides", "motion2s_legs_train.json", "motion_first"),
    ("2-s legs + bob (JAAD), equal vote", "motion2s_legs_bob_train.json", "equal"),
    ("2-s legs + bob (JAAD), motion decides", "motion2s_legs_bob_train.json", "motion_first"),
]


def expand(video_cache):
    """Compact cache -> [(frame, t, [Person], shape)] for VideoAnalyzer.update."""
    out = []
    for i, t, people in video_cache:
        ps = [Person(box, 1.0, k, tid, {"kref": kr, "cam_ok": ok}) for tid, box, k, kr, ok in people]
        out.append((i, t, ps, SHAPE))
    return out


def main() -> None:
    ann = load_labels()
    cache = pickle.loads((OUT / "cache_val_cam.pkl").read_bytes())
    vids = [v for v in videos_for("val") if v in cache]
    results = []
    for name, m2, fusion in tqdm(SETTINGS, desc="Trying settings on validation videos", unit="setting"):
        va = VideoAnalyzer(imgsz=960, fusion=fusion, motion2s=m2)
        rows = []
        for v in vids:
            rows += replay(va, v, expand(cache[v]), ann[ann.video == v])
        s = score(pd.DataFrame(rows))
        f = s["all"]["final"]
        results.append({"setting": name, "motion2s": m2, "fusion": fusion, "final": f["balanced"], "ci95": f["ci95"],
                        "standing": f["standing_acc"], "walking": f["walking_acc"],
                        "motion_only": s["all"]["motion"]["balanced"], "one_frame": s["all"]["one_frame"]["balanced"],
                        "people": s["people"], "frames": s["matched_frames"]})
        tqdm.write(f"  {name:40} final {100 * f['balanced']:.1f}%  motion alone {100 * s['all']['motion']['balanced']:.1f}%  "
                   f"(standing {100 * f['standing_acc']:.0f}%, walking {100 * f['walking_acc']:.0f}%)")
    best = max(results, key=lambda r: r["final"])
    (ROOT / "models" / "video_settings.json").write_text(json.dumps(
        {"fusion": best["fusion"], "motion2s": best["motion2s"], "camera": True,
         "chosen_on": "JAAD validation videos (tune_video2.py)"}, indent=1))
    (OUT / "tune2_val.json").write_text(json.dumps(results, indent=1))
    lines = [f"Full video system on {len(vids)} JAAD validation videos ({results[0]['people']} people, "
             f"{results[0]['frames']} labelled frames). Same cached detections for every row.", "",
             "| Setting | Final video label | 95% range | Motion judge alone | Standing | Walking |", "|---|---|---|---|---|---|"]
    for r in results:
        mark = " **(chosen)**" if r is best else ""
        lines.append(f"| {r['setting']}{mark} | {100 * r['final']:.1f}% | {100 * r['ci95'][0]:.0f}–{100 * r['ci95'][1]:.0f} | "
                     f"{100 * r['motion_only']:.1f}% | {100 * r['standing']:.0f}% | {100 * r['walking']:.0f}% |")
    lines.append(f"\nOne frame only, same frames: {100 * results[0]['one_frame']:.1f}%")
    (OUT / "tune2_val.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
