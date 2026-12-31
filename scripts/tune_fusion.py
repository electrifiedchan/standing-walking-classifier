"""Choose when to trust the motion judge, using the JAAD VALIDATION videos only.

Detection and tracking run once per video (the slow part) and are cached; every rule is then
replayed on exactly the same detections. The rule with the best final balanced accuracy on
validation is written to models/video_settings.json. The test videos are not touched here.

Usage: python scripts/tune_fusion.py
Outputs: reports/jaad_video/tune_val.md, reports/jaad_video/tune_val.json, models/video_settings.json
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
from standwalk.video import VideoAnalyzer  # noqa: E402
from scripts.eval_jaad_video import OUT, detect_video, load_labels, replay, score, videos_for  # noqa: E402

STRIDE, IMGSZ = 2, 960
RULES = [("motion decides (current)", "motion_first", None, "equal"),
         ("equal vote", "equal", None, "equal")]
RULES += [(f"motion if legs >= {c:.2f}, else {fb}", "motion_first", c, fb)
          for c in (0.6, 0.7, 0.8, 0.9) for fb in ("image", "equal")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ann = load_labels()
    vids = [v for v in videos_for("val") if v in set(ann.video)]
    va = VideoAnalyzer(imgsz=IMGSZ)
    cache_file = OUT / "cache_val.pkl"
    if cache_file.exists():
        cache = pickle.loads(cache_file.read_bytes())
    else:
        cache = {v: detect_video(va, v, STRIDE) for v in tqdm(vids, desc="Finding people (once)", unit="video")}
        cache_file.write_bytes(pickle.dumps(cache))

    results = []
    for name, fusion, c, fb in tqdm(RULES, desc="Trying rules", unit="rule"):
        va.fusion, va.motion_min_conf, va.fallback = fusion, c, fb
        rows = []
        for v in vids:
            rows += replay(va, v, cache[v], ann[ann.video == v])
        s = score(pd.DataFrame(rows))
        f = s["all"]["final"]
        results.append({"rule": name, "fusion": fusion, "motion_min_conf": c, "fallback": fb,
                        "final": f["balanced"], "ci95": f["ci95"], "standing": f["standing_acc"],
                        "walking": f["walking_acc"], "stable": s["stable"]["final"]["balanced"],
                        "one_frame": s["all"]["one_frame"]["balanced"]})
        tqdm.write(f"  {name:34} final {100 * f['balanced']:.1f}%  (standing {100 * f['standing_acc']:.0f}%, "
                   f"walking {100 * f['walking_acc']:.0f}%)")

    best = max(results, key=lambda r: r["final"])
    (ROOT / "models" / "video_settings.json").write_text(json.dumps(
        {k: best[k] for k in ("fusion", "motion_min_conf", "fallback")} | {"chosen_on": "JAAD validation videos"}, indent=1))
    (OUT / "tune_val.json").write_text(json.dumps(results, indent=1))
    lines = ["Rules tried on the 29 JAAD validation videos (same detections for every rule).", "",
             "| Rule | Final label | 95% range | Standing | Walking |", "|---|---|---|---|---|"]
    for r in results:
        mark = " **(chosen)**" if r is best else ""
        lines.append(f"| {r['rule']}{mark} | {100 * r['final']:.1f}% | {100 * r['ci95'][0]:.0f}–{100 * r['ci95'][1]:.0f} | "
                     f"{100 * r['standing']:.0f}% | {100 * r['walking']:.0f}% |")
    lines.append(f"\nOne frame only, for comparison: {100 * results[0]['one_frame']:.1f}%")
    (OUT / "tune_val.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
