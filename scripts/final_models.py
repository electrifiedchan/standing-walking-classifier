"""Train the locked final judges (see docs/PREREGISTRATION.md) on JAAD training-split data only.

Photo judge: 5 draws x 3 seeds of the recipe evaluated in scripts/select_oof.py, with all training-split
videos allowed. Motion judge: legs + bob on all training windows. Writes models/final/ and a manifest
with file hashes, the IDs of every training image and window, and a leakage check against the
validation and test splits.

Usage: python scripts/final_models.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from scripts.select_oof import DATA, DRAWS, M2, SEEDS, motion2, photo_heads  # noqa: E402
from scripts.eval_jaad_video import videos_for  # noqa: E402

FINAL = ROOT / "models" / "final"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    FINAL.mkdir(parents=True, exist_ok=True)
    train_v, val_v, test_v = (set(videos_for(s)) for s in ("train", "val", "test"))
    kth = pd.read_csv(DATA / "kth" / "metadata.csv")
    jaad = pd.read_csv(DATA / "jaad_train" / "metadata.csv")
    windows = pd.read_csv(DATA / "tracklets" / "train_windows.csv")
    used_jaad = jaad[jaad.video.isin(train_v)]
    used_win = windows[windows.video.isin(train_v)]

    for d in range(DRAWS):
        for s, h in zip(SEEDS, photo_heads(kth, jaad, train_v, d)):
            h.save(FINAL / f"photo_d{d}_seed{s}.pt")
    motion2(windows, train_v, M2["bob2s"]).save(FINAL / "motion_bob2s.json")

    leak = {"jaad_images_in_val": int(used_jaad.video.isin(val_v).sum()),
            "jaad_images_in_test": int(used_jaad.video.isin(test_v).sum()),
            "windows_in_val": int(used_win.video.isin(val_v).sum()),
            "windows_in_test": int(used_win.video.isin(test_v).sum())}
    assert all(v == 0 for v in leak.values()), leak
    manifest = {
        "files": {p.name: sha(p) for p in sorted(FINAL.glob("*")) if p.name != "manifest.json"},
        "motion_body.json": sha(ROOT / "models" / "motion_body.json"),
        "jaad_images_allowed": sorted(used_jaad.id.tolist()),
        "jaad_image_videos": sorted(used_jaad.video.unique().tolist()),
        "window_videos": sorted(used_win.video.unique().tolist()),
        "note": "Photo heads sample 50 + 50 of the allowed JAAD images per draw (select_oof.photo_heads).",
        "leakage_check": leak,
    }
    (FINAL / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (ROOT / "models" / "video_settings.json").write_text(json.dumps({
        "primary": {"fusion": "equal", "image_model": "final/photo_*.pt", "motion2s": "final/motion_bob2s.json",
                    "motion_min_conf": None, "fallback": "equal", "camera": True, "imgsz": 960, "conf": 0.25},
        "secondary": {"fusion": "motion_first", "image_model": "final/photo_*.pt", "motion_model": "motion_body.json",
                      "motion2s": None, "motion_min_conf": None, "fallback": "equal"},
        "smoothing": {"tau_s": 0.4, "up": 0.6, "down": 0.4},
        "chosen_on": "out-of-fold JAAD training videos (reports/selection_oof.md); see docs/PREREGISTRATION.md"}, indent=1))
    print(json.dumps({"leakage_check": leak, "jaad_images": len(used_jaad), "windows": len(used_win),
                      "files": manifest["files"]}, indent=1))


if __name__ == "__main__":
    main()
