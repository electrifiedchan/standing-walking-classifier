"""Phase 2: train the pre-registered SECONDARY motion judge M1 (legs + bob on JAAD training windows +
PIE set01/02/05 windows) and write models/final/manifest_pie.json with hashes of every file the PIE test
uses. The primary system is unchanged (models/final/ from phase 1).

Usage: python scripts/final_models_pie.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from scripts.select_oof_pie import COLS, PIE_TEST_SETS, TRACKS, fit  # noqa: E402

FINAL = ROOT / "models" / "final"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    jw = pd.read_csv(TRACKS / "train_windows.csv").assign(source="jaad")
    pw = pd.read_csv(TRACKS / "pie_windows.csv").assign(source="pie")
    assert not set(pw.set) & PIE_TEST_SETS
    fit(pd.concat([jw, pw], ignore_index=True), COLS["M1"]).save(FINAL / "motion_M1.json")
    files = sorted(p for p in FINAL.glob("*") if not p.name.startswith("manifest"))
    manifest = {"files": {p.name: sha(p) for p in files},
                "motion_body.json": sha(ROOT / "models" / "motion_body.json"),
                "pie_training_sets": sorted(pw.set.unique()), "pie_windows": len(pw),
                "pie_standing_people_in_windows": int(pw[pw.label == "standing"].ped.nunique()),
                "set03_listing_sha": sha(ROOT / "data" / "raw" / "pie" / "set03_listing.txt")}
    (FINAL / "manifest_pie.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
