# Pre-registration: the one JAAD test run

Written and committed **before** the test videos are scored. The git hash of the commit that adds this
file is the reference. Any change after the test run means a second, separately reported test run.

## What is locked

| Item | Locked value |
|---|---|
| Primary option | Equal vote (mean of log-odds) of the photo judge and the 2-second "legs + upper-body bob" motion judge, then EMA smoothing (0.4 s) and hysteresis (0.6 / 0.4) |
| Secondary option (exploratory) | "kth1s": the 1-second KTH leg judge (`models/motion_body.json`), photo judge answers until motion exists |
| Reference row (not a candidate) | Photo judge only, same smoothing; shows what video adds over a single frame |
| Photo judge | Pose MLP (23 → 64 → 2), trained on KTH (2 scenes per person, 50 + 50) + up to 50 + 50 JAAD images from **training-split** videos; 5 random draws × 3 seeds, probabilities averaged (`models/final/photo_*.pt`) |
| Motion judge (primary) | Logistic regression on legs + bob features, all JAAD **training-split** windows, classes weighted equally (`models/final/motion_bob2s.json`) |
| Detector / tracker | YOLO26n-pose at 960 px, confidence 0.25, ByteTrack, every 2nd frame (15 FPS), camera estimate on; same code as the training cache |
| Frame matching | Annotated pedestrian (behaviour label, not occluded, ≥ 120 px) matched to the tracked person with box overlap ≥ 0.5 |

Settings are in `models/video_settings.json`; model file hashes and the IDs of every training image and
window are in `models/final/manifest.json`.

## Metrics

- **Primary:** frame-level balanced accuracy (mean of standing and walking accuracy) over all matched
  labelled frames of the 126 test videos. Frames where the system has not given an answer yet count as wrong.
- **Secondary:** per-person balanced accuracy (each person counts once); plain accuracy next to the
  majority-class baseline ("always walking"); macro-F1; standing and walking accuracy.
- **Subsets:** JAAD `motion_direction` LAT (crossing, mostly side view) vs LONG (toward / away);
  small people (annotated box height < 150 px); the 20 test videos not used by `scripts/compare_data.py`.
- **Uncertainty:** 95% ranges from 2,000 bootstrap resamples of **videos**.

## Known prior use of test data (disclosed)

- `scripts/compare_data.py` scored 422 single images from 106 of the 126 test videos
  (`reports/data_comparison.md`). The training-set choice ("mix") is documented as fixed before that run,
  but later decisions were made after seeing it. The 20 untouched test videos are reported separately.
- The upper-body bob features were chosen with an ablation on training + validation windows, and
  confirmed on out-of-fold predictions of the same training videos (`reports/selection_oof.md`). On
  those, the top options were tied; no option is claimed to be better than the others.

## Context, not comparison

Li et al. (2021) report 88.7% plain accuracy and Varytimidis et al. (2018) 85% on JAAD, with different
protocols (and very likely ground-truth boxes). About 87% of JAAD frames are walking, so plain accuracy
is shown next to the majority baseline.
