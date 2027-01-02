# Pre-registration 2: the one PIE set03 test

Committed **before** any PIE set03 video is downloaded or any set03 label is extracted. The commit that
adds this file is the reference. Phase 1 (the JAAD test) is in `docs/PREREGISTRATION.md`.

## Why a second test

The JAAD test tied the video system with the photo judge (77.9% vs 78.6%), while out-of-fold data
predicted a 6–8 point lead. Out-of-fold analysis (phase 2) shows the lead comes mainly from frames where
the camera car is **stopped**: JAAD +20, PIE +14 points; with the car **moving**: +3 and +2. The JAAD test
had few stopped-car standing frames. PIE set03 is an independent place to check this.

## Locked

| Item | Value |
|---|---|
| Primary system | Unchanged from phase 1: equal vote of the photo judge (`models/final/photo_*.pt`, 15 heads) and the 2-s legs + bob motion judge trained on JAAD only (`models/final/motion_bob2s.json`); EMA 0.4 s, hysteresis 0.6 / 0.4 |
| Primary comparison | Primary system minus photo judge only (same smoothing), frame balanced accuracy |
| Secondary row | "Motion first: M1": photo judge until motion exists, then M1 (`models/final/motion_M1.json`, legs + bob, JAAD + PIE set01/02/05 windows) |
| Reference row | Photo judge only |
| Detection | YOLO26n-pose 960 px, conf 0.25, ByteTrack, camera estimate on, every 2nd frame, only around labelled frames (`scripts/pie_tracklets.py` `segments()`: gaps < 2 s merged, 1 s lead-in, tracker reset per segment) |
| Labels | PIE `action` standing / walking, not occluded, box ≥ 120 px, matched to a track at box overlap ≥ 0.5 |
| Clips | All 19 set03 clips in `data/raw/pie/set03_listing.txt` (names and byte sizes from the server, hashed in `models/final/manifest_pie.json`) |
| Files | Hashes of every model in `models/final/manifest_pie.json`; checked at start |

## Predictions (written before the test)

- Car stopped (OBD speed < 1 km/h): primary beats photo by about **+10 points or more**.
- Car moving: about **+2**, i.e. roughly a tie.
- Overall: somewhere in between, depending on how many standing frames are car-stopped.

## Metrics and uncertainty

- Primary metric: frame balanced accuracy; frames with no answer yet count as wrong.
- Also: standing and walking accuracy, per-person balanced accuracy, plain accuracy next to the
  majority-class baseline, macro-F1, share of frames with a motion answer.
- Subsets: car stopped / car moving (OBD speed < 1 km/h); small people (box < 150 px).
- 95% ranges: 2,000 bootstrap resamples of **blocks** = runs of one ego state (stopped / moving) within
  a clip, cut into pieces of at most 60 s. Pedestrian bootstrap also reported. Differences are paired.

## Rules

- `scripts/test_pie.py` checks model and listing hashes, refuses uncommitted code, refuses a second start.
- set03 labels are extracted from `annotations.zip` / `annotations_vehicle.zip` only inside the test run;
  their hashes are logged.
- A **parity run** of the same script on set01/02/05 (`--parity`, not the test) must reproduce the
  out-of-fold numbers of the photo-only and primary rows closely enough (it uses the final models, so small
  differences are expected) before set03 is scored.
- Task rule: the photo judge is trained on 100 images per class (50 KTH + 50 JAAD per class). Video windows
  for the motion judge are additional tracking data, stated openly.
- The result is reported as it comes out. Nothing is changed after it.

## Amendment 1 (2 Jan 2027, after a pre-flight review, before any set03 clip was complete)

Harness changes only; models, options, metrics and subsets are unchanged.
- The test starts only if all 19 listed clips are present with exactly the listed byte sizes and nothing
  else, and no set03 annotations or test cache exist yet.
- After extraction it requires 19 annotation and 19 OBD files; it stops if any clip with labels ends up
  with no scored frames or if OBD data misses a labelled frame. Frames per clip are reported.
- Hashes of the YOLO weights, the ByteTrack config and both annotation zips, plus library versions, are
  recorded. The start record is committed to git immediately.
- **Resume rule:** if the run crashes, it may be resumed only if no result exists and git HEAD and every
  recorded hash are identical to the first start; each resume is logged.
- Block bootstrap uses each frame's own time stamp (not an assumed 30 FPS); resamples missing a class are
  dropped and counted.
- The parity run was repeated after these changes.
