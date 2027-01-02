# Project handbook: Standing vs Walking classifier

Read this first if you are picking up the project (person or AI agent). It records what was built,
why each decision was made, what failed, and how to work in this repository.

Last updated: 22 Dec 2026, after commit `472bde5`.

---

## 1. The task

From the problem statement (`PS - AI , ML (1).pdf`, not in the repo):

> Develop a deep learning model to classify human activity into two categories: Standing (Static) and
> Walking. Use a dataset containing approximately 100 images per class for training and validation.
> Demonstrate the model's inference on a video stream.

Repository: https://github.com/electrifiedchan/standing-walking-classifier (public, branch `main`; renamed from `Eyrov` on 31 Dec 2026, GitHub redirects the old address).
Local folder: `D:\My Projects\Evora` (the folder name is old; the Python package is `standwalk`, renamed from `eyrov` on 31 Dec 2026).

## 2. Current state in one paragraph

A pose-based classifier labels every person in a video as Standing or Walking. YOLO26-pose finds
people and 17 body points, ByteTrack keeps an ID on each person, a small MLP on hip/knee/ankle
positions gives a first guess, and a motion model on the last second of leg movement decides once
it has enough history. Validation (5-fold, split by person, 200 KTH images): **96.0% ± 2.0**.
Outside test (90 images from 7 new Wikimedia clips): **55.6%** single frame; full video pipeline
53% mean over clips. The low outside score is caused by a viewpoint shortcut in KTH (section 6).
It runs on files, webcam and a live YouTube street camera. A submission email was sent; the
candidate was not selected. Work now continues to make the project strong for a portfolio.

## 3. How to run

| Goal | Command |
|---|---|
| One-click install + self-test (Windows) | `setup.bat` |
| Demos (live camera, webcam, file, render) | `demo.bat` |
| Retrain everything with progress bars | `train.bat` (menu) or `train.bat data images motion video` |
| Video on any OS | `python scripts/run_video.py --source <file / 0 / URL> --show [--save out.mp4]` |
| Live camera settings | `--pose-model yolo26s-pose --imgsz 1280 --conf 0.15 --max-height 1080` |
| Raw data (640 MB KTH + clips) | `python scripts/download_data.py` |

Environment: Python 3.10.11, `.venv` in the project folder, PyTorch 2.14.1+cu126, Ultralytics 8.4,
timm 1.0.32, GPU RTX 3050 Laptop (4 GB). Always call `.venv\Scripts\python.exe` by full path;
the user's shell often has a different venv (`D:\Study notes\.venv`) active.

## 4. Repository map

```
standwalk/pose.py        YOLO26-pose wrapper, Person dataclass, is_usable() filter, square_crop()
standwalk/features.py    keypoint normalisation (hip-centred, torso-scaled) + 7 leg features, mirror flip
standwalk/models.py      DINOv3 encoder, MLP Head (train/save/load), MobileNetV3 fine-tune, SigLIP 2 zero-shot
standwalk/motion.py      1-second window features (leg_osc, knee_osc, leglen_osc, drift, scale_rate) + logistic model as JSON
standwalk/video.py       VideoAnalyzer (track, score, fuse, smooth, hysteresis), draw(), run(), open_source()
standwalk/camera.py      UNTRACKED, UNFINISHED: background-motion estimate for camera compensation
scripts/download_data.py   KTH zips + 7 Commons clips; STOCK list = clip metadata, trims, crops, licences
scripts/build_dataset.py   200 KTH crops (folds by person), own-recording crops, 90 stock test crops
scripts/train_eval.py      6 image models: person-grouped 5-fold CV + outside test -> reports/results.*
scripts/train_motion.py    motion model from KTH + promenade (auto-labelled) + own clips
scripts/eval_video.py      full pipeline on 7 clips: image-only / motion-only / fused / final
scripts/run_video.py       CLI for any source
scripts/render_demo.py     annotated demo videos + reports/figures/demo_board.jpg
scripts/label_own.py       auto-label a fixed-camera recording into walking/standing segments
setup.bat / demo.bat / train.bat   Windows launchers (CRLF line endings, see .gitattributes)
data/processed/      kth/ and stock_test/ committed; own/ is local only
models/              small heads committed (*_seed*.pt, motion_*.json); YOLO and MobileNet weights ignored
reports/             results.md/json, video_results.md/json, predictions/, figures/, confusion.png
samples/             demo.mp4 (32 s), demo_preview.gif (README), demo_input.mp4, test_frames/
```

Local only (git-ignored): `data/raw/` (KTH, stock, youtube, own), `reports/live/` (EarthCam
recordings, no reuse licence), `reports/own/`, `guide_build/`, `Eyrov_Interview_Guide.pdf`.

## 5. Data

| Set | Standing | Walking | Source | Use |
|---|---|---|---|---|
| KTH | 100 | 100 | 25 people × 4 scenes. Walking = "walking"; Standing = "handwaving"/"handclapping" (person stays in place) | train + 5-fold CV by person |
| Own recordings | 20 | 20 | `data/raw/own/own_all.mp4`, `own_2.mp4`, labels in `*_labels.json` | always-train (fold −1), not published |
| Stock test | 44 | 46 | 7 Wikimedia Commons clips (CC BY / CC BY-SA) | outside test only |
| Promenade (Brollstock, CC BY) | – | 30 tracks | auto-labelled by whole-track movement, checked by eye | motion model only |
| Railway (Jomy Pullokaran, CC BY) | | | | demo only |
| EarthCam Abbey Road live | | | no reuse licence | live demo only, never commit recordings |

Frame filter: the person must be fully in frame, leg keypoint confidence ≥ 0.5, and tall enough
(KTH ≥ 25% of frame height; stock clips ≥ 64 px). About 20% of KTH walking frames are empty.
Stock-clip passers-by are removed by tracking and keeping tracks visible in ≥ 60% of frames.
All image models get greyscale input, because KTH is greyscale.

## 6. Results and the main finding

| Model | KTH CV (by person) | Outside test |
|---|---|---|
| SigLIP 2 zero-shot | 87.5% | 56.7% |
| MobileNetV3 full frame | 95.5% | 57.8% |
| MobileNetV3 crop | 97.5% | 41.1% |
| DINOv3 ViT-S/16 + linear | 98.5% | 25.6% |
| **Pose legs + MLP (chosen)** | **96.0%** | **55.6%** |
| Pose whole body + MLP | 97.5% | 46.7% |

**Viewpoint shortcut:** KTH standers face the camera, KTH walkers are side-on. The rule
"shoulder width on screen > median = standing" scores 90% on KTH and 43% on the stock clips.

**Legs-apart fix:** on one minute of Abbey Road (`reports/live/raw_60s.mp4`), 17 people had a
confident "walking" photo score but still legs. Equal vote showed them as walking 86% of frames;
"motion decides" (current default, `--fusion motion_first`) 22%. Real walkers: 86% → 87%.

**Detector for far CCTV:** 12 Abbey Road frames: yolo26n @960 = 5.4 people/frame;
yolo26s @1280, conf 0.15 = 9.2. Live runs 13–15 FPS; files 40–50 FPS.

**Video pipeline per clip (final label):** sands 100%, bagrati-standing 100%, crossing 100%,
hongkong 50%, geghard 22%, kobuleti 0%, bagrati-walking 0%. Fails on walking straight toward/away.

Adding the user's recordings to training: crossing 94% → 100%, kobuleti 60% → 14%. One person in
one room does not generalise.

## 7. Decisions and why

1. **Pose model over CNN:** ignores background/clothes, per person, 10 KB, explainable; on the
   outside test it is within ~2 images of the best CNN.
2. **Split by person:** neighbouring frames are near-duplicates; a random split leaks.
3. **Outside test from a different source:** the only way the shortcut showed up.
4. **Torso-length normalisation:** raised arms change box height, not torso.
5. **Motion decides on video:** walking is movement; legs apart is ambiguous in one frame.
6. **Hysteresis 0.6 / 0.4 + 0.4 s smoothing:** stops label flicker.
7. **Shopping-street YouTube clip dropped from motion training:** auto-labeller marked 24 of 31
   walkers as standing (slow motion, long lens).
8. **Drift/scale features excluded from the main motion model:** a moving camera fakes them.
   `standwalk/camera.py` was started to fix this.
9. **DINOv3 via timm** (`vit_small_patch16_dinov3.lvd1689m`) downloads without the gated HF approval.
10. **Own clips and EarthCam recordings are never pushed.**

## 8. Known weak points (what a reviewer will point at)

- Outside-test accuracy 55.6% (single frame) and 53% (video, mean of clips).
- Walking straight toward/away from the camera fails; arm movement while standing confuses motion.
- Outside test is only 7 clips / 90 images: wide uncertainty, no confidence intervals reported.
- The "Standing" class comes from hand-waving/clapping videos.
- Training data has a single viewpoint per class (the cause of the shortcut).
- No unit tests, no CI, Windows-only launchers, no LICENSE file, no notebook.
- README reports numbers that include unpublished own recordings, so a fresh retrain differs slightly.

## 9. Improvement plan (agreed direction, not yet started)

See the latest conversation. Core idea: the task fixes ~100 images per class, not *which* 100.
Rebuild the 100 per class from many people and every viewpoint (JAAD pedestrian dataset has
per-frame standing/walking labels), build a larger held-out test set from separate videos, add
camera-motion compensation, report confidence intervals, then engineering polish.
Rule: never tune on the test set; report whatever the numbers are.

## 9b. Status on 31 Dec 2026 (after the JAAD work)

- JAAD added (`scripts/jaad_index.py`, `build_jaad.py`, `compare_data.py`); results in
  `reports/data_comparison.md`. Final single-frame model: `pose_legs_mlp_mix_seed*.pt`, 78% on the
  422-image JAAD test.
- Video system scored on JAAD validation (`scripts/eval_jaad_video.py`, `tune_fusion.py`):
  one frame 80.7%, "motion decides" 72.1%, equal vote 79.5% (best). `models/video_settings.json`
  records the choice. The JAAD **test** videos have not been used for video scoring yet.
- The live-camera "legs apart 86% → 22%" result is circular (people were selected by the motion
  judge); JAAD human labels favour the equal vote. Correct the README accordingly.
- Waiting on outside research results before step B (motion judge trained on JAAD train videos,
  learned fusion) and step C (camera-motion compensation).
- The full story for learning is in `docs/PROJECT_BOOK.md`.

## 9c. Improvement tasks (agreed 31 Dec 2026, from the outside research)

Rule for all of them: choose on JAAD **validation** videos only; the 126 test videos are run once, at the end.

- [x] T0. Add `LICENSE` (AGPL-3.0, because Ultralytics YOLO is AGPL-3.0).
- [x] T1. Camera-motion compensation (`standwalk/camera.py`): works (estimate found in 100% of JAAD
      frames) but a single image transform cannot handle parallax from a forward-moving car: a walker
      followed by the car looked still, an approached stander looked like he was walking. In the
      ablation it added nothing on top of the leg features (90.1% vs 89.9%).
- [x] T2a/T2c. JAAD tracklets (`scripts/build_tracklets.py`, `standwalk/temporal.py`) and ablation
      (`scripts/ablate_features.py`, `reports/ablation.md`): 1,142 windows, 181 people, 118 videos.
      Upper-body bob (idea 1) is the one addition that helps: 90.1% -> 93.4% overall, toward/away
      62% -> 79%, long-clothes walkers caught 50% -> 67%, false alarms unchanged at 6%. Paired
      resampling: +3.3 points, range -1.0 to +7.9 (better in 93% of resamples). Only 15 standing
      people, so standing results are the weak point.
- [ ] T2. Motion judge trained on JAAD training-video tracklets (human labels), with and without
      compensated movement; then a small GRU on body-point sequences, compared with the logistic model.
- [x] T2 (video). 2-second motion judges trained on JAAD training windows (`scripts/train_motion_jaad.py`,
      `models/motion2s_*_train.json`) and tried in the full video system on validation
      (`scripts/tune_video2.py`, `reports/jaad_video/tune2_val.md`): legs + bob with equal vote 80.8%
      (70–88), legs only 78.0%, old KTH judge 79.5%, "motion decides" always worse; one frame 80.7%.
      `models/video_settings.json` = equal vote + `motion2s_legs_bob_train.json` + camera on.
      The demo (`run_video.py`, `demo.bat`) does NOT use these settings yet; wire them in after T4.
- [ ] T2d (skipped for now). GRU on body-point sequences: only 15 standing people, it would overfit.
- [ ] T3 (NEXT, agreed for 1 Jan 2027). Learned fusion: a small stacker trained on out-of-fold predictions, using reliability signals
      (box height, track age, camera-estimate quality) instead of a fixed equal vote.
- [ ] T4. Lock settings on validation; one run on the JAAD test videos. Report balanced accuracy,
      plain accuracy (for comparison with papers), macro-F1, and front/back, side and small-people subsets.
- [ ] T5. Update README, book and handbook with final numbers; cite Li et al. and Varytimidis et al.
      (their 88.7% / 85% are plain accuracy on mostly-walking test sets).
- [ ] T6. Colab experiment with a large video model (e.g. VideoMAE V2) on JAAD person tracklets:
      an upper bound, and a possible teacher for distilling into the small real-time model.
      The laptop GPU is not a reason to skip big models for experiments; Colab can run them.
      Real-time, per-person inference on modest hardware is a deployment goal, not an excuse.
- [ ] PIE subset for more standing people (asked about, to start with T3): videos are one file per
      ~10-minute drive, about 1.5 GB each, at https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/setNN/;
      annotations for all drives are in the github.com/aras62/PIE repo (MIT). 3–4 drives (~5–6 GB)
      should be enough. The standing class is the evaluation bottleneck (15 standing people in JAAD
      train+val tracklets, 2 of them walking direction LONG).
- Later, optional: person-crop temporal stream, PoseC3D, 3D pose lifting as an ablation.

**Where to restart (1 Jan 2027):** T3 learned fusion. Inputs already on disk: cached detections with
camera estimate `reports/jaad_video/cache_{train,val}_cam.pkl` (git-ignored, about 30 min to rebuild with
`train.bat tracktrain` / `trackval`), windows `data/processed/tracklets/{train,val}_windows.csv`.
Out-of-fold plan: 5 folds by JAAD training video; per fold retrain the pose MLP (KTH + JAAD-train images
without that fold's videos) and the 2-s motion judge, predict on the held-out fold frames, then fit the
stacker on those predictions plus reliability signals. Choose on validation, then T4 (test once).

## 9d. FINAL STATUS (2 Jan 2027): the JAAD test has been run. Do not re-run or tune on it.

- Reviewer loop used for every decision (round 1: leak + circular choices; round 2: out-of-fold
  selection; round 3 pre-flight; round 4 interpretation). Rule: every reviewer claim is re-checked in
  code/data before acting.
- Selection: `scripts/select_oof.py`, `reports/selection_oof.md` (164 training videos, 291 people):
  motion options tied at about 82% frame BA; photo only 75.9%.
- Locked and pre-registered: `docs/PREREGISTRATION.md`, `models/final/` (+ manifest, leakage check),
  `models/video_settings.json`. `VideoAnalyzer` and `run_video.py` defaults now use these.
- **Test** (`scripts/test_once.py`, `reports/test_result.md`): locked system 77.9% (72–83), photo only
  78.6% (73–84), kth1s 76.3%; paired diff −0.7 (−3.6 to +1.9, post-hoc) = tied. 111/126 videos,
  254 people, 65 standing. Plain accuracy 83.2% vs always-walking 91.8%.
- `scripts/test_once.py` refuses to run again (`reports/test_started.json`). Any new idea (prior
  shift, PIE, new motion judge) must be a new pre-registration on new data, reported separately.
- Known launcher quirk: long Python steps sometimes finish (results written) without `last_run.txt`
  getting "DONE". Check the output files, not only the log.

## 9e. Phase 2: raise accuracy honestly (started 2 Jan 2027, committed BEFORE any PIE download)

- **PIE set03 is the new held-out test.** Nothing from set03 (videos or labels) is opened, counted
  or used until a new pre-registration is committed. Code must refuse set03 (see `PIE_TEST_SETS`).
- Training / selection: PIE set01, set02, set05 (about 9.4 GB), plus JAAD training videos.
  set04 / set06 only if more standers are needed. Splits are by set (clips within a set are continuous).
- Order: (1) post-hoc diagnosis of why the motion judge failed on JAAD test standers (hypotheses only);
  (2) PIE tracklets, motion judge with many more standers; (3) at most a 5-feature reliability stacker;
  (4) class-prior offset as a pre-registered second operating point, not the headline. 3-s window dropped.
- Adoption rule: a change counts only if it helps on BOTH JAAD out-of-fold and PIE out-of-fold.
- New test bootstrap: over pedestrians (or video × minute blocks), because set03 has only 19 videos.
- Keep a compliant variant capped at about 100 training people per class.
- The JAAD test may be reported again only as a labelled "second look".

## 9a. Pending small tasks

- [x] `train.bat`: old "Eyrov" title replaced (never edit a .bat while a run uses it;
      cmd reads a running .bat file line by line, so editing it mid-run can break the run).
- [ ] Rebuild the local interview guide PDF later, only if the user asks (it still says "Eyrov").

## 10. Working rules for agents

- **Explain every step in simple English** (the user is learning; Hinglish is welcome). Report what
  was done, why, and the result after each step.
- **Talk before doing** for anything big: propose options with trade-offs and wait.
- **Training must run in a visible window** with progress bars: use `train.bat`
  (`Start-Process cmd.exe '/c "train.bat" <steps>'`) and poll `reports/last_run.txt`.
- **Commits:** small steps, author `electrifiedchan <chandankushal1520@gmail.com>`, **no AI
  co-author trailer**. Push after each verified step.
- **Licences:** only CC0 / CC BY / CC BY-SA or dataset licences that allow this use. Credit authors.
- **Verify by looking:** make contact sheets / screenshots and view them before claiming success.

## 11. Gotchas

- PowerShell output gets truncated or wrapped into one word per line. Write results to a file and
  read it with the file tool. Long commands may return "exit code unknown" while still running.
- `Out-File -Encoding utf8` in Windows PowerShell 5.1 writes a BOM. Python then fails on
  `json.load` (use `encoding="utf-8-sig"`) or on source files ("U+FEFF"). Write files with
  `[IO.File]::WriteAllText(..., (New-Object Text.UTF8Encoding $false))`.
- Scripts must run from the project root (`sys.path.insert(0, ROOT)`); ad-hoc scripts need
  `PYTHONPATH` set to the root.
- `.bat` files need CRLF line endings (`.gitattributes` enforces it).
- Set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` and `PYTHONWARNINGS=ignore` to keep logs readable.
- Pexels and Pixabay return HTTP 403 to automated downloads; use Wikimedia Commons or CC YouTube
  via `yt-dlp`. EarthCam live needs a video-only format (`-f 232` / `270`).
- GitHub does not play MP4 on file pages; the README uses `samples/demo_preview.gif` plus a
  raw.githubusercontent.com link.
- ffmpeg `drawtext` fails here (no fontconfig); draw text with OpenCV.
- `build_dataset.py` wipes and rebuilds `data/processed/{kth,own,stock_test}` on each run.
- Renaming the local folder breaks `.venv` (absolute paths); run `setup.bat` again after.
