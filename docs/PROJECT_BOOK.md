# The project book: Standing vs Walking

The full story of this project, from the first day, in plain English: what we did, why, what
worked, what failed, and what we learned. Read it to understand the project without running anything.

**How to use this file.** It is a source of facts, not a set of prepared answers. To prepare for an
interview, give this file to a person or an AI and ask it to generate questions from any angle
(technical, design, failure, behavioural) and check answers against it. Chapters 1–18 tell the story;
chapters 19–23 are reference material: every number with its conditions, every decision with the
alternatives, exact model settings, who did what, and open questions.
Rule for anyone using it: **only use numbers written here; do not invent results.**

For quick reference (files, commands, rules for agents), see `PROJECT_HANDBOOK.md`.

---

## Contents

1. The task
2. Planning: how to be different
3. Getting the data
4. Checking the data
5. Building the dataset
6. Six models, and a surprise
7. The shortcut
8. From photos to video
9. Your own recordings
10. The live street camera
11. People standing with legs apart
12. Packaging and submission
13. After the submission: JAAD
14. Does varied data fix the shortcut?
15. The video system on JAAD
16. Where we are now
17. Lessons
18. Words used in this book
19. Fact sheet: every number and what it was measured on
20. Decision log: what we chose, what else we considered, why
21. Technical details: models and settings
22. Who did what
23. Open questions and things not yet proven

---

## 1. The task

The company sent a one-paragraph problem statement:

> Develop a deep learning model to classify human activity into two categories: Standing (Static)
> and Walking. Use a dataset containing approximately 100 images per class for training and
> validation. Demonstrate the model's inference on a video stream.

Deadline: the same day. Hardware: a laptop with an RTX 3050 GPU (4 GB).

## 2. Planning: how to be different

The usual submission: download images, train a CNN on a random split, report about 98%, and run it
on a video with one flickering label for the whole frame.

Our starting idea: **one photo often cannot tell walking from standing.** A walker caught with
feet together looks like someone standing. Walking is movement, so on video we should use movement.

Decisions made at the start:

- Compare several kinds of model, not just one.
- **Split validation by person**, never randomly. Neighbouring video frames are almost identical, so a
  random split puts near-copies in both training and validation, and the score becomes fake.
- Test on footage from a **different source** as well.
- Label **each person separately** on video, with tracking.
- Train on the laptop, not Colab: the models are small, and Colab adds upload and timeout trouble.

## 3. Getting the data

- No ready-made "standing vs walking" image dataset existed. HMDB51's "stand" means standing *up*;
  UCI HAR is phone-sensor data, not images.
- **KTH Actions** (2004, 25 people, 4 scenes, 160×120 greyscale) was chosen. Walking = "walking";
  Standing = "handwaving" and "handclapping", because the person stands in one place.
- Two helper agents downloaded KTH (299 videos) and 7 colour clips from **Wikimedia Commons**
  (Pexels and Pixabay block automated downloads with HTTP 403).
- Later, CC BY YouTube clips came from links the user found with Gemini: a lakeside promenade, a
  shopping street, a railway platform. EarthCam's Abbey Road live stream was used for live demos only
  (no reuse licence, so nothing from it is published).

## 4. Checking the data

Nothing was trusted without checking:

- Every video was decoded to the end; licences were re-read directly from Wikimedia's API.
- Frames were pulled out and **looked at** as contact sheets.
- Findings:
  - about **20% of KTH walking frames contain no person** (they walk out of view), about 8% show only part of one;
  - in a test clip, a woman with a stroller walking past "standing" people would have received the clip's label.

A first attempt to measure "is a person present" by comparing frames with the background failed for
standing people: someone who never moves becomes part of the background. The pose model did this job
properly afterwards.

YOLO26-pose was tested on the tiny KTH frames before building anything on it: it found a person in
80% of walking frames and 100% of standing frames, with leg confidence around 0.9.

## 5. Building the dataset

- One frame per person, per scene, per class: 25 × 4 = **100 images per class**.
- A frame is kept only if the pose model finds a full-body person (not touching the frame edge) with
  confident leg points.
- 5 folds by person: 5 people per fold, 20 + 20 images.
- The outside test set: 90 images from the 7 Commons clips. People are tracked through each clip
  and only those visible for most of it are kept, so passers-by do not get the clip's label.

## 6. Six models, and a surprise

All models got greyscale input (KTH is greyscale), so colour could not be a clue.

| Model | Home test (KTH, by person) | Outside test (new clips) |
|---|---|---|
| SigLIP 2, zero-shot | 87.5% | 56.7% |
| MobileNetV3, whole frame | 94.5% | 56.7% |
| MobileNetV3, person crop | 97.0% | 37.8% |
| DINOv3 + linear head | 99.5% | 41.1% |
| Pose legs + MLP | 98.0% | 48.9% |
| Pose whole body + MLP | 99.5% | 46.7% |

Every model was excellent at home and close to a coin flip outside. Something was wrong with what
the models had learned.

## 7. The shortcut

In KTH, every standing person **faces the camera** and every walker is **seen from the side**. On
screen, standers have wide shoulders and walkers narrow shoulders.

A one-line rule, "shoulders wide on screen = standing", scored **90% on KTH and 43% on the new clips**.
It knows nothing about walking. The models had learned the camera angle.

This is called **shortcut learning**, and it became the main finding of the project. A random
validation split would never have shown it; only the outside test did.

## 8. From photos to video

The video system, step by step:

1. **YOLO26-pose** finds people and 17 body points.
2. **ByteTrack** keeps the same ID on the same person.
3. **Photo judge**: the pose MLP on one frame.
4. **Motion judge**: a small logistic regression on the last second of leg movement
   (how much the ankle gap, knee angles and leg lengths change).
5. **Smoothing** and a margin before switching (60% / 40%) so labels do not flicker.

It ran at 40–50 FPS. First results on the 7 clips: clear clips perfect, but walking toward or away
from the camera failed.

The motion judge was also trained on 30 walkers from the promenade clip, labelled automatically by
how they crossed the frame and checked by eye. The shopping-street clip was **dropped**: the
auto-labeller called 24 of 31 walkers "standing", because the clip is in slow motion with a long lens.

Training was moved into a visible window (`train.bat`) with progress bars, at the user's request.

## 9. Your own recordings

The user recorded two clips at home: walking toward, away and sideways, and standing from the
front, side and back. They were labelled second by second from how the person moved through the frame.

Adding them to training helped one clip (street crossing 94% → 100%) and hurt another (Kobuleti,
walking away, 60% → 14%). **One person in one room is not enough variety.** They are not published.

## 10. The live street camera

The user suggested running on live CCTV. The Abbey Road camera worked, but it **missed many people**:
it is high and far away. On the same 12 frames:

- default detector (small model, 960 px): 5.4 people per frame;
- larger YOLO26s-pose at 1280 px, confidence cut-off 0.15: **9.2**.

That became the live setting. It runs at 13–15 FPS.

## 11. People standing with legs apart

The user noticed people standing with legs apart being called Walking. In one photo, legs apart
looks like a step. The rule was changed so that **leg movement decides** once half a second of
history exists.

On one recorded minute of the live camera, 17 people had a confident "walking" photo score but
still legs. With an equal vote they were shown as walking 86% of the time; with "motion decides", 22%.

**Correction made later (chapter 15):** those 17 were picked *by* the motion judge saying "legs still".
No human labelled them. So this showed the rule does what it says, not that it is more correct.
Human-labelled JAAD data later showed the opposite overall.

## 12. Packaging and submission

- `setup.bat` (one-click install and self-test), `demo.bat` (live camera, webcam, file),
  `train.bat` (retraining with progress).
- A README written for a reviewer with one minute, confusion matrices, a 32-second demo video.
- Commits in small steps under the user's name only.
- A mistake caught after sending: GitHub **does not play MP4 files** on its file page, so the demo
  link looked empty. Fixed with an animated GIF preview in the README and a direct video link.
- The email was sent. The user was not selected. Work continued to make the project strong.
- The repository was renamed to `standing-walking-classifier`, the code package to `standwalk`.

## 13. After the submission: JAAD

Key idea: the task fixes **about 100 images per class**, not *which* 100. If the 100 come from many
people seen from every angle, the camera-angle shortcut cannot work.

**JAAD** (York University): 346 street videos from a car, with a human "standing" or "walking" label
on every frame for each pedestrian. Videos CC BY 4.0, annotations MIT.

- 77,639 usable person boxes: **191 different people standing, 582 walking**.
- Only frames whose label is unchanged for ±0.5 s were used, so moments of starting or stopping are
  skipped (a contact sheet showed one or two "standing" crops mid-step near such moments).
- JAAD's own split: 220 videos for training, 126 for testing, no overlap.
- Training set: 88 standing + 100 walking from 148 different people (only 88 standers passed the
  quality rules even after allowing a second image per person).
- Test set: **422 images, 255 people, 106 videos**.

## 14. Does varied data fix the shortcut?

The same models, about 100 images per class each time, trained on KTH, JAAD, or a half-and-half mix.
The mix was chosen as the final set **before** looking at test results. Balanced accuracy, 95%
range from resampling people:

| Model | Trained on | JAAD test (255 people) | Commons clips (90) |
|---|---|---|---|
| Pose legs + MLP | KTH | 79% (73–85) | 49% (39–58) |
| Pose legs + MLP | JAAD | 74% (66–80) | 48% (37–58) |
| **Pose legs + MLP** | **Mix (final)** | **78% (72–83)** | **60% (51–68)** |
| DINOv3 | KTH → Mix | 53% → 74% | 41% → 43% |
| MobileNet crop | KTH → Mix | 54% → 66% | 54% → 56% |

What it means:

- On a large, fair test the chosen model scores about **78%**. The earlier 55.6% came from 7 small
  clips with the hardest cases.
- Varied data helps **image models** a lot. Trained on KTH, MobileNet called almost everyone
  standing on JAAD (walkers 23% correct): the shortcut, measured on 255 people.
- The **pose model barely needs it**: it only sees body points, not background or clothes.
- Caveat: many JAAD pedestrians cross in front of the car and are seen side-on, like KTH walkers.
- On the hard Commons clips the mix helps (49% → 60%), but the ranges overlap; 90 images are too few to prove it.
- **One frame tops out around 75–80%** on real streets. Many single frames really are ambiguous.

## 15. The video system on JAAD

JAAD labels every frame, so the whole video system can be scored against humans. Rule: improve
only on the **29 validation videos**, lock the settings, run the 126 test videos **once**.

First result on validation (48 people, 2,648 labelled frames):

| Answer | Balanced accuracy |
|---|---|
| One frame only | 80.7% |
| Leg movement only | 79.8% |
| Final video label ("motion decides") | 72.1% |

The video label was **worse than one frame**. The worst case, looked at frame by frame: a woman in a
long fur coat **walking away** while the car follows her for 30 seconds. Her legs are hidden and seen
from behind, so the motion judge says "still". The photo judge was right. She alone is 19% of the
walking frames in validation.

Detections were then cached and 10 fusion rules replayed on exactly the same detections:

- trusting leg movement only when leg keypoints are confident **did not help**: YOLO reports
  confident leg points even under a coat, because it guesses where legs probably are;
- **equal vote** was best: **79.5%** (standing 80%, walking 79%), still just below one frame.

Conclusion: the motion judge, trained mostly on KTH (side views, still camera), does not understand
walking toward or away from the camera, or walking filmed from a moving car.

## 15b. The honest ending: leak, fair selection, and one test run

**A reviewer loop.** From here on, every decision was reviewed by a second AI acting as a sceptical
senior ML engineer. Its claims were re-checked in code and data before acting. Four rounds:

1. **Round 1 found a leak:** the photo judge's JAAD images included 17 from validation videos (11 of
   them standing). Without them, one-frame validation fell from 80.7% to 67.9%. It also found that the
   test videos had been used once before (`compare_data.py`, 422 images), that the upper-body rhythm
   features were picked on the same data that later "confirmed" them, that different answers were
   scored on different frames, and that learned fusion had learned "short track = standing".
2. **Round 2, fair selection** (`reports/selection_oof.md`): every option scored on the same 14,784
   frames of 164 training videos (291 people, 79 standing), with judges that never saw those videos,
   5 random draws of the photo judge. Motion options tied at about 82%; photo only 75.9%.
   The reviewer's conclusion: no option is reliably better than another, so pick one **in advance**.
3. **Pre-registration** (`docs/PREREGISTRATION.md`): locked system = equal vote of photo judge and
   2-s legs + rhythm judge; secondary = 1-s KTH judge; metrics, subsets and bootstrap written down and
   committed first. Final judges trained on training-split data only, with an automatic leakage check.
   The offline replay matched the live system on 441 of 441 person-frames. A pre-flight review
   hardened the test script (runs once, checks model hashes, refuses uncommitted code).
4. **The test** (`reports/test_result.md`), 111 of 126 test videos, 254 people (65 standing):

| | Balanced accuracy | Standing | Walking |
|---|---|---|---|
| Locked system | 77.9% (72–83) | 71.7% | 84.2% |
| Photo judge only | 78.6% (73–84) | 75.8% | 81.4% |
| 1-s KTH judge | 76.3% (70–82) | 67.1% | 85.4% |

The video system **tied** the photo judge (paired difference −0.7, range −3.6 to +1.9, post-hoc).
Post-hoc reason: on test standing frames the motion judge was right 63% of the time (87% out-of-fold),
the photo judge 84%. Plain accuracy 83.2% is below the always-walking 91.8%, because both classes were
weighted equally in training.

The result was reported exactly as it came out. Nothing was tuned afterwards.

## 16. Where we are now

- Final single-frame model: pose MLP trained on the mix, 78% on the JAAD test.
- Video system: equal vote is best on validation (79.5%), not yet better than one frame (80.7%).
- Planned next: train the motion judge on JAAD's training videos with human labels and learn how much
  to trust each judge; then camera-motion compensation; then one locked run on the test videos.
- Paused for outside research on datasets and methods (prompt in the conversation of 31 Dec 2026).

## 17. Lessons

1. **A high score on one dataset proves little.** Test on data from another source.
2. **Look for shortcuts.** A one-line rule that scores well is a warning sign.
3. **Split by person (or video), never randomly**, when frames come from video.
4. **Look at the data and the mistakes yourself.** The empty frames, the passer-by, the slow-motion
   clip and the woman in the coat were all found by looking, not by numbers.
5. **Never tune on the test set.** Improve on validation, lock, test once, report whatever comes out.
6. **Check what your evidence really shows.** The legs-apart result was circular; human labels later disagreed.
7. **Simple, explainable models are worth a lot.** The pose MLP is 10 KB and held up best.
8. **Small details break demos:** MP4 on GitHub, .bat line endings, editing a .bat while it runs.

## 18. Words used in this book

| Word | Meaning |
|---|---|
| Balanced accuracy | Average of "standers correct" and "walkers correct", fair when one class is bigger |
| Cross-validation | Split data into parts; train on all but one, test on that one; repeat for each part |
| Data leakage | Test data too similar to training data, so the score is fake |
| Shortcut learning | The model uses an easy clue that works on training data but is not the real thing |
| Keypoints / pose | Body points such as shoulders, hips, knees, ankles |
| Tracking | Following the same person across frames with an ID |
| Fusion | Combining the photo judge and the motion judge into one answer |
| Hysteresis | Switching the label only when the evidence is clearly past a margin |
| Validation set | Data used to improve the system; the test set is kept for one final check |
| 95% range | The range where the true score probably lies, given how few examples we have |

---

## 19. Fact sheet: every number and what it was measured on

Each number is only meaningful with its conditions. "Balanced" = mean of standing accuracy and
walking accuracy. Ranges are 95% intervals from resampling people (JAAD) or images (Commons).

### Data

| Fact | Value |
|---|---|
| KTH videos downloaded | 299 (100 walking, 100 handwaving, 99 handclapping; one missing in KTH itself) |
| KTH format | 160×120, greyscale, 25 FPS, static camera, 25 people, 4 scenes |
| KTH walking frames with no person | about 20%; about 8% more show only part of a person |
| KTH training set | 100 standing + 100 walking, one per person per scene, 5 folds of 5 people |
| Commons outside test | 7 clips, 90 images (44 standing, 46 walking) |
| Own recordings | 2 clips (13 s and 60 s); 20 + 20 images and 138 one-second windows used for training; not published |
| JAAD | 346 videos, 1920×1080, 30 FPS, filmed from a car; CC BY 4.0 videos, MIT annotations |
| JAAD usable boxes | 77,639 (67,850 walking, 9,789 standing); 191 people standing, 582 walking |
| JAAD training set | 88 standing + 100 walking, 148 people, 110 videos |
| JAAD test set (images) | 422 images (54 standing, 368 walking), 255 people, 106 videos, no video shared with training |
| JAAD validation (video) | 29 videos, 48 people, 2,648 labelled frames (267 standing, 2,381 walking) |

### Image models on KTH only (first run, chapter 6)

| Model | KTH CV by person | Commons (accuracy) |
|---|---|---|
| SigLIP 2 zero-shot | 87.5% ± 2.2 | 56.7% |
| MobileNetV3 whole frame | 94.5% ± 2.4 | 56.7% |
| MobileNetV3 crop | 97.0% ± 2.4 | 37.8% |
| DINOv3 + linear | 99.5% ± 1.0 | 41.1% |
| Pose legs + MLP | 98.0% ± 1.9 | 48.9% |
| Pose whole body + MLP | 99.5% ± 1.0 | 46.7% |

After adding the 40 own images to training: pose legs 96.0% ± 2.0 CV (93/100 standing and 99/100
walking correct) and 55.6% on Commons. These were the submitted numbers.

### The shortcut

| Rule "shoulders wide on screen = standing" | Accuracy |
|---|---|
| KTH | 90% |
| Commons | 43% |

### Training-set comparison (balanced; chapter 14)

| Model | Trained on | CV inside training set | JAAD test | Commons | JAAD standing / walking |
|---|---|---|---|---|---|
| Pose legs + MLP | KTH | 98.0% | 79.1% (73–85) | 48.6% (39–58) | 80% / 79% |
| Pose legs + MLP | JAAD | 76.3% | 73.5% (66–80) | 47.8% (37–58) | 70% / 77% |
| Pose legs + MLP | Mix | 85.1% | 77.7% (72–83) | 59.5% (51–68) | 89% / 67% |
| DINOv3 + linear | KTH | 99.5% | 52.9% (46–60) | 41.0% (31–51) | 37% / 69% |
| DINOv3 + linear | JAAD | 75.4% | 71.4% (63–79) | 46.1% (37–55) | 63% / 80% |
| DINOv3 + linear | Mix | 84.2% | 73.6% (67–80) | 43.4% (33–53) | 74% / 73% |
| MobileNetV3 crop | KTH | 93.0% | 54.0% (48–60) | 53.8% (44–63) | 85% / 23% |
| MobileNetV3 crop | JAAD | 64.9% | 68.3% (62–75) | 54.5% (45–65) | 61% / 76% |
| MobileNetV3 crop | Mix | 71.4% | 65.7% (59–72) | 55.9% (46–66) | 72% / 59% |

### Motion judge

| Fact | Value |
|---|---|
| Training windows | KTH 4,307 (1,229 walking, 3,078 standing), promenade 518 walking, own 113 walking + 25 standing |
| Accuracy on unseen KTH people | 96.0% ± 2.9 (one-second windows) |
| Learned weights | knee change 4.8, ankle-gap change 6.1, leg-length difference 11.2 |

### Video system

| Measurement | Value |
|---|---|
| Speed, video files (laptop RTX 3050) | 40–50 FPS |
| Speed, live 1080p with the larger detector | 13–15 FPS |
| Abbey Road, people found per frame (same 12 frames) | 5.4 default → 9.2 larger detector at 1280 px, conf 0.15 |
| Live minute, 17 "photo walking, legs still" people shown as walking | 86% equal vote → 22% motion decides (circular, see chapter 11) |
| Commons clips, video label (older models, "motion decides") | 100% on 3 clear clips; 50%, 22%, 0%, 0% on the hard ones; mean 53% |
| JAAD validation: one frame / motion / final ("motion decides") | 80.7% / 79.8% / 72.1% |
| JAAD validation: final with equal vote (best of 10 rules) | 79.5% (67–88), standing 80%, walking 79% |
| JAAD validation: legs-confidence rules | 72.1% for thresholds 0.6–0.8, 74.5% at 0.9 |

## 20. Decision log: what we chose, what else we considered, why

| Decision | Alternatives considered | Why this one |
|---|---|---|
| Train on the laptop | Google Colab GPU | Models are small (seconds to minutes); Colab needs uploads and disconnects; the demo runs locally anyway |
| KTH as first dataset | collect own photos; Kaggle "HAR" sets; HMDB51 | Kaggle HAR is phone-sensor data; HMDB51 "stand" means standing up; KTH has subject IDs for a clean split |
| Standing = hand-waving / clapping | no standing class in KTH otherwise | The person stands in place; the pose model uses only torso and legs, so arms cannot leak the label |
| Split by person / by video | random split | Neighbouring frames are near-copies; a random split inflates the score |
| Outside test from another source | only cross-validation | Shares no biases with training; it is what revealed the shortcut |
| Greyscale input for image models | colour | KTH is greyscale; removes colour as a train/test difference |
| Pose keypoints + small MLP (final) | fine-tuned CNN, DINOv3, zero-shot SigLIP 2 | Ignores background and clothes, works per person, 10 KB, explainable; best or tied on outside tests |
| Normalise by torso length | by box height | Raised arms change box height, not the torso |
| Left/right mirror augmentation, 3 seeds averaged | none | Left vs right leg should not matter; averaging reduces luck with 200 images |
| Motion judge: logistic regression on 3 leg features | temporal neural network (e.g. a graph network on skeletons) | Little labelled video; explainable; fast. A neural net is a candidate for later |
| Drop whole-body drift and size change from the motion judge | keep them | A moving or zooming camera fakes them; camera-motion compensation is planned first |
| Drop the shopping-street clip from motion training | keep it | Slow motion and long lens: the auto-labeller got 24 of 31 walkers wrong |
| Larger detector only for live CCTV | always use it | It is slower; files with larger people do not need it |
| "Motion decides" (day 1) → equal vote (JAAD) | keep "motion decides" | Human-labelled JAAD validation: 72.1% vs 79.5%; the earlier evidence for "motion decides" was circular |
| JAAD for varied data | PIE, more own recordings | Per-frame standing/walking labels, open licence, 3 GB, hundreds of people |
| Mix of KTH and JAAD as the final training set | KTH only, JAAD only | Fixed before testing to avoid choosing on the test set |
| Balanced accuracy + resampling by person | plain accuracy | JAAD test has 7× more walking images; frames of one person are not independent |
| Skip frames within ±0.5 s of a label change | use all frames | Start/stop moments are ambiguous even for humans |
| Improve on validation, test once | tune until the test reaches a target (85% was suggested) | Tuning on the test makes the number fake |
| Keep own recordings and EarthCam recordings private | publish | Privacy; EarthCam has no reuse licence |
| Big video models (VideoMAE etc.) not in the live system | in the live system | Too costly to run per person, every frame, in real time; they label clips, not people. Not a laptop excuse: they can be tested on Colab as an upper bound or teacher (task T6) |
| Not used: the Blood programming language | — | Pre-alpha, no ML libraries, would not run the models |
| Deferred: 3D pose lifting | — | Most promising long-term fix for front/back views, but larger effort |

## 21. Technical details: models and settings

**Environment:** Python 3.10.11, PyTorch 2.14.1 + CUDA 12.6, Ultralytics 8.4, timm 1.0.32,
OpenCV 5.1, scikit-learn; laptop RTX 3050, 4 GB.

**Person and pose detection:** YOLO26n-pose (default; 640 px for files, 960 px for JAAD) or
YOLO26s-pose at 1280 px with confidence 0.15 for far CCTV. 17 COCO keypoints. Tracking: ByteTrack.
A person is "usable" if fully inside the frame (2 px margin), leg-keypoint confidence ≥ 0.5, and tall
enough. Crops: square, 15% padding, edge pixels repeated at the border.

**Single-frame features (23 numbers):** shoulders, hips, knees, ankles (8 points × x, y), centred on
the mid-hip and divided by torso length; plus horizontal and vertical ankle gap, knee gap, most-bent
knee angle, knee-angle difference, most-flexed hip angle, hip-angle difference.

**Pose MLP:** 23 → 64 (GELU, dropout 0.2) → 2; AdamW, learning rate 3e-3, weight decay 1e-2,
400 full-batch steps; inputs standardised; trained on original + mirrored samples; 3 seeds averaged;
prediction averaged over original and mirrored input.

**DINOv3 probe:** `vit_small_patch16_dinov3.lvd1689m` (timm), frozen, 224 px, features averaged
with a flipped copy and L2-normalised; linear head, learning rate 1e-2, weight decay 1e-2, 300 steps.

**MobileNetV3:** `mobilenetv3_large_100.ra_in1k`, fully fine-tuned, 15 epochs, batch 16,
AdamW learning rate 3e-4, weight decay 0.05, one-cycle schedule, label smoothing 0.1; augmentation:
random resized crop (60–100%), horizontal flip, brightness and contrast jitter 0.4.

**SigLIP 2 zero-shot:** `ViT-B-16-SigLIP2` (OpenCLIP, webli), three prompts per class averaged.

**Motion judge:** window 1 s, at least 6 confident frames covering at least 0.5 s. Features:
ankle-gap change (spread of the left–right ankle offset), knee-angle change (standard deviation),
leg-length difference over time; all in torso lengths. Logistic regression (C = 1), each source and
class given equal total weight. Stored as plain JSON.

**Fusion and smoothing:** current setting from validation: equal vote (mean of log-odds). Smoothing:
exponential moving average with a 0.4 s time constant; label switches above 0.6 / below 0.4;
a track is forgotten after 2 s unseen.

**Evaluation:** person-grouped 5-fold CV (KTH by person, JAAD by video); balanced accuracy;
2,000 bootstrap resamples by person for 95% ranges; JAAD video frames matched to annotation boxes
with overlap ≥ 0.5; videos processed at every 2nd frame (15 FPS).

## 22. Who did what

**The user (project owner):**
- asked for an approach clearly different from the usual one, and asked repeatedly to recheck;
- suggested looking for existing datasets, and suggested live CCTV;
- found the CC BY YouTube videos (with Gemini) and checked licences;
- recorded the own clips from the missing angles;
- asked for visible training with progress bars, a one-click setup, a plain README;
- spotted missed people on the live camera, and spotted standers with legs apart labelled Walking;
- asked to discuss options before doing more work, and asked for outside research before step B;
- renamed the repository; requested the handbook and this book.

**The AI assistant:** proposed the plan and evaluation design, wrote the code, ran and checked the
experiments, inspected images and failure cases, and wrote the documents. It also argued against
tuning on the test set to reach 85%, and corrected its own circular legs-apart claim.

## 23. Open questions and things not yet proven

- The video system does not beat one frame on JAAD yet (79.5% vs 80.7% on validation).
- The JAAD **test** videos have not been used for video scoring; that is one locked run at the end.
- The Commons video numbers in the README were made with older models (KTH + own images, "motion
  decides") and need re-running with the final settings.
- The motion judge is trained mostly on KTH (side views, still camera); not yet on JAAD.
- YOLO leg confidence does not reveal hidden legs (long coats).
- Many JAAD pedestrians are seen side-on, so JAAD under-tests front and back views.
- The Commons test (90 images) is too small to prove differences of under about 15 points.
- Standing in KTH always includes arm movement; JAAD standers do not, which helps.
- Untested ideas: camera-motion compensation (`standwalk/camera.py`, unfinished), a motion judge
  trained on JAAD, learned fusion, 3D pose lifting, skeleton action models.
