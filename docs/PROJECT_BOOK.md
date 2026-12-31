# The project book: Standing vs Walking

The full story of this project, from the first day, in plain English: what we did, why, what
worked, what failed, and what we learned. Read it to understand the project without running anything.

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
