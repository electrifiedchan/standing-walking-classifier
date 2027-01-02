# Standing vs Walking classifier

Labels every person in a video as **Standing** or **Walking**, in real time, on video files, a webcam
or a live street camera. Trained on about 100 images per class, and tested once, under a
pre-registered protocol, on 111 JAAD street videos it never saw.

![Demo: every person tracked and labelled](samples/demo_preview.gif)

**Demo video (32 s, MP4):** [watch / download](https://raw.githubusercontent.com/electrifiedchan/standing-walking-classifier/main/samples/demo.mp4)
(GitHub does not play MP4 on file pages; this link opens the file). The demo was rendered with an
earlier version of the models.

| | |
|---|---|
| Final test (pre-registered, run once) | **77.9% balanced accuracy** (95% range 72–83) on 111 JAAD test videos, 254 people, 13,264 frames |
| Single photo on the same frames | 78.6% (73–84): the video system **ties** the photo judge, it does not beat it |
| Setup (Windows) | double-click `setup.bat`, then `demo.bat` |

---

## Quick start

**Windows:** double-click **`setup.bat`**. It checks Python, creates a virtual environment, installs
PyTorch (with CUDA if you have an NVIDIA GPU), downloads the YOLO26 models and runs a self-test on
`samples/demo_input.mp4`. Then double-click **`demo.bat`**: live street camera, webcam, the demo
videos, or your own file.

**Any OS:**

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # or plain "pip install torch torchvision" for CPU
pip install -r requirements.txt

python scripts/run_video.py --source samples/demo_input.mp4 --show       # a video file
python scripts/run_video.py --source 0 --show                            # webcam
python scripts/run_video.py --source clip.mp4 --save out.mp4             # save the annotated video
python scripts/run_video.py --source "https://www.youtube.com/live/zMCea32gpmg" --show \
       --pose-model yolo26s-pose --imgsz 1280 --conf 0.15 --max-height 1080   # live camera
```

Press `q` to close the video window. Python 3.10 or newer. The live camera is EarthCam's public
stream; it is only analysed live, nothing from it is stored in this repository.

---

## How it works

For each frame:

1. **Find people.** YOLO26-pose gives a box and 17 body points per person.
2. **Track them.** ByteTrack keeps the same ID on the same person.
3. **Photo judge.** A small network on the hip, knee and ankle positions of this frame
   (centred on the hips, scaled by torso length). It never sees arms, clothes or background.
4. **Motion judge.** Over the last 2 seconds of that person: how much the legs change, and the
   **upper-body rhythm**: head, shoulders and hips bob up and down about twice a second when walking,
   measured against the background and visible even from the front or under a long coat.
5. **Equal vote** of the two judges, then smoothing over time, and the label only switches when the
   evidence is clear (above 60% to become Walking, below 40% to become Standing).

Speed on a laptop RTX 3050 (4 GB): about 18 FPS on a 4-second file clip with the locked settings (the background-motion estimate used by the rhythm cue costs time; earlier versions without it ran at 40–50 FPS). The live 1080p stream with the larger detector ran at 13–15 FPS before the estimate was added.

---

## The final test

The settings, models, metrics and subsets were written down and committed **before** the test
videos were scored ([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)); the script refuses to run
twice and checks model hashes ([`scripts/test_once.py`](scripts/test_once.py)). Full results:
[`reports/test_result.md`](reports/test_result.md).

| | Balanced accuracy | 95% range | Standing | Walking |
|---|---|---|---|---|
| **Locked system** (photo + 2-s motion judge, equal vote) | **77.9%** | 72–83 | 71.7% | 84.2% |
| Photo judge only (reference) | 78.6% | 73–84 | 75.8% | 81.4% |
| 1-s leg judge from KTH (pre-registered secondary) | 76.3% | 70–82 | 67.1% | 85.4% |

- **The video system ties a single photo.** Paired over videos, locked minus photo is −0.7 points
  (−3.6 to +1.9), computed after the run. Adding motion raised walking accuracy and lowered standing
  accuracy by about the same amount.
- **Crossing pedestrians (mostly side view):** 82.6%. Toward/away and small people had only 5 and 9
  standing people, so those numbers carry no weight.
- **Plain accuracy is 83.2%, below the 91.8% an "always walking" answer would get.** The judges are
  trained with both classes weighted equally, so they trade some walking accuracy for finding
  standers. Balanced accuracy is the fair headline.
- **Disclosure:** an earlier experiment (`scripts/compare_data.py`) scored single images from 106 of
  the 126 test videos before the protocol existed.

Published JAAD results (Li et al. 2021, 88.7%; Varytimidis et al. 2018, 85%) are plain accuracy
under different protocols, on test sets where "always walking" already scores in the high 80s.
They are context, not a comparison.

---

## What I found on the way

**1. The classic dataset teaches a shortcut.** In KTH, every standing person faces the camera and
every walker is filmed side-on. A one-line rule, "shoulders wide on screen = standing", scores **90%**
on KTH and **43%** on new clips. Six models (fine-tuned CNNs, DINOv3, zero-shot SigLIP 2, pose models)
all scored 87–99% on KTH and 26–58% on new footage. A random validation split never shows this.

**2. More varied people fixes image models, not pose models.** With about 100 images per class from
KTH, JAAD or a mix, tested on 422 JAAD images of 255 people: DINOv3 53% → 74%, MobileNet 54% → 66%,
while the pose model stayed at 78–79% ([`reports/data_comparison.md`](reports/data_comparison.md)).
It only sees body points, so backgrounds and clothes cannot fool it.

**3. A data leak inflated my own validation number.** The photo judge's JAAD images included 17 from
validation videos; removing them dropped one-frame validation accuracy from 80.7% to 67.9% on 12
standing people. Every later judge uses training-split data only, with an automated leakage check.

**4. Upper-body rhythm helps on two-second clips; on full video it does not beat a photo.**
On 1,142 two-second clips (181 people, grouped by video), adding the rhythm cue raised balanced accuracy
from 90.1% to 93.4% and toward/away from 62% to 79% ([`reports/ablation.md`](reports/ablation.md)).
On out-of-fold full video it led the photo judge by about 6 points ([`reports/selection_oof.md`](reports/selection_oof.md)).
On the test it tied. After the run, the reason looks like the standers: on test standing frames the
motion judge was right 63% of the time (87% out-of-fold), the photo judge 84%.

**5. Other things that did not work.** Camera-motion compensation with one image transform fails for
a forward-moving car (parallax) and added nothing. Learned fusion learned "short track = standing", a
shortcut that would not survive a live stream. "Let motion decide" looked better on a live minute, but
those people were picked by the motion judge itself; human labels disagreed.

**Live camera.** On the far-away Abbey Road camera the default detector found 5.4 people per frame,
the larger YOLO26s-pose at 1280 px with a 0.15 cut-off 9.2. `demo.bat` uses these for the live option.

Development numbers (KTH cross-validation, validation videos, two-second clips, out-of-fold) were all
used for choices, so they are optimistic. Only the test above is a clean estimate.

---

## Limitations and next steps

- Walking straight toward or away from the camera, long coats, and very small people remain hard.
- Few standing people: 65 in the test, 79 out-of-fold. Standing numbers move a lot with a few people.
- Next, each as a **new, separately reported** evaluation: a log-odds prior shift for the real
  class balance; more standing people from the PIE dataset; a motion judge that knows when legs are
  hidden; 3D pose lifting for front and back views.

---

## Repository layout

```
setup.bat / demo.bat / train.bat   one-click install, demos, retraining with progress bars
standwalk/         pose, features, models, motion and rhythm features, camera estimate, video pipeline
scripts/           data download and build, training, JAAD tracklets, ablation, selection, test
docs/              PROJECT_BOOK.md (the full story), PREREGISTRATION.md
models/final/      the locked judges and their manifest (hashes, training IDs, leakage check)
data/processed/    KTH, JAAD and test images with metadata; JAAD tracklet features
reports/           every results table, predictions and figures
```

Retraining needs the raw videos (`python scripts/download_data.py`, and the JAAD clips, 3 GB).
The handbook for contributors is [`PROJECT_HANDBOOK.md`](PROJECT_HANDBOOK.md).

## Credits and licences

Code: AGPL-3.0 (see `LICENSE`), matching the Ultralytics dependency.

| Data | Used for | Licence |
|---|---|---|
| [KTH Actions](https://www.csc.kth.se/cvap/actions/), Schuldt, Laptev, Caputo, ICPR 2004 | training | non-commercial use |
| [JAAD](https://data.nvision2.eecs.yorku.ca/JAAD_dataset/), Rasouli, Kotseruba, Tsotsos, ICCVW 2017 | training, selection, test | videos CC BY 4.0, annotations MIT |
| 7 Wikimedia Commons clips, authors in `data/processed/stock_test/metadata.csv` | early outside test, demo | CC BY / CC BY-SA |
| "People Walking Past the Camera", Brollstock.com | early motion training, demo | CC BY |
| "Mangalore Airport Railway Station", Jomy Pullokaran's World | demo | CC BY |
| EarthCam Abbey Road live stream | live demo only, nothing recorded here | no reuse licence |

Models: [YOLO26-pose](https://docs.ultralytics.com/tasks/pose) (Ultralytics),
[DINOv3](https://github.com/facebookresearch/dinov3) (Meta), SigLIP 2 via OpenCLIP, MobileNetV3 via timm.
Related work: Li et al., arXiv 2103.00145; Varytimidis et al., arXiv 1810.09805; Sato et al. 2019
(frontal cadence from 2D pose); Cutler & Davis 2000 (periodic motion).
