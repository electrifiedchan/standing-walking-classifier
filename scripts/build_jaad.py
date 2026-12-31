"""Build JAAD person crops for training (100 per class) and a large held-out test set.

JAAD (York University): 346 street videos filmed from a car, with per-frame "standing" /
"walking" labels for each pedestrian. Videos: CC BY 4.0. Annotations: MIT.
Rasouli, Kotseruba, Tsotsos, "Are They Going to Cross?", ICCVW 2017.

Split: JAAD's own split_ids/all_videos. train + val videos (220) -> training pool;
test videos (126) -> test set. No video, so no person, is in both.

Training set: 100 standing + 100 walking, every image from a DIFFERENT pedestrian, so the
model sees 200 different people from every viewing angle (KTH has 25 people, one angle per class).
Folds for cross-validation are grouped by video.

Test set: every usable pedestrian in the test videos, up to 2 frames each (at least 1 s apart).

Frame rules:
  * the label must be the same for +/- 15 frames (0.5 s), so moments of starting or stopping
    walking are skipped;
  * YOLO26-pose must find the person (box overlap with the annotation >= 0.5), fully inside the
    frame, at least 120 px tall, with confident leg keypoints.

Outputs: data/processed/jaad_train/, data/processed/jaad_test/ (crops/<label>/<id>.jpg, metadata.csv),
reports/figures/dataset_jaad_train.jpg, reports/figures/dataset_jaad_test.jpg
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.pose import is_usable, load_pose_model, result_to_people, square_crop  # noqa: E402
from scripts.build_dataset import contact_sheet, person_row  # noqa: E402

SEED = 42
JAAD = ROOT / "data" / "raw" / "jaad"
OUT = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
STABLE = 15            # frames on each side with the same label
PER_CLASS = 100
TEST_PER_PED = 2
TEST_GAP = 30          # frames between two test samples of one person
CANDIDATES = 6         # frames tried per pedestrian before giving up
N_FOLDS = 5


def split_videos():
    s = JAAD / "annotations_repo" / "split_ids" / "all_videos"
    read = lambda n: set((s / f"{n}.txt").read_text().split())
    return read("train") | read("val"), read("test")


def stable_frames(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows whose label is unchanged STABLE frames before and after (within the same pedestrian)."""
    keep = []
    for _, g in df.groupby("ped"):
        g = g.sort_values("frame")
        lab = dict(zip(g.frame, g.label))
        for r in g.itertuples():
            if all(lab.get(r.frame + d) == r.label for d in (-STABLE, STABLE)):
                keep.append(r.Index)
    return df.loc[keep]


def iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


class FrameReader:
    """Reads frames from JAAD clips, keeping the last opened video."""

    def __init__(self):
        self.name, self.cap = None, None

    def get(self, video: str, frame: int):
        if video != self.name:
            if self.cap:
                self.cap.release()
            self.cap, self.name = cv2.VideoCapture(str(JAAD / "JAAD_clips" / f"{video}.mp4")), video
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, img = self.cap.read()
        return img if ok else None


def match(model, img, box):
    """The detected person that best overlaps the annotated box, if it passes the quality rules."""
    people = result_to_people(model.predict(img, imgsz=960, conf=0.25, verbose=False)[0])
    best = max(people, key=lambda p: iou(p.box, box), default=None)
    if best is None or iou(best.box, box) < 0.5:
        return None
    return best if is_usable(best, img.shape, min_height_frac=0.0, min_height_px=120) else None


def sample_person(model, reader, rows: pd.DataFrame, rng: random.Random, n: int, gap: int):
    """Up to n usable frames of one pedestrian with one label, at least `gap` frames apart."""
    frames = rows.frame.tolist()
    rng.shuffle(frames)
    got, tried = [], 0
    for f in frames:
        if tried >= CANDIDATES * n or len(got) >= n:
            break
        if any(abs(f - g[0]) < gap for g in got):
            continue
        tried += 1
        r = rows[rows.frame == f].iloc[0]
        img = reader.get(r.video, int(f))
        if img is None:
            continue
        p = match(model, img, (r.x1, r.y1, r.x2, r.y2))
        if p is not None:
            got.append((int(f), img, p, r))
    return got


def save(split: str, items, extra) -> list[dict]:
    rows = []
    for f, img, p, r in items:
        crop, window = square_crop(img, p.box)
        sid = f"jaad_{r.video[-4:]}_{r.ped}_f{f:04d}_{r.label}"
        d = OUT / split / "crops" / r.label
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{sid}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"id": sid, "label": r.label, "video": r.video, "ped": r.ped, "person": r.ped,
                     "group": r.video, "frame_idx": f, "source": "jaad", **extra(r), **person_row(p, window)})
    return rows


def main() -> None:
    rng = random.Random(SEED)
    for split in ("jaad_train", "jaad_test"):
        if (OUT / split).exists():
            shutil.rmtree(OUT / split)
        (OUT / split).mkdir(parents=True)
    df = pd.read_csv(JAAD / "index.csv")
    train_v, test_v = split_videos()
    df = stable_frames(df)
    tqdm.write(f"Stable frames: {len(df)} ({df.label.value_counts().to_dict()})")
    model = load_pose_model()
    reader = FrameReader()

    # ---- training: 100 per class, one image per pedestrian ---------------------------------
    pool = df[df.video.isin(train_v)]
    vids = sorted(pool.video.unique())
    rng.shuffle(vids)
    fold_of = {v: i % N_FOLDS for i, v in enumerate(vids)}
    train_rows = []
    for label in ("standing", "walking"):
        peds = sorted(pool[pool.label == label].ped.unique())
        rng.shuffle(peds)
        got = []
        bar = tqdm(total=PER_CLASS, desc=f"Training set: {label}", unit="image")
        # Pass 1: one image per pedestrian. Pass 2 (only if fewer than 100 people qualify, which
        # happens for standing): a second image of the same people, at least TEST_GAP frames apart.
        for second in (False, True):
            for ped in peds:
                if len(got) >= PER_CLASS:
                    break
                rows = pool[(pool.ped == ped) & (pool.label == label)]
                have = [g[0] for g in got if g[3].ped == ped]
                if second != bool(have):
                    continue
                rows = rows[[all(abs(f - h) >= TEST_GAP for h in have) for f in rows.frame]]
                items = sample_person(model, reader, rows, rng, 1, 0) if len(rows) else []
                if items:
                    got += items
                    bar.update()
            if len(got) >= PER_CLASS:
                break
        bar.close()
        train_rows += save("jaad_train", got, lambda r: {"fold": fold_of[r.video]})
    train = pd.DataFrame(train_rows)
    train.to_csv(OUT / "jaad_train" / "metadata.csv", index=False)

    # ---- test: every usable pedestrian in the test videos ----------------------------------
    test_pool = df[df.video.isin(test_v)].sort_values(["video", "frame"])
    test_rows = []
    for (ped, label), g in tqdm(list(test_pool.groupby(["ped", "label"])), desc="Test set", unit="person"):
        items = sample_person(model, reader, g, rng, TEST_PER_PED, TEST_GAP)
        test_rows += save("jaad_test", items, lambda r: {"fold": -2})
    test = pd.DataFrame(test_rows)
    test.to_csv(OUT / "jaad_test" / "metadata.csv", index=False)

    for name, d in (("jaad_train", train), ("jaad_test", test)):
        sheet = d.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 40), random_state=1))
        sheet = sheet.assign(group=sheet.video.str[-4:])
        contact_sheet(sheet, OUT / name, FIG / f"dataset_{name}.jpg")

    summary = {
        "train": {"per_class": train.label.value_counts().to_dict(), "people": int(train.ped.nunique()),
                  "videos": int(train.video.nunique()),
                  "per_fold": train.groupby(["fold", "label"]).size().unstack(fill_value=0).to_dict(orient="index")},
        "test": {"per_class": test.label.value_counts().to_dict(),
                 "people_per_class": test.groupby("label").ped.nunique().to_dict(),
                 "videos": int(test.video.nunique())},
        "videos_in_both": len(set(train.video) & set(test.video)),
    }
    (OUT / "jaad_summary.json").write_text(json.dumps(summary, indent=1, default=int))
    print(json.dumps(summary, indent=1, default=int))


if __name__ == "__main__":
    main()
