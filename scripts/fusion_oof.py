"""T3: learned fusion of the photo judge and the motion judge, trained on out-of-fold predictions.

Why out-of-fold: a fusion model must learn how much to trust each judge on people the judges have
NOT seen. So the 188 JAAD training videos are split into 5 folds by video. For each fold, both judges
are retrained without that fold, then run (replayed on cached detections) on the fold's videos.
The fusion model is fitted on those held-out predictions only.

Leak fix: the earlier "mix" photo judge used JAAD images from the validation videos too (17 images,
11 of them standing). Every photo judge here uses JAAD images from TRAINING videos only, so the
validation comparison below is fair.

Photo judge per fold: pose MLP on 50 + 50 KTH images (2 scenes per person) + up to 50 + 50 JAAD images
from the allowed training videos. Motion judge per fold: 2-second legs + upper-body bob, JAAD windows
from the allowed training videos. Fusion model: logistic regression on standwalk.video.FUSION_FEATURES;
every person gets equal weight, and the two classes get equal total weight.

Then, on the 29 validation videos, with judges trained on all training videos:
one frame only vs equal vote vs learned fusion, all on the same cached detections.

Usage: python scripts/fusion_oof.py
Outputs: models/fusion_stacker.json, models/_oof/*, reports/jaad_video/fusion_val.md / .json
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.features import LOWER_BODY  # noqa: E402
from standwalk.models import train_head  # noqa: E402
from standwalk.motion import MotionModel  # noqa: E402
from standwalk.pose import Person  # noqa: E402
from standwalk.temporal import GROUPS  # noqa: E402
from standwalk.video import FUSION_FEATURES, VideoAnalyzer, fusion_features  # noqa: E402
from scripts.build_jaad import iou  # noqa: E402
from scripts.eval_jaad_video import OUT, load_labels, score, videos_for  # noqa: E402
from scripts.train_eval import pose_matrix  # noqa: E402

SHAPE = (1080, 1920, 3)
N_FOLDS, SEEDS = 5, (0, 1, 2)
MOTION_COLS = GROUPS["legs"] + GROUPS["bob"]
DATA = ROOT / "data" / "processed"
OOF_DIR = ROOT / "models" / "_oof"


def expand(video_cache):
    return [(i, t, [Person(box, 1.0, k, tid, {"kref": kr, "cam_ok": ok}) for tid, box, k, kr, ok in people], SHAPE)
            for i, t, people in video_cache]


def photo_judge(kth: pd.DataFrame, jaad: pd.DataFrame, allowed: set, tag: str, rng) -> str:
    """Train the pose MLP (3 seeds) and save it; returns the glob pattern for ImageModel."""
    parts = []
    for c in ("standing", "walking"):
        k = kth[kth.label == c].groupby("person", group_keys=False).apply(lambda g: g.sample(2, random_state=0))
        j = jaad[(jaad.label == c) & jaad.video.isin(allowed)]
        parts += [k, j.sample(min(50, len(j)), random_state=int(rng.integers(1 << 30)))]
    d = pd.concat(parts, ignore_index=True)
    y = (d.label == "walking").values.astype(int)
    X = np.concatenate([pose_matrix(d, LOWER_BODY), pose_matrix(d, LOWER_BODY, mirror=True)])
    yy = np.concatenate([y, y])
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    for s in SEEDS:
        train_head(X, yy, hidden=64, lr=3e-3, weight_decay=1e-2, dropout=0.2, epochs=400, seed=s).save(
            OOF_DIR / f"pose_{tag}_seed{s}.pt")
    return f"_oof/pose_{tag}_seed*.pt"


def motion_judge(windows: pd.DataFrame, allowed: set, tag: str) -> str:
    w = windows[windows.video.isin(allowed)]
    y = (w.label == "walking").values.astype(int)
    wt = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    MotionModel.fit(w[MOTION_COLS].fillna(0).values, y, MOTION_COLS, sample_weight=wt).save(OOF_DIR / f"motion_{tag}.json")
    return f"_oof/motion_{tag}.json"


def replay(va: VideoAnalyzer, video: str, cached, ann: pd.DataFrame) -> list[dict]:
    by_frame = {f: g for f, g in ann.groupby("frame")}
    va.tracks.clear()
    rows = []
    for i, t, people, shape in expand(cached):
        dets = va.update(people, shape, t)
        for r in by_frame.get(i, pd.DataFrame()).itertuples():
            gt = (r.x1, r.y1, r.x2, r.y2)
            best = max(dets, key=lambda d: iou(d.box, gt), default=None)
            if best is not None and iou(best.box, gt) >= 0.5:
                rows.append({"video": video, "frame": i, "ped": r.ped, "label": r.label, "stable": r.stable,
                             "track_id": best.track_id, "p_image": best.p_image, "p_motion": best.p_motion,
                             "p_fused": best.p_fused, "p_smooth": best.p_smooth, "state": best.state,
                             "age": best.age, "height": float(best.box[3] - best.box[1])})
    return rows


def main() -> None:
    rng = np.random.default_rng(0)
    ann = load_labels()
    kth = pd.read_csv(DATA / "kth" / "metadata.csv")
    jaad = pd.read_csv(DATA / "jaad_train" / "metadata.csv")
    windows = pd.read_csv(DATA / "tracklets" / "train_windows.csv")
    cache_tr = pickle.loads((OUT / "cache_train_cam.pkl").read_bytes())
    cache_va = pickle.loads((OUT / "cache_val_cam.pkl").read_bytes())
    train_v = [v for v in videos_for("train") if v in cache_tr]
    val_v = [v for v in videos_for("val") if v in cache_va]

    # ---- 1. out-of-fold predictions on the training videos --------------------------------------
    order = sorted(train_v)
    rng.shuffle(order)
    fold_of = {v: i % N_FOLDS for i, v in enumerate(order)}
    oof_rows = []
    for k in range(N_FOLDS):
        held = {v for v in train_v if fold_of[v] == k}
        allowed = set(train_v) - held
        va = VideoAnalyzer(fusion="equal", image_model=photo_judge(kth, jaad, allowed, f"f{k}", rng),
                           motion2s=motion_judge(windows, allowed, f"f{k}"))
        for v in tqdm(sorted(held), desc=f"Fold {k + 1}/{N_FOLDS}: judges without these videos", unit="video"):
            oof_rows += replay(va, v, cache_tr[v], ann[ann.video == v])
    oof = pd.DataFrame(oof_rows)
    oof.to_csv(OUT / "fusion_oof.csv", index=False)

    # ---- 2. fit the fusion model on out-of-fold predictions ---------------------------------------
    feats = [fusion_features(None if pd.isna(a) else a, None if pd.isna(b) else b, g, h)
             for a, b, g, h in zip(oof.p_image, oof.p_motion, oof.age, oof.height)]
    keep = [f is not None for f in feats]
    X = np.array([[f[c] for c in FUSION_FEATURES] for f in feats if f is not None])
    d = oof[keep]
    y = (d.label == "walking").values.astype(int)
    w = 1.0 / d.groupby("ped").ped.transform("size").values          # each person counts once
    for c in (0, 1):
        w[y == c] *= 0.5 / w[y == c].sum()                            # each class counts half
    w *= len(w) / w.sum()
    stacker = MotionModel.fit(X, y, FUSION_FEATURES, C=1.0, sample_weight=w)
    stacker.save(ROOT / "models" / "fusion_stacker.json")
    tqdm.write(f"Fusion model fitted on {len(d)} held-out frames from {d.ped.nunique()} people "
               f"({int((y == 0).sum())} standing frames). Weights: {dict(zip(FUSION_FEATURES, stacker.coef.round(2)))}")

    # ---- 3. validation: judges trained on all training videos, same detections for every rule -----
    img = photo_judge(kth, jaad, set(train_v), "all", rng)
    mot = motion_judge(windows, set(train_v), "all")
    results = {}
    for name, fusion in (("equal vote", "equal"), ("learned fusion", "learned")):
        va = VideoAnalyzer(fusion=fusion, image_model=img, motion2s=mot)
        rows = []
        for v in tqdm(val_v, desc=f"Validation videos, {name}", unit="video"):
            rows += replay(va, v, cache_va[v], ann[ann.video == v])
        results[name] = score(pd.DataFrame(rows))
    one = results["equal vote"]["all"]["one_frame"]
    lines = [f"{len(val_v)} JAAD validation videos, {results['equal vote']['people']} people, "
             f"{results['equal vote']['matched_frames']} labelled frames. Judges trained on training videos only "
             "(no validation images). Balanced accuracy, 95% range by person.", "",
             "| Answer | Balanced accuracy | 95% range | Standing | Walking |", "|---|---|---|---|---|",
             f"| One frame only (photo judge) | {100 * one['balanced']:.1f}% | {100 * one['ci95'][0]:.0f}–{100 * one['ci95'][1]:.0f} | | |",
             f"| Motion judge only | {100 * results['equal vote']['all']['motion']['balanced']:.1f}% | "
             f"{100 * results['equal vote']['all']['motion']['ci95'][0]:.0f}–{100 * results['equal vote']['all']['motion']['ci95'][1]:.0f} | | |"]
    for name, r in results.items():
        f = r["all"]["final"]
        lines.append(f"| Final video label, {name} | {100 * f['balanced']:.1f}% | {100 * f['ci95'][0]:.0f}–{100 * f['ci95'][1]:.0f} | "
                     f"{100 * f['standing_acc']:.0f}% | {100 * f['walking_acc']:.0f}% |")
    (OUT / "fusion_val.md").write_text("\n".join(lines) + "\n")
    (OUT / "fusion_val.json").write_text(json.dumps({k: v for k, v in results.items()}, indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
