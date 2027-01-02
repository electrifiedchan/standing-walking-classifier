"""Phase 2b: camera-aware fusion (a logistic stacker), out-of-fold only; PIE set03 is never touched.

Camera movement per frame = standwalk.camera.camera_speed on the stored caches (exact camera transform,
causal, reset at segment boundaries, real frame width). Stacker inputs (4, review round 8):
z_photo, z_motion, has_motion, camera movement. Photo score = mean probability of the 3 photo-judge draws
(closer in scale to the 15-head final photo judge than single draws). Persons count equally; each
(source, class) gets a quarter of the weight.

1. Nested check: leave one of 8 groups out (5 JAAD folds + PIE set01/02/05).
2. Final stacker: fitted once on all labelled out-of-fold rows -> models/final/fusion_camera.json
   (weights, scaling and the missing-camera fill value, all frozen).
3. Parity check on the final models' PIE training-set rows (reports/jaad_video/pie_parity_rows.csv.gz):
   each PIE set scored by a stacker fitted without that set.

Usage: python scripts/camera_fusion.py
Outputs: reports/camera_fusion.md / .json, models/final/fusion_camera.json
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.camera import camera_speed  # noqa: E402
from standwalk.motion import MotionModel  # noqa: E402
import scripts.select_oof as S  # noqa: E402
from scripts.select_oof_pie import DRAWS, score  # noqa: E402
from scripts.eval_jaad_video import OUT  # noqa: E402

SCOLS = ["z_img", "z_mot", "has_mot", "cam"]
JAAD_CLIPS = ROOT / "data" / "raw" / "jaad" / "JAAD_clips"


def frame_size(video: str) -> tuple[int, int]:
    if video.startswith("pie_"):
        return 1920, 1080
    cap = cv2.VideoCapture(str(JAAD_CLIPS / f"{video}.mp4"))
    wh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return wh


def camera_table(cache: dict) -> dict:
    out = {}
    for v, frames in tqdm(cache.items(), desc="Camera movement per frame", unit="video"):
        w, h = frame_size(v)
        for i, s in camera_speed(frames, w, h).items():
            out[(v, i)] = s
    return out


def X_of(img, mot, cam, fill):
    zi = np.clip(S.logit(np.nan_to_num(img, nan=.5)), -6, 6) * ~np.isnan(img)
    zm = np.clip(S.logit(np.nan_to_num(mot, nan=.5)), -6, 6) * ~np.isnan(mot)
    return np.stack([zi, zm, (~np.isnan(mot)).astype(float), np.where(np.isnan(cam), fill, cam)], 1)


def weights(peds, y, src):
    w = 1.0 / pd.Series(peds).map(pd.Series(peds).value_counts()).values
    for s_ in np.unique(src):
        for c in (0, 1):
            m = (src == s_) & (y == c)
            if m.any():
                w[m] *= 0.25 / w[m].sum()
    return w * len(w) / w.sum()


def fit(X, y, peds, src) -> MotionModel:
    return MotionModel.fit(X, y, SCOLS, sample_weight=weights(peds, y, src))


def apply(m: MotionModel, X, img, mot):
    z = ((X - m.mean) / m.std) @ m.coef + m.intercept
    return np.where(np.isnan(img) & np.isnan(mot), np.nan, 1 / (1 + np.exp(-z)))


def equal(img, mot):
    zs = np.stack([S.logit(np.nan_to_num(img, nan=.5)), S.logit(np.nan_to_num(mot, nan=.5))])
    w = np.stack([~np.isnan(img), ~np.isnan(mot)]).astype(float)
    return np.where(w.sum(0) > 0, 1 / (1 + np.exp(-(zs * w).sum(0) / np.maximum(w.sum(0), 1))), np.nan)


def main() -> None:
    rows = pd.read_csv(OUT / "selection_pie_rows.csv.gz")
    assert not rows.video.str.contains("set03").any()
    cam = {}
    for f in ("cache_train_cam.pkl", "cache_pie_cam.pkl"):
        cam.update(camera_table(pickle.loads((OUT / f).read_bytes())))
    rows["cam"] = [cam.get((v, int(i)), np.nan) for v, i in zip(rows.video, rows.frame)]
    rows["group"] = np.where(rows["eval"] == "jaad", "jaad" + rows.fold.astype(str), rows.fold.astype(str))
    lab = rows.label.notna().values
    y = (rows.label == "walking").values.astype(int)
    src = rows["eval"].values
    img_mean = np.nanmean(np.stack([rows[f"img{d}"].values.astype(float) for d in range(DRAWS)]), 0)
    mot = rows["M0"].values.astype(float)

    # 1. nested leave-one-group-out
    p_st = np.full(len(rows), np.nan)
    for g in sorted(rows.group.unique()):
        te, tr = rows.group.values == g, (rows.group.values != g) & lab
        fill = float(np.nanmedian(rows.cam.values[tr]))
        X = X_of(img_mean, mot, rows.cam.values, fill)
        p_st[te] = apply(fit(X[tr], y[tr], rows.ped.values[tr], src[tr]), X[te], img_mean[te], mot[te])
    preds = {"camera-aware stacker": [S.smooth(rows, p_st)]}
    for name, f in (("equal vote: photo + M0", lambda im: equal(im, mot)), ("photo only", lambda im: im)):
        preds[name] = [S.smooth(rows, f(rows[f"img{d}"].values.astype(float))) for d in range(DRAWS)]
    res = {}
    for ev in ("jaad", "pie"):
        m = (rows["eval"] == ev).values
        res[ev] = score(rows[m].reset_index(drop=True), {n: [p[m] for p in ps] for n, ps in preds.items()},
                        "equal vote: photo + M0")

    # 2. final stacker on all labelled out-of-fold rows
    fill = float(np.nanmedian(rows.cam.values[lab]))
    X = X_of(img_mean, mot, rows.cam.values, fill)
    final = fit(X[lab], y[lab], rows.ped.values[lab], src[lab])
    final.save(ROOT / "models" / "final" / "fusion_camera.json")
    d = json.loads((ROOT / "models" / "final" / "fusion_camera.json").read_text())
    d["cam_fill"] = fill
    d["note"] = "camera-aware stacker; inputs z_img (final photo judge), z_mot (motion_bob2s), has_mot, cam (standwalk.camera.camera_speed)"
    (ROOT / "models" / "final" / "fusion_camera.json").write_text(json.dumps(d, indent=1), encoding="utf-8")

    # 3. parity check on final-model rows of PIE training sets, stacker fitted without the scored set
    par = pd.read_csv(OUT / "pie_parity_rows.csv.gz")
    pc = camera_table(pickle.loads((OUT / "cache_pie_cam.pkl").read_bytes()))
    par["cam"] = [pc.get((v, int(i)), np.nan) for v, i in zip(par.video, par.frame)]
    par["set"] = par.video.str.split("_").str[1]
    pimg, pmot = par["img0"].values.astype(float), par["bob2s"].values.astype(float)
    pp = np.full(len(par), np.nan)
    for s_ in sorted(par.set.unique()):
        tr = lab & ~(rows.group.values == s_)
        f_ = float(np.nanmedian(rows.cam.values[tr]))
        m_ = fit(X_of(img_mean, mot, rows.cam.values, f_)[tr], y[tr], rows.ped.values[tr], src[tr])
        te = par.set.values == s_
        pp[te] = apply(m_, X_of(pimg, pmot, par.cam.values, f_)[te], pimg[te], pmot[te])
    par_preds = {"camera-aware stacker": [S.smooth(par, pp)], "equal vote: photo + M0": [S.smooth(par, equal(pimg, pmot))],
                 "photo only": [S.smooth(par, pimg)]}
    res["parity"] = score(par, par_preds, "equal vote: photo + M0")
    zi = np.abs(S.logit(np.clip(pimg[~np.isnan(pimg)], 1e-4, 1 - 1e-4)))
    res["scale_check"] = {"median_abs_z_final_photo": float(np.median(zi)),
                          "median_abs_z_oof_3draw_mean": float(np.median(np.abs(S.logit(np.clip(img_mean[~np.isnan(img_mean)], 1e-4, 1 - 1e-4)))))}
    res["final_weights"] = dict(zip(SCOLS, final.coef.round(3).tolist())) | {"intercept": round(final.intercept, 3), "cam_fill": fill}
    (ROOT / "reports" / "camera_fusion.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    P = lambda x: f"{100 * x:.1f}%"
    D = lambda v: f"{100 * v[0]:+.1f} ({100 * v[1]:+.1f} to {100 * v[2]:+.1f})"
    lines = ["Camera-aware stacker (4 inputs), out-of-fold. Frame balanced accuracy; differences paired over pedestrians.", ""]
    for ev, title in (("jaad", "JAAD, leave one group out"), ("pie", "PIE set01/02/05, leave one group out"),
                      ("parity", "PIE parity rows (final photo and motion judges), stacker fitted without the scored set")):
        lines += [f"## {title}", "", "| Option | Balanced acc. | Standing | Walking | vs equal vote | vs photo only |", "|---|---|---|---|---|---|"]
        for n, r in sorted(((n, r) for n, r in res[ev].items() if not n.startswith("_")), key=lambda kv: -kv[1]["ba"]):
            lines.append(f"| {n} | {P(r['ba'])} | {P(r['standing'])} | {P(r['walking'])} | {D(r['vs_locked'])} | {D(r['vs_photo'])} |")
        lines.append("")
    lines.append(f"Photo-score scale check (median |log-odds|): final photo judge {res['scale_check']['median_abs_z_final_photo']:.2f}, "
                 f"out-of-fold 3-draw mean {res['scale_check']['median_abs_z_oof_3draw_mean']:.2f}. Final weights: {res['final_weights']}")
    (ROOT / "reports" / "camera_fusion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
