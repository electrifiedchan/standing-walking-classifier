"""Loop 2: choose the video settings fairly, on out-of-fold predictions over the JAAD TRAINING videos.

Why: the 29 validation videos hold only 12 standing people (3 of them are 72% of the standing frames),
and earlier choices were made with a leaky photo judge. Here every option is compared on the SAME
labelled frames of 188 training videos (about 290 people), using judges that never saw those videos.

Per fold (5 folds by video), trained only on the other folds' videos:
  photo judge   pose MLP on KTH (2 scenes per person) + up to 50 + 50 JAAD images; D = 5 random
                draws of the JAAD images, 3 seeds each, so training luck shows up as a spread
  motion judges 1-s leg judge trained on KTH (fixed, no JAAD), 2-s legs, 2-s legs + upper-body bob
Then the cached detections of the held-out videos are replayed once; every judge's probability is
stored for every tracked person in every frame. Fusion, smoothing (EMA 0.4 s) and hysteresis (0.6/0.4)
are then applied offline, identically for every option, so all options are scored on the same frames.

Options: photo only; each motion judge alone (photo fills in until motion exists); equal vote of photo
and each motion judge; "motion decides" for each; learned fusion (photo + 2-s bob) WITHOUT track age,
fitted with nested cross-validation (for each fold, fitted on the other folds' rows only).

Scores: balanced accuracy over frames and per person (each person counts once), mean and range over
the 5 draws, and a paired bootstrap over VIDEOS for the difference against two references.

Usage: python scripts/select_oof.py
Outputs: reports/selection_oof.md, reports/selection_oof.json, reports/jaad_video/selection_oof_rows.csv.gz
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.features import LOWER_BODY, pose_vector  # noqa: E402
from standwalk.models import train_head  # noqa: E402
from standwalk.motion import MotionModel, window_features as feats_1s  # noqa: E402
from standwalk.pose import LEG_KPTS, Person, is_usable  # noqa: E402
from standwalk.temporal import GROUPS, window_features as feats_2s  # noqa: E402
from scripts.build_jaad import iou  # noqa: E402
from scripts.eval_jaad_video import OUT, load_labels, videos_for  # noqa: E402
from scripts.train_eval import pose_matrix  # noqa: E402

SHAPE = (1080, 1920, 3)
N_FOLDS, DRAWS, SEEDS = 5, 5, (0, 1, 2)
TAU, UP, DOWN = 0.4, 0.6, 0.4
DATA = ROOT / "data" / "processed"
M2 = {"legs2s": GROUPS["legs"], "bob2s": GROUPS["legs"] + GROUPS["bob"]}
MOTIONS = ["kth1s", "legs2s", "bob2s"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# ---------------------------------------------------------------- judges
def photo_heads(kth, jaad, allowed, draw):
    rng = np.random.default_rng(1000 + draw)
    parts = []
    for c in ("standing", "walking"):
        parts.append(kth[kth.label == c].groupby("person", group_keys=False).apply(lambda g: g.sample(2, random_state=0)))
        j = jaad[(jaad.label == c) & jaad.video.isin(allowed)]
        parts.append(j.sample(min(50, len(j)), random_state=int(rng.integers(1 << 30))))
    d = pd.concat(parts, ignore_index=True)
    y = (d.label == "walking").values.astype(int)
    X = np.concatenate([pose_matrix(d, LOWER_BODY), pose_matrix(d, LOWER_BODY, mirror=True)])
    return [train_head(X, np.concatenate([y, y]), hidden=64, lr=3e-3, weight_decay=1e-2, dropout=0.2, epochs=400, seed=s)
            for s in SEEDS]


def motion2(windows, allowed, cols):
    w = windows[windows.video.isin(allowed)]
    y = (w.label == "walking").values.astype(int)
    wt = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    return MotionModel.fit(w[cols].fillna(0).values, y, cols, sample_weight=wt)


# ---------------------------------------------------------------- replay (mirrors VideoAnalyzer.update)
def replay(video, cached, ann_v, photos, m1, m2s):
    by_frame = {f: g for f, g in ann_v.groupby("frame")}
    hist1, hist2, rows = {}, {}, []
    for i, t, people in cached:
        gts = by_frame.get(i)
        for tid, box, k, kr, ok in people:
            if tid is None:
                continue
            p = Person(box, 1.0, k, tid, {})
            h1, h2 = hist1.setdefault(tid, deque()), hist2.setdefault(tid, deque())
            conf = p.leg_conf >= 0.5 and is_usable(p, SHAPE, min_height_frac=0.0, min_height_px=40, edge_margin=0)
            if conf:
                h1.append((t, k))
            while h1 and t - h1[0][0] > 1.0:
                h1.popleft()
            if p.leg_conf >= 0.5:
                h2.append((t, k, kr, box))
            while h2 and t - h2[0][0] > 2.0:
                h2.popleft()
            r = {"video": video, "track": tid, "frame": i, "t": t, "height": float(box[3] - box[1])}
            if conf:
                x = np.stack([pose_vector(k, LOWER_BODY), pose_vector(k, LOWER_BODY, mirror=True)])
                for d, heads in enumerate(photos):
                    r[f"img{d}"] = float(np.mean([h.predict_proba(x).mean() for h in heads]))
            if len(h1) >= 2:
                f1 = feats_1s([a[0] for a in h1], [a[1] for a in h1])
                if f1:
                    r["kth1s"] = m1.proba(f1)
            if len(h2) >= 2:
                hh = list(h2)
                f2 = feats_2s([a[0] for a in hh], [a[1] for a in hh], [a[2] for a in hh], [a[3] for a in hh])
                if f2:
                    for name, m in m2s.items():
                        r[name] = m.proba(f2)
            if gts is not None:
                best = max(gts.itertuples(), key=lambda g: iou(box, (g.x1, g.y1, g.x2, g.y2)))
                if iou(box, (best.x1, best.y1, best.x2, best.y2)) >= 0.5:
                    r.update(label=best.label, ped=best.ped)
            rows.append(r)
    return rows


# ---------------------------------------------------------------- offline fusion + smoothing
def smooth(df: pd.DataFrame, p: np.ndarray) -> np.ndarray:
    """EMA on log-odds + hysteresis per track, exactly as in standwalk/video.py. Returns 1 = walking."""
    out = np.full(len(df), -1, np.int8)   # -1 = no answer yet; scored as wrong, the same for every option
    order = np.lexsort((df.t.values, df.track.values, df.video.values))
    key = (df.video.values[order], df.track.values[order])
    t_all = df.t.values[order]
    z = state = last_t = None
    prev = None
    for n, idx in enumerate(order):
        k = (key[0][n], key[1][n])
        if k != prev:
            z, state, last_t, prev = None, -1, None, k
        t, pv = t_all[n], p[idx]
        if not np.isnan(pv):
            zz = float(logit(pv))
            if z is None:
                z = zz
            else:
                a = 1 - math.exp(-max(t - last_t, 1e-3) / TAU)
                z += a * (zz - z)
        last_t = t
        if z is not None:
            ps = 1 / (1 + math.exp(-z))
            if state != 1 and ps > UP:
                state = 1
            elif state != 0 and ps < DOWN:
                state = 0
            elif state == -1:
                state = int(ps >= 0.5)
        out[idx] = state
    return out


def stack_X(img, mot, h):
    has = ~np.isnan(mot)
    zi = np.where(np.isnan(img), 0, np.clip(logit(np.nan_to_num(img, nan=.5)), -6, 6))
    zm = np.where(has, np.clip(logit(np.nan_to_num(mot, nan=.5)), -6, 6), 0)
    lh = np.log(np.maximum(h, 20) / 200)
    return np.stack([zi, zm, has.astype(float), (~np.isnan(img)).astype(float), lh, zi * lh, zm * lh], 1)


STACK_COLS = ["z_img", "z_mot", "has_mot", "has_img", "log_h", "z_img_x_logh", "z_mot_x_logh"]


def options(df: pd.DataFrame, d: int) -> dict:
    img = df[f"img{d}"].values.astype(float)
    o = {"photo only": img}
    for m in MOTIONS:
        mot = df[m].values.astype(float)
        o[f"motion only: {m}"] = np.where(np.isnan(mot), img, mot)
        zs = np.stack([logit(np.nan_to_num(img, nan=.5)), logit(np.nan_to_num(mot, nan=.5))])
        w = np.stack([~np.isnan(img), ~np.isnan(mot)]).astype(float)
        zz = (zs * w).sum(0) / np.maximum(w.sum(0), 1)
        o[f"equal vote: photo + {m}"] = np.where(w.sum(0) > 0, 1 / (1 + np.exp(-zz)), np.nan)
        o[f"motion decides: {m}"] = np.where(np.isnan(mot), img, mot)  # same input as "motion only"; kept for naming
    # learned fusion without age, nested by fold
    mot = df["bob2s"].values.astype(float)
    X = stack_X(img, mot, df.height.values)
    lab = df.label.notna().values
    y = (df.label == "walking").values.astype(int)
    pl = np.full(len(df), np.nan)
    for k in range(N_FOLDS):
        tr, te = (df.fold.values != k) & lab, df.fold.values == k
        peds = df.ped.values[tr]
        w = 1.0 / pd.Series(peds).map(pd.Series(peds).value_counts()).values
        for c in (0, 1):
            w[y[tr] == c] *= 0.5 / w[y[tr] == c].sum()
        m = MotionModel.fit(X[tr], y[tr], STACK_COLS, sample_weight=w * len(w) / w.sum())
        pl[te] = 1 / (1 + np.exp(-np.array([m.logit(dict(zip(STACK_COLS, x))) for x in X[te]])))
    keep = ~(np.isnan(img) & np.isnan(mot))
    o["learned (no age): photo + bob2s"] = np.where(keep, pl, np.nan)
    del o["motion decides: kth1s"], o["motion decides: legs2s"], o["motion decides: bob2s"]  # identical to "motion only"
    return o


# ---------------------------------------------------------------- scoring
def counts_by_video(df, pred):
    m = df.label.notna().values
    y = (df.label.values[m] == "walking").astype(int)
    ok = (pred[m] == y)
    g = pd.DataFrame({"v": df.video.values[m], "y": y, "ok": ok})
    c = g.groupby(["v", "y"]).ok.agg(["sum", "count"]).unstack(fill_value=0)
    return c["sum"].reindex(columns=[0, 1], fill_value=0).values, c["count"].reindex(columns=[0, 1], fill_value=0).values


def ba_from(s, n, wts=None):
    wts = np.ones(len(s)) if wts is None else wts
    S, N = (s * wts[:, None]).sum(0), (n * wts[:, None]).sum(0)
    return float(np.mean(S / np.maximum(N, 1)))


def person_ba(df, pred):
    m = df.label.notna().values
    g = pd.DataFrame({"ped": df.ped.values[m], "y": (df.label.values[m] == "walking").astype(int),
                      "ok": pred[m] == (df.label.values[m] == "walking")})
    acc = g.groupby(["ped", "y"]).ok.mean().reset_index()
    return float(acc.groupby("y").ok.mean().mean())


def main() -> None:
    ann = load_labels()
    kth = pd.read_csv(DATA / "kth" / "metadata.csv")
    jaad = pd.read_csv(DATA / "jaad_train" / "metadata.csv")
    windows = pd.read_csv(DATA / "tracklets" / "train_windows.csv")
    cache = pickle.loads((OUT / "cache_train_cam.pkl").read_bytes())
    vids = sorted(v for v in videos_for("train") if v in cache)
    order = vids[:]
    np.random.default_rng(0).shuffle(order)
    fold_of = {v: i % N_FOLDS for i, v in enumerate(order)}
    m1 = MotionModel.load(ROOT / "models" / "motion_body.json")

    rows_file = OUT / "selection_oof_rows.csv.gz"
    if rows_file.exists():
        df = pd.read_csv(rows_file)
    else:
        rows = []
        for k in range(N_FOLDS):
            allowed = {v for v in vids if fold_of[v] != k}
            photos = [photo_heads(kth, jaad, allowed, d) for d in tqdm(range(DRAWS), desc=f"Fold {k + 1}/{N_FOLDS}: photo judges", unit="draw")]
            m2s = {n: motion2(windows, allowed, c) for n, c in M2.items()}
            for v in tqdm([v for v in vids if fold_of[v] == k], desc=f"Fold {k + 1}/{N_FOLDS}: replaying held-out videos", unit="video"):
                for r in replay(v, cache[v], ann[ann.video == v], photos, m1, m2s):
                    r["fold"] = k
                    rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(rows_file, index=False)
    for c in [f"img{d}" for d in range(DRAWS)] + MOTIONS + ["label", "ped"]:
        if c not in df:
            df[c] = np.nan
    lab = df[df.label.notna()]
    print(f"Replayed {len(df)} person-frames; {len(lab)} labelled, {lab.ped.nunique()} people "
          f"({lab[lab.label == 'standing'].ped.nunique()} standing), {df.video.nunique()} videos")

    # predictions for every option and draw
    preds = {}
    for d in tqdm(range(DRAWS), desc="Fusion + smoothing for every option", unit="draw"):
        for name, p in options(df, d).items():
            preds.setdefault(name, []).append(smooth(df, p))

    vids_l = sorted(lab.video.unique())
    rng = np.random.default_rng(0)
    B = 2000
    boots = rng.multinomial(len(vids_l), np.ones(len(vids_l)) / len(vids_l), size=B).astype(float)
    cnt = {n: [counts_by_video(df, p) for p in ps] for n, ps in preds.items()}

    def boot_ba(name):
        return np.mean([[ba_from(s, n, w) for w in boots] for s, n in cnt[name]], axis=0)

    refs = {"photo only": boot_ba("photo only"), "equal vote: photo + legs2s": boot_ba("equal vote: photo + legs2s")}
    res = {}
    for name in preds:
        frame = [ba_from(s, n) for s, n in cnt[name]]
        per = [person_ba(df, p) for p in preds[name]]
        bb = boot_ba(name)
        r = {"frame_ba_mean": float(np.mean(frame)), "frame_ba_draws": [float(x) for x in frame],
             "person_ba_mean": float(np.mean(per)), "ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]}
        for rn, rb in refs.items():
            dlt = bb - rb
            r[f"vs {rn}"] = {"mean": float(dlt.mean()), "ci95": [float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))],
                             "p_better": float((dlt > 0).mean())}
        res[name] = r
    (ROOT / "reports" / "selection_oof.json").write_text(json.dumps(res, indent=1))

    P = lambda x: f"{100 * x:.1f}%"
    D = lambda d: f"{100 * d['mean']:+.1f} ({100 * d['ci95'][0]:+.1f} to {100 * d['ci95'][1]:+.1f})"
    lines = [f"Out-of-fold selection on {df.video.nunique()} JAAD training videos, {lab.ped.nunique()} people "
             f"({lab[lab.label == 'standing'].ped.nunique()} standing), {len(lab)} labelled frames. Every option is "
             f"scored on the same frames, with smoothing and hysteresis. Judges never saw the scored videos. "
             f"Photo judge: {DRAWS} random draws x {len(SEEDS)} seeds.", "",
             "| Option | Frame balanced acc. (mean of draws) | Draw range | 95% range (videos) | Per-person balanced acc. | vs photo only | vs equal vote photo + legs2s |",
             "|---|---|---|---|---|---|---|"]
    for name, r in sorted(res.items(), key=lambda kv: -kv[1]["frame_ba_mean"]):
        lines.append(f"| {name} | {P(r['frame_ba_mean'])} | {P(min(r['frame_ba_draws']))}–{P(max(r['frame_ba_draws']))} | "
                     f"{100 * r['ci95'][0]:.0f}–{100 * r['ci95'][1]:.0f} | {P(r['person_ba_mean'])} | "
                     f"{D(r['vs photo only'])} | {D(r['vs equal vote: photo + legs2s'])} |")
    lines.append("\nDifferences are in points, paired bootstrap over videos (2,000 resamples).")
    (ROOT / "reports" / "selection_oof.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
