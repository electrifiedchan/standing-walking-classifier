"""Pre-registered PIE set03 test (docs/PREREGISTRATION_PIE.md), plus a parity run on training sets.

  python scripts/test_pie.py --parity   final models on PIE set01/02/05 (NOT the test): checks the pipeline
  python scripts/test_pie.py            THE one-time set03 test; refuses a second start

Outputs: reports/pie_parity.md / reports/pie_test_result.md (+ .json), reports/jaad_video/pie_*_rows.csv.gz
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import pickle
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from standwalk import ROOT  # noqa: E402
from standwalk.camera import camera_speed  # noqa: E402
from standwalk.models import Head  # noqa: E402
from standwalk.motion import MotionModel  # noqa: E402
from standwalk.video import VideoAnalyzer  # noqa: E402
import scripts.select_oof as S  # noqa: E402
from scripts.eval_jaad_video import OUT  # noqa: E402
import scripts.pie_tracklets as PT  # noqa: E402

PIE = PT.PIE
FINAL = ROOT / "models" / "final"
RESULT, STARTED = ROOT / "reports" / "pie_test_result.md", ROOT / "reports" / "pie_test_started.json"
SMALL_PX, BLOCK_S = 150, 60.0
PRIMARY, SECONDARY, REF = "primary: equal vote photo + bob2s (JAAD)", "secondary: motion first M1", "reference: photo only"
STACKER = "secondary 2: camera-aware stacker"
PAIRS = [(PRIMARY, REF), (STACKER, PRIMARY), (STACKER, REF)]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def git(*a) -> str:
    return subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def hashes_now() -> dict:
    import cv2
    import torch
    import ultralytics
    h = {p.name: sha(p) for p in sorted(FINAL.glob("*")) if not p.name.startswith("manifest")}
    h["motion_body.json"] = sha(ROOT / "models" / "motion_body.json")
    h["yolo26n-pose.pt"] = sha(ROOT / "models" / "yolo26n-pose.pt")
    h["bytetrack.yaml"] = sha(Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml")
    for z in ("annotations.zip", "annotations_vehicle.zip"):
        h[z] = sha(PIE / "repo" / "annotations" / z)
    h["set03_listing.txt"] = sha(PIE / "set03_listing.txt")
    h["versions"] = f"ultralytics {ultralytics.__version__}, torch {torch.__version__}, cv2 {cv2.__version__}"
    return h


def check_clips() -> None:
    """All 19 listed clips present with the exact listed byte sizes, and nothing else."""
    listed = dict(line.split() for line in (PIE / "set03_listing.txt").read_text(encoding="utf-8-sig").split("\n") if line.strip())
    have = {p.name: p.stat().st_size for p in (PIE / "clips" / "set03").glob("*.mp4")}
    bad = {n: (have.get(n), int(s)) for n, s in listed.items() if have.get(n) != int(s)}
    extra = set(have) - set(listed)
    if bad or extra:
        sys.exit(f"set03 clips incomplete or unexpected: {bad} extra {sorted(extra)}")


def preflight() -> dict:
    """First start: everything clean and complete. Resume (pre-registered amendment, 2 Jan 2027): allowed
    only if no result exists and git HEAD and every hash equal those recorded at the first start."""
    if RESULT.exists():
        sys.exit("The PIE test result already exists. Report any new run separately.")
    if git("status", "--porcelain", "-uno"):
        sys.exit("Uncommitted changes to tracked files; commit first.")
    check_clips()
    man = json.loads((FINAL / "manifest_pie.json").read_text())
    now = hashes_now()
    locked = {k: v for k, v in now.items() if k in man["files"]}
    if locked != man["files"] or now["motion_body.json"] != man["motion_body.json"] \
            or now["set03_listing.txt"] != man["set03_listing_sha"]:
        sys.exit("Model or listing hashes do not match models/final/manifest_pie.json.")
    head = git("rev-parse", "--short", "HEAD")
    if STARTED.exists():
        prev = json.loads(STARTED.read_text(encoding="utf-8"))
        if prev["git"] != head or prev["hashes"] != now:
            sys.exit("A previous start exists with different code or files; a resume is not allowed.")
        prev.setdefault("resumes", []).append(time.strftime("%Y-%m-%d %H:%M:%S"))
        STARTED.write_text(json.dumps(prev, indent=1), encoding="utf-8")
        return prev
    for p in (PIE / "ann" / "annotations" / "set03", PIE / "ann" / "annotations_vehicle" / "set03", OUT / "cache_pie_test_cam.pkl"):
        if p.exists():
            sys.exit(f"{p} exists before the first start; set03 must be untouched.")
    info = {"git": head, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "hashes": now}
    STARTED.write_text(json.dumps(info, indent=1), encoding="utf-8")
    subprocess.run(["git", "add", "-f", str(STARTED)], cwd=ROOT)
    subprocess.run(["git", "commit", "-q", "-m", "PIE set03 test started (record written by test_pie.py)"], cwd=ROOT)
    info["git_started_commit"] = git("rev-parse", "--short", "HEAD")
    return info


def extract_set03() -> dict:
    """Only now, inside the test run: pull set03 entries out of the official annotation zips."""
    for z in ("annotations.zip", "annotations_vehicle.zip"):
        with zipfile.ZipFile(PIE / "repo" / "annotations" / z) as f:
            f.extractall(PIE / "ann", members=[m for m in f.namelist() if "set03" in m])
    n_ann = len(list((PIE / "ann" / "annotations" / "set03").glob("video_*_annt.xml")))
    n_obd = len(list((PIE / "ann" / "annotations_vehicle" / "set03").glob("video_*_obd.xml")))
    if n_ann != 19 or n_obd != 19:
        sys.exit(f"Expected 19 annotation and 19 OBD files for set03, got {n_ann} and {n_obd}.")
    return {"set03_annotation_files": n_ann, "set03_obd_files": n_obd}


def ego(video: str) -> dict:
    s, name = video.split("_")[1], "_".join(video.split("_")[2:])
    x = PIE / "ann" / "annotations_vehicle" / s / f"{name}_obd.xml"
    return {int(f.get("id")): float(f.get("OBD_speed")) < 1.0 for f in ET.parse(x).getroot().iter("frame")}


def blocks(lab: pd.DataFrame) -> np.ndarray:
    """Block = run of one ego state within a clip, cut into pieces of at most BLOCK_S seconds."""
    out = np.empty(len(lab), object)
    for v, g in lab.groupby("video"):
        e = ego(v)
        tf = g.groupby("frame").t.first()
        fr = np.sort(g.frame.unique())
        run, prev, start_t, ids = 0, None, None, {}
        for f in fr:
            st = e.get(int(f), False)
            t = float(tf[f])
            if st != prev or t - start_t > BLOCK_S:
                run, prev, start_t = run + 1, st, t
            ids[f] = f"{v}#{run}"
        out[g.index] = [ids[f] for f in g.frame]
    return out


def boot_weights(units, n=2000):
    u, inv = np.unique(units, return_inverse=True)
    W = np.random.default_rng(0).multinomial(len(u), np.ones(len(u)) / len(u), size=n).astype(float)
    return W[:, inv]           # per-row weight in each resample


def ba_w(y, ok, w):
    """Balanced accuracy with row weights; NaN if a resample has no rows of one class (dropped later)."""
    d = [w[y == c].sum() for c in (0, 1)]
    if min(d) <= 0:
        return np.nan
    return np.mean([(ok * w)[y == c].sum() / d[c] for c in (0, 1)])


def pct(a, q):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return float(np.percentile(a, q)) if len(a) else float("nan")


def metrics(lab, pred, units_b, units_p) -> dict:
    y = (lab.label.values == "walking").astype(int)
    hard = np.where(pred < 0, 1 - y, pred)
    ok = (hard == y).astype(float)
    Wb, Wp = boot_weights(units_b), boot_weights(units_p)
    bb = np.array([ba_w(y, ok, w) for w in Wb])
    bp = np.array([ba_w(y, ok, w) for w in Wp])
    g = pd.DataFrame({"p": lab.ped.values, "y": y, "ok": ok}).groupby(["p", "y"]).ok.mean().reset_index().groupby("y").ok.mean()
    return {"ba": float(ba_w(y, ok, np.ones(len(y)))), "ci_blocks": [pct(bb, 2.5), pct(bb, 97.5)], "boot_dropped": int(np.isnan(bb).sum() + np.isnan(bp).sum()),
            "ci_peds": [pct(bp, 2.5), pct(bp, 97.5)],
            "standing": float(ok[y == 0].mean()), "walking": float(ok[y == 1].mean()),
            "person_ba": float(g.mean()) if len(g) == 2 else float("nan"), "accuracy": float(ok.mean()),
            "majority": float(max(y.mean(), 1 - y.mean())), "macro_f1": float(f1_score(y, hard, average="macro")),
            "_ok": ok, "_Wb": Wb, "_Wp": Wp, "_y": y}


def run(sets, cache_file: Path, tag: str, info: dict) -> None:
    t0 = time.time()
    ann = PT.index(sets)
    cache = pickle.loads(cache_file.read_bytes()) if cache_file.exists() else {}
    va = VideoAnalyzer(imgsz=960, camera=True)
    for v in tqdm([v for v in sorted(ann.video.unique()) if v not in cache], desc=f"Finding and tracking people ({tag})", unit="video"):
        s, name = v.split("_")[1], "_".join(v.split("_")[2:])
        cache[v] = PT.detect_segments(va, PIE / "clips" / s / f"{name}.mp4", PT.segments(ann[ann.video == v].frame.values))
        cache_file.write_bytes(pickle.dumps(cache))
    heads = [Head.load(p) for p in sorted(glob.glob(str(FINAL / "photo_*.pt")))]
    m1 = MotionModel.load(ROOT / "models" / "motion_body.json")
    ms = {"bob2s": MotionModel.load(FINAL / "motion_bob2s.json"), "M1": MotionModel.load(FINAL / "motion_M1.json")}
    rows = []
    for v in tqdm(sorted(cache), desc=f"Labelling with the locked judges ({tag})", unit="video"):
        if v.split("_")[1] in sets:
            rows += S.replay(v, cache[v], ann[ann.video == v], [heads], m1, ms)
    df = pd.DataFrame(rows)
    for c in ("img0", "bob2s", "M1", "label", "ped"):
        if c not in df:
            df[c] = np.nan
    img, bob, mm1 = (df[c].values.astype(float) for c in ("img0", "bob2s", "M1"))
    zs = np.stack([S.logit(np.nan_to_num(img, nan=.5)), S.logit(np.nan_to_num(bob, nan=.5))])
    w = np.stack([~np.isnan(img), ~np.isnan(bob)]).astype(float)
    equal = np.where(w.sum(0) > 0, 1 / (1 + np.exp(-(zs * w).sum(0) / np.maximum(w.sum(0), 1))), np.nan)
    fc = json.loads((FINAL / "fusion_camera.json").read_text(encoding="utf-8"))
    stk = MotionModel(fc["features"], fc["mean"], fc["std"], fc["coef"], fc["intercept"])
    cam = {}
    for v in cache:
        for i, s in camera_speed(cache[v], 1920, 1080).items():
            cam[(v, i)] = s
    df["cam"] = [cam.get((v, int(i)), np.nan) for v, i in zip(df.video, df.frame)]
    zi = np.clip(S.logit(np.nan_to_num(img, nan=.5)), -6, 6) * ~np.isnan(img)
    zm = np.clip(S.logit(np.nan_to_num(bob, nan=.5)), -6, 6) * ~np.isnan(bob)
    Xs = np.stack([zi, zm, (~np.isnan(bob)).astype(float), np.where(np.isnan(df.cam.values), fc["cam_fill"], df.cam.values)], 1)
    zs_ = ((Xs - stk.mean) / stk.std) @ stk.coef + stk.intercept
    p_stk = np.where(np.isnan(img) & np.isnan(bob), np.nan, 1 / (1 + np.exp(-zs_)))
    preds = {PRIMARY: S.smooth(df, equal), SECONDARY: S.smooth(df, np.where(np.isnan(mm1), img, mm1)),
             STACKER: S.smooth(df, p_stk), REF: S.smooth(df, img)}
    for k, p in preds.items():
        df[k] = p
    df.to_csv(OUT / f"pie_{tag}_rows.csv.gz", index=False)

    lab = df[df.label.notna()].reset_index(drop=True)
    # coverage checks (amendment): every clip with labels is scored, OBD covers every labelled frame
    missing = sorted(set(ann.video) - set(lab.video))
    no_obd = [v for v in lab.video.unique() if not set(lab[lab.video == v].frame) <= set(ego(v))]
    per_clip = lab.groupby("video").size().to_dict()
    if tag == "test" and (missing or no_obd):
        sys.exit(f"Coverage check failed: clips without scored frames {missing}, clips with OBD gaps {no_obd}")
    e = {v: ego(v) for v in lab.video.unique()}
    lab["stopped"] = [e[v].get(int(f), False) for v, f in zip(lab.video, lab.frame)]
    h = ann.set_index(["ped", "frame"])
    lab["ann_h"] = [float(h.loc[(p, f), "y2"] - h.loc[(p, f), "y1"]) if (p, f) in h.index else np.nan for p, f in zip(lab.ped, lab.frame)]
    lab["block"] = blocks(lab)
    subsets = {"all": np.ones(len(lab), bool), "car stopped": lab.stopped.values, "car moving": ~lab.stopped.values,
               "small (< 150 px)": lab.ann_h.values < SMALL_PX}
    res = {**info, "tag": tag, "sets": sets, "videos": int(lab.video.nunique()), "frames": len(lab), "people": int(lab.ped.nunique()),
           "standing_people": int(lab[lab.label == "standing"].ped.nunique()), "motion_coverage": float(lab.bob2s.notna().mean()),
           "blocks": int(lab.block.nunique()), "frames_per_clip": per_clip, "clips_missing": missing, "runtime_s": round(time.time() - t0), "results": {}}
    for sname, m in subsets.items():
        if not m.any() or lab[m].label.nunique() < 2:
            continue
        L = lab[m]
        r = {n: metrics(L, L[n].values, L.block.values, L.ped.values) for n in preds}
        diffs = {}
        for a_, b_ in PAIRS:
            A_, B_ = r[a_], r[b_]
            db = np.array([ba_w(A_["_y"], A_["_ok"], w) - ba_w(B_["_y"], B_["_ok"], w) for w in A_["_Wb"]])
            dp = np.array([ba_w(A_["_y"], A_["_ok"], w) - ba_w(B_["_y"], B_["_ok"], w) for w in A_["_Wp"]])
            diffs[f"{a_.split(':')[0]} minus {b_.split(':')[0]}"] = {"mean": float(A_["ba"] - B_["ba"]),
                                                                    "ci_blocks": [pct(db, 2.5), pct(db, 97.5)],
                                                                    "ci_peds": [pct(dp, 2.5), pct(dp, 97.5)]}
        res["results"][sname] = {"counts": {"frames": int(m.sum()), "people": int(L.ped.nunique()),
                                            "standing_people": int(L[L.label == "standing"].ped.nunique())},
                                 "differences": diffs,
                                 **{n: {k: v for k, v in x.items() if not k.startswith("_")} for n, x in r.items()}}
    out = ROOT / "reports" / ("pie_test_result" if tag == "test" else "pie_parity")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    P = lambda x: "n/a" if x != x else f"{100 * x:.1f}%"
    lines = [f"# PIE {'set03 TEST (pre-registered, run once)' if tag == 'test' else 'parity run on training sets (not a test)'}", "",
             f"Sets {sets}; {res['videos']} videos, {res['frames']} labelled frames, {res['people']} people ({res['standing_people']} standing); "
             f"motion answer on {100 * res['motion_coverage']:.0f}% of frames; {res['blocks']} bootstrap blocks. Git `{info.get('git', '-')}`.", ""]
    for sname, r in res["results"].items():
        lines += [f"## {sname} ({r['counts']['frames']} frames, {r['counts']['people']} people, {r['counts']['standing_people']} standing)", ""]
        for dn, d in r["differences"].items():
            lines.append(f"- {dn}: **{100 * d['mean']:+.1f}** points (blocks {100 * d['ci_blocks'][0]:+.1f} to {100 * d['ci_blocks'][1]:+.1f}; "
                         f"pedestrians {100 * d['ci_peds'][0]:+.1f} to {100 * d['ci_peds'][1]:+.1f})")
        lines += ["",
                  "| Option | Balanced acc. | 95% blocks | Standing | Walking | Per-person BA | Accuracy | Majority baseline | Macro-F1 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for n in preds:
            x = r[n]
            lines.append(f"| {n} | **{P(x['ba'])}** | {100 * x['ci_blocks'][0]:.0f}–{100 * x['ci_blocks'][1]:.0f} | {P(x['standing'])} | "
                         f"{P(x['walking'])} | {P(x['person_ba'])} | {P(x['accuracy'])} | {P(x['majority'])} | {P(x['macro_f1'])} |")
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parity", action="store_true")
    a = ap.parse_args()
    if a.parity:
        run(["set01", "set02", "set05"], OUT / "cache_pie_cam.pkl", "parity", {"git": "parity"})
        return
    info = preflight()
    info["annotation_zip_hashes"] = extract_set03()
    run(["set03"], OUT / "cache_pie_test_cam.pkl", "test", info)


if __name__ == "__main__":
    main()
