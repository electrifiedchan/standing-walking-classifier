"""Features over a short window (about 2 s) of one tracked person, for standing vs walking.

Groups (used in the ablation in scripts/ablate_features.py):

  legs     how much the legs change: ankle-gap spread, knee-angle spread, left/right leg-length spread
           (the original motion judge; the leg-length cue is close to Sato et al. 2019's frontal cue)
  legbeat  whether the leg signals REPEAT at walking rhythm (autocorrelation peak), not just change
  bob      upper-body vertical rhythm (idea 1): mid-shoulder, mid-hip and nose height measured against
           the background (camera-compensated), detrended, autocorrelation at step rhythm (1.3-2.7 Hz)
           and size of the bob, plus how well head, shoulders and hips move together
  roll     shoulder-line tilt rhythm: the trunk rocks once per stride (0.65-1.35 Hz)
  boxbeat  bounding-box height rhythm at step rate
  drift    whole-body movement and size change, measured relative to the background (compensated)
  drift_raw the same, measured on screen (no compensation), for comparison

All lengths are in torso lengths, so person size does not matter. Missing frames inside the window
are filled by straight-line interpolation; windows with too few observations return None.
"""

from __future__ import annotations

import numpy as np

from .pose import L_ANK, L_HIP, L_KNEE, L_SHO, NOSE, R_ANK, R_HIP, R_KNEE, R_SHO

STEP_HZ = (1.3, 2.7)
STRIDE_HZ = (0.65, 1.35)

GROUPS = {
    "legs": ["leg_osc", "knee_osc", "leglen_osc"],
    "legbeat": ["leglen_ac", "ankle_ac", "knee_ac"],
    "bob": ["bob_ac", "bob_amp", "bob_coh"],
    "roll": ["roll_ac", "roll_amp"],
    "boxbeat": ["boxh_ac"],
    "drift": ["drift", "scale_rate"],
    "drift_raw": ["drift_raw", "scale_rate_raw"],
}


def _interp(t: np.ndarray, grid: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.interp(grid, t, v)


def _detrend(v: np.ndarray) -> np.ndarray:
    x = np.arange(len(v))
    return v - np.polyval(np.polyfit(x, v, 1), x)


def autocorr_peak(v: np.ndarray, fs: float, band: tuple[float, float]) -> float:
    """Highest normalised autocorrelation at a lag inside the frequency band (0 = no repetition)."""
    v = _detrend(v)
    if v.std() < 1e-9:
        return 0.0
    v = (v - v.mean()) / v.std()
    n = len(v)
    lo, hi = int(np.floor(fs / band[1])), int(np.ceil(fs / band[0]))
    best = 0.0
    for lag in range(max(1, lo), min(hi, n - 4) + 1):
        best = max(best, float(np.mean(v[:-lag] * v[lag:])))
    return best


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def window_features(t, kpts, kref, boxes, fs: float = 15.0, min_obs: int = 18) -> dict | None:
    """t: (T,) seconds; kpts / kref: (T, 17, 3) on screen / background coordinates; boxes: (T, 4)."""
    t = np.asarray(t, float)
    if len(t) < min_obs or t[-1] - t[0] < 1.2:
        return None
    grid = np.arange(t[0], t[-1] + 1e-9, 1 / fs)
    k, kr, b = (np.asarray(a, float) for a in (kpts, kref, boxes))

    def series(arr, j, axis):
        return _interp(t, grid, arr[:, j, axis])

    def mid(arr, a, c, axis):
        return (series(arr, a, axis) + series(arr, c, axis)) / 2

    # torso length on screen and in background coordinates
    torso = np.hypot(mid(k, L_SHO, R_SHO, 0) - mid(k, L_HIP, R_HIP, 0), mid(k, L_SHO, R_SHO, 1) - mid(k, L_HIP, R_HIP, 1)) + 1e-6
    torso_r = np.hypot(mid(kr, L_SHO, R_SHO, 0) - mid(kr, L_HIP, R_HIP, 0), mid(kr, L_SHO, R_SHO, 1) - mid(kr, L_HIP, R_HIP, 1)) + 1e-6
    T = np.median(torso)
    span = grid[-1] - grid[0]

    # ---- legs (spread) ----------------------------------------------------------------------
    ank_dx = (series(k, L_ANK, 0) - series(k, R_ANK, 0)) / torso
    ank_dy = (series(k, L_ANK, 1) - series(k, R_ANK, 1)) / torso
    xy = np.stack([np.stack([series(k, j, 0), series(k, j, 1)], 1) for j in range(17)], 1)
    knee_l = _angle(xy[:, L_HIP], xy[:, L_KNEE], xy[:, L_ANK])
    knee_r = _angle(xy[:, R_HIP], xy[:, R_KNEE], xy[:, R_ANK])
    len_l = np.linalg.norm(xy[:, L_HIP] - xy[:, L_ANK], axis=1)
    len_r = np.linalg.norm(xy[:, R_HIP] - xy[:, R_ANK], axis=1)
    leglen = (len_l - len_r) / torso
    f = {
        "leg_osc": float(np.sqrt(ank_dx.var() + ank_dy.var())),
        "knee_osc": float((knee_l.std() + knee_r.std()) / 2 / 180),
        "leglen_osc": float(leglen.std()),
        # ---- legbeat (repetition) -------------------------------------------------------------
        "leglen_ac": autocorr_peak(leglen, fs, STRIDE_HZ),
        "ankle_ac": autocorr_peak(np.hypot(ank_dx, ank_dy), fs, STEP_HZ),
        "knee_ac": autocorr_peak(knee_l - knee_r, fs, STRIDE_HZ),
    }

    # ---- bob: upper-body height against the background, in torso lengths -----------------------
    Tr = np.median(torso_r)
    sh_y = mid(kr, L_SHO, R_SHO, 1) / Tr
    hip_y = mid(kr, L_HIP, R_HIP, 1) / Tr
    nose_y = series(kr, NOSE, 1) / Tr
    sigs = [_detrend(s) for s in (sh_y, hip_y, nose_y)]
    acs = [autocorr_peak(s, fs, STEP_HZ) for s in sigs]
    coh = np.corrcoef(np.stack(sigs))[np.triu_indices(3, 1)]
    f.update({"bob_ac": float(np.mean(acs)), "bob_amp": float(np.median([s.std() for s in sigs])),
              "bob_coh": float(np.nanmean(coh)) if np.isfinite(coh).any() else 0.0})

    # ---- roll: shoulder-line tilt (camera roll cancels only partly; background coords used) -----
    roll = np.degrees(np.arctan2(series(kr, L_SHO, 1) - series(kr, R_SHO, 1), series(kr, L_SHO, 0) - series(kr, R_SHO, 0)))
    roll = np.unwrap(np.radians(roll))
    f.update({"roll_ac": autocorr_peak(roll, fs, STRIDE_HZ), "roll_amp": float(_detrend(roll).std())})

    # ---- boxbeat --------------------------------------------------------------------------------
    bh = np.log(_interp(t, grid, b[:, 3] - b[:, 1]) + 1e-6)
    f["boxh_ac"] = autocorr_peak(bh, fs, STEP_HZ)

    # ---- drift: whole-body motion, compensated and raw --------------------------------------------
    def drift_scale(arr, tor):
        mh = np.stack([mid(arr, L_HIP, R_HIP, 0), mid(arr, L_HIP, R_HIP, 1)], 1)
        d = float(np.linalg.norm(mh[-1] - mh[0]) / np.median(tor) / span)
        s = float(abs(np.polyfit(grid - grid[0], np.log(tor), 1)[0]))
        return d, s

    f["drift"], f["scale_rate"] = drift_scale(kr, torso_r)
    f["drift_raw"], f["scale_rate_raw"] = drift_scale(k, torso)
    f["height_px"] = float(np.median(b[:, 3] - b[:, 1]))
    f["torso_px"] = float(T)
    return f
