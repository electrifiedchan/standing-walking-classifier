"""Camera-motion compensation.

A person walking toward the camera barely swings their legs on screen, but they get bigger and
their feet move down the image. Those whole-body cues are only trustworthy if the camera is still:
in a handheld clip the whole picture moves. So we estimate how the background moves between
frames and express every person's keypoints in background coordinates. Movement measured there
is movement relative to the ground, whether the camera is fixed or not.

Method: track corner points in the background (people masked out) with Lucas-Kanade optical flow,
fit a similarity transform (shift + rotation + zoom) with RANSAC, and chain the transforms.
"""

from __future__ import annotations

import cv2
import numpy as np


def _speed(A_prev: np.ndarray, A: np.ndarray, dt: float, width: int, height: int) -> float:
    R = np.linalg.inv(A_prev) @ A
    c = np.array([width / 2, height / 2, 1.0])
    shift = np.linalg.norm((R @ c)[:2] - c[:2]) / width
    zoom = abs(np.log(np.sqrt(abs(np.linalg.det(R[:2, :2]))) + 1e-9))
    return (shift + zoom) / dt


def camera_speed(frames, width: int, height: int, reset_gap: int = 30, window_s: float = 1.0) -> dict:
    """Camera movement per processed frame, median over the last window_s seconds.

    frames: [(frame index, t, [(track id, box, kpts, kref, cam_ok), ...]), ...] as stored in the caches.
    The camera transform A_t is recovered exactly from any tracked person (kref = A_t applied to kpts).
    A jump of more than reset_gap frames means the estimator was reset (a new segment): history restarts.
    Returns {frame index: speed in frame widths per second, or NaN when unknown}.
    """
    import cv2

    out, prev_A, prev_t, prev_i, hist = {}, None, None, None, []
    for i, t, people in frames:
        if prev_i is not None and i - prev_i > reset_gap:
            prev_A, prev_t, hist = None, None, []
        prev_i = i
        A = None
        for _tid, _box, k, kr, _ok in people:
            M, _ = cv2.estimateAffinePartial2D(k[:, :2].astype(np.float32), kr[:, :2].astype(np.float32))
            if M is not None:
                A = np.vstack([M, [0, 0, 1]])
                break
        if A is not None and prev_A is not None and t > prev_t:
            hist.append((t, _speed(prev_A, A, t - prev_t, width, height)))
        if A is not None:
            prev_A, prev_t = A, t
        hist = [(tt, x) for tt, x in hist if t - tt <= window_s]
        out[i] = float(np.median([x for _, x in hist])) if hist else float("nan")
    return out


class CameraMotion:
    def __init__(self, width: int = 480, max_corners: int = 400, min_inliers: int = 12):
        self.width, self.max_corners, self.min_inliers = width, max_corners, min_inliers
        self.reset()

    def reset(self) -> None:
        self.prev = None
        self.prev_mask = None
        self.T = np.eye(3)        # maps current-frame pixels -> reference (first frame) pixels
        self.ok_frames = 0
        self.frames = 0
        self.last_ok, self.last_inlier_ratio = True, 0.0

    def _mask(self, shape, boxes, s):
        m = np.full(shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            w, h = x2 - x1, y2 - y1
            cv2.rectangle(m, (int((x1 - 0.1 * w) * s), int((y1 - 0.1 * h) * s)),
                          (int((x2 + 0.1 * w) * s), int((y2 + 0.1 * h) * s)), 0, -1)
        return m

    def update(self, frame: np.ndarray, boxes) -> np.ndarray:
        """Feed every frame (with this frame's person boxes). Returns the current -> reference transform."""
        s = self.width / frame.shape[1]
        gray = cv2.cvtColor(cv2.resize(frame, (self.width, int(frame.shape[0] * s))), cv2.COLOR_BGR2GRAY)
        mask = self._mask(gray.shape, boxes, s)
        self.frames += 1
        self.last_ok, self.last_inlier_ratio = self.prev is None, 0.0
        if self.prev is not None:
            A = np.eye(3)
            pts = cv2.goodFeaturesToTrack(self.prev, self.max_corners, 0.01, 8, mask=self.prev_mask)
            if pts is not None and len(pts) >= self.min_inliers:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
                good = st.ravel() == 1
                if good.sum() >= self.min_inliers:
                    M, inl = cv2.estimateAffinePartial2D(nxt[good], pts[good], method=cv2.RANSAC,
                                                         ransacReprojThreshold=2.0)
                    if M is not None and inl is not None and inl.sum() >= self.min_inliers:
                        S = np.diag([s, s, 1.0])
                        A = np.linalg.inv(S) @ np.vstack([M, [0, 0, 1]]) @ S   # back to full resolution
                        self.ok_frames += 1
                        self.last_ok, self.last_inlier_ratio = True, float(inl.sum() / len(pts))
            self.T = self.T @ A
        self.prev, self.prev_mask = gray, mask
        return self.T

    def speed(self, prev_T: np.ndarray, dt: float, width: int, height: int) -> float:
        """Camera movement between two transforms, in frame widths per second (same as camera_speed)."""
        return _speed(prev_T, self.T, dt, width, height)

    def to_reference(self, kpts: np.ndarray) -> np.ndarray:
        """(17, 3) keypoints in current-frame pixels -> background (reference) coordinates."""
        out = kpts.copy()
        xy1 = np.c_[kpts[:, :2], np.ones(len(kpts))]
        out[:, :2] = (xy1 @ self.T.T)[:, :2]
        return out
