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

    def to_reference(self, kpts: np.ndarray) -> np.ndarray:
        """(17, 3) keypoints in current-frame pixels -> background (reference) coordinates."""
        out = kpts.copy()
        xy1 = np.c_[kpts[:, :2], np.ones(len(kpts))]
        out[:, :2] = (xy1 @ self.T.T)[:, :2]
        return out
