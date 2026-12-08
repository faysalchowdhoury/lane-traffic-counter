"""Compensate small camera movement so counting lines stay glued to the road."""

import cv2
import numpy as np


class Stabilizer:
    """Maps points of any frame into the coordinates of a reference frame."""

    def __init__(self, reference):
        self.orb = cv2.ORB_create(3000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_kp, self.ref_des = self._features(reference)
        self.last = np.eye(3)

    def _features(self, frame):
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
        return self.orb.detectAndCompute(gray, None)

    def to_reference(self, frame):
        """3x3 homography from this frame to the reference (full-size pixels)."""
        kp, des = self._features(frame)
        matches = self.matcher.match(des, self.ref_des)
        if len(matches) >= 20:
            src = np.float32([kp[m.queryIdx].pt for m in matches]) * 2
            dst = np.float32([self.ref_kp[m.trainIdx].pt for m in matches]) * 2
            h, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
            if h is not None:
                self.last = h
        return self.last


def warp(points, h):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), h).reshape(-1, 2)
