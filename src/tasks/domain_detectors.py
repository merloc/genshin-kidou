"""Lightweight OpenCV visual detectors for domain farming (zero VLM tokens)."""

from __future__ import annotations

import cv2
import numpy as np


def is_loading_screen(frame_bgr: np.ndarray) -> bool:
    """Detect solid white (Genshin loading) or solid black (transition) screens."""
    if frame_bgr is None or frame_bgr.size == 0:
        return True
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_val = float(gray.mean())
    std_val = float(gray.std())
    # White loading screen or black fade transition
    if mean_val >= 242.0 and std_val <= 18.0:
        return True
    if mean_val <= 14.0 and std_val <= 16.0:
        return True
    return False


def frames_are_similar(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    mae_threshold: float = 2.0,
) -> bool:
    """Return True if two BGR frames are visually nearly identical."""
    if frame_a is None or frame_b is None:
        return False
    small_a = cv2.cvtColor(
        cv2.resize(frame_a, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    small_b = cv2.cvtColor(
        cv2.resize(frame_b, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    diff = cv2.absdiff(small_a, small_b)
    return float(diff.mean()) <= mae_threshold


def has_enemy_hp_hint(frame_bgr: np.ndarray) -> bool:
    """Heuristic HSV check for enemy red HP bars in the central viewport region."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    h, w = frame_bgr.shape[:2]
    y1, y2 = int(round(h * 0.10)), int(round(h * 0.75))
    x1, x2 = int(round(w * 0.18)), int(round(w * 0.82))
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Red wraps around H=0 and H=180 in OpenCV HSV
    mask1 = cv2.inRange(hsv, (0, 150, 140), (8, 255, 255))
    mask2 = cv2.inRange(hsv, (170, 150, 140), (180, 255, 255))
    red_ratio = float(cv2.countNonZero(cv2.bitwise_or(mask1, mask2))) / float(roi.shape[0] * roi.shape[1])
    return red_ratio >= 0.0012
