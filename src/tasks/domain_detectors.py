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


def find_enemy_hp_center_x_norm(frame_bgr: np.ndarray) -> int | None:
    """Return 0..1000 normalized X center of the largest red enemy HP bar, or None."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    y1, y2 = int(round(h * 0.08)), int(round(h * 0.78))
    x1, x2 = int(round(w * 0.14)), int(round(w * 0.86))
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Real Genshin enemy HP bars are saturated crimson-red (not orange-red maple leaves)
    mask1 = cv2.inRange(hsv, (0, 180, 175), (4, 255, 255))
    mask2 = cv2.inRange(hsv, (175, 180, 175), (180, 255, 255))
    red_mask = cv2.bitwise_or(mask1, mask2)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_area = 0.0
    best_cx: float | None = None
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 70.0:
            continue
        bx, _, bw, bh = cv2.boundingRect(cnt)
        if bw < 28 or bh < 3 or bh > 14:
            continue
        if (bw / float(bh)) < 4.5:
            continue
        fill_ratio = area / float(bw * bh)
        if fill_ratio >= 0.72 and area > best_area:
            best_area = area
            best_cx = x1 + bx + bw / 2.0
    if best_cx is None:
        return None
    return max(0, min(1000, int(round((best_cx / w) * 1000.0))))


def has_enemy_hp_hint(frame_bgr: np.ndarray) -> bool:
    """Heuristic HSV + contour check for horizontal red enemy HP bars in the central viewport."""
    return find_enemy_hp_center_x_norm(frame_bgr) is not None
