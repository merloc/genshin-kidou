"""Deterministic OpenCV screen-state classifier and World Map teleport finder for Genshin Impact."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.tasks.domain_detectors import is_loading_screen


def find_world_map_waypoints(frame_bgr: np.ndarray) -> list[tuple[int, int]]:
    """Return normalized (0..1000) coordinates of blue teleport waypoints visible on the World Map."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    scale_lin = min(h, w) / 720.0
    scale_area = scale_lin * scale_lin
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    cyan = cv2.inRange(hsv, np.array([88, 120, 160]), np.array([112, 255, 255]))
    contours, _ = cv2.findContours(cyan, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    waypoints: list[tuple[int, int]] = []

    min_area = 15.0 * scale_area
    max_area = 250.0 * scale_area
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        mx = x + bw / 2.0
        my = y + bh / 2.0
        if mx < w * 0.20 or my < h * 0.12 or my > h * 0.88 or mx > w * 0.92:
            continue
        pad_x = max(4, int(round(10 * scale_lin)))
        pad_top = max(4, int(round(10 * scale_lin)))
        pad_bot = max(6, int(round(14 * scale_lin)))
        px1, py1 = max(0, int(mx - pad_x)), max(0, int(my - pad_top))
        px2, py2 = min(w, int(mx + pad_x)), min(h, int(my + pad_bot))
        patch_hsv = hsv[py1:py2, px1:px2]
        if patch_hsv.size == 0:
            continue
        white_ratio = float(np.mean((patch_hsv[:, :, 1] < 55) & (patch_hsv[:, :, 2] > 200)))
        if white_ratio >= 0.18:
            waypoints.append((int(round((mx / w) * 1000.0)), int(round((my / h) * 1000.0))))

    return waypoints


def find_world_map_monsters(frame_bgr: np.ndarray) -> list[tuple[int, int]]:
    """Return normalized (0..1000) coordinates of circular monster badges on the World Map."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    scale_lin = min(h, w) / 720.0
    scale_area = scale_lin * scale_lin
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    white = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 70, 255]))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    white_bridged = cv2.dilate(white, k3, iterations=1)
    contours, _ = cv2.findContours(white_bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    monsters: list[tuple[int, int]] = []
    min_area = 350.0 * scale_area
    max_area = 2200.0 * scale_area
    min_r = 11.0 * scale_lin
    max_r = 26.0 * scale_lin

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-6:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.72:
            continue
        (mx, my), r = cv2.minEnclosingCircle(cnt)
        if r < min_r or r > max_r:
            continue
        if mx < w * 0.22 or my < h * 0.14 or my > h * 0.88 or mx > w * 0.92:
            continue
        inner = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(inner, (int(round(mx)), int(round(my))), max(3, int(round(r * 0.65))), 255, -1)
        v_vals = hsv[:, :, 2][inner > 0]
        if v_vals.size == 0:
            continue
        dark_ratio = float(np.mean(v_vals < 105))
        if dark_ratio >= 0.40:
            monsters.append((int(round((mx / w) * 1000.0)), int(round((my / h) * 1000.0))))

    monsters.sort(key=lambda pt: math.hypot(pt[0] - 500, pt[1] - 500))
    return monsters


def find_nearest_teleport_to_monster(
    frame_bgr: np.ndarray,
    exclude_norm_points: list[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Pick the closest visible teleport waypoint to a tracked monster badge on the World Map."""
    monsters = find_world_map_monsters(frame_bgr)
    waypoints = find_world_map_waypoints(frame_bgr)
    if exclude_norm_points:
        waypoints = [
            wp
            for wp in waypoints
            if all(math.hypot(wp[0] - ex[0], wp[1] - ex[1]) > 40.0 for ex in exclude_norm_points)
        ]
    if not monsters or not waypoints:
        return None

    # Prefer the monster nearest to screen center if one is reasonably centered (<= 140 norm units)
    center_monsters = [m for m in monsters if math.hypot(m[0] - 500, m[1] - 500) <= 140.0]
    if center_monsters:
        target_m = center_monsters[0]
        return min(waypoints, key=lambda wp: math.hypot(wp[0] - target_m[0], wp[1] - target_m[1]))

    best_pair = min(
        ((math.hypot(wp[0] - m[0], wp[1] - m[1]), wp) for m in monsters for wp in waypoints),
        key=lambda t: t[0],
    )
    return best_pair[1]


def classify_hunt_screen(frame_bgr: np.ndarray) -> str:
    """Classify current Genshin screen for zero-token world-hunt fast-path routing."""
    if is_loading_screen(frame_bgr):
        return "loading"

    h, w = frame_bgr.shape[:2]

    # 1. Map right-side teleport confirmation popup
    panel = frame_bgr[int(h * 0.35) : int(h * 0.85), int(w * 0.76) : int(w * 0.97)]
    btn = frame_bgr[int(h * 0.905) : int(h * 0.955), int(w * 0.78) : int(w * 0.96)]
    if panel.size > 0 and btn.size > 0:
        p_hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
        b_hsv = cv2.cvtColor(btn, cv2.COLOR_BGR2HSV)
        cream_ratio = float(np.mean((p_hsv[:, :, 1] < 55) & (p_hsv[:, :, 2] > 185)))
        btn_ratio = float(
            np.mean((b_hsv[:, :, 1] < 90) & (b_hsv[:, :, 2] >= 50) & (b_hsv[:, :, 2] <= 135))
        )
        if cream_ratio > 0.45 and btn_ratio > 0.55:
            return "map_teleport_popup"

    # 2. Adventurer Handbook screen
    hb_page = frame_bgr[int(h * 0.22) : int(h * 0.72), int(w * 0.54) : int(w * 0.82)]
    hb_btn = frame_bgr[int(h * 0.755) : int(h * 0.805), int(w * 0.70) : int(w * 0.81)]
    if hb_page.size > 0 and hb_btn.size > 0:
        hb_hsv = cv2.cvtColor(hb_page, cv2.COLOR_BGR2HSV)
        hbb_hsv = cv2.cvtColor(hb_btn, cv2.COLOR_BGR2HSV)
        hb_cream = float(np.mean((hb_hsv[:, :, 1] < 50) & (hb_hsv[:, :, 2] > 200)))
        hb_btn_dark = float(
            np.mean((hbb_hsv[:, :, 1] < 90) & (hbb_hsv[:, :, 2] >= 45) & (hbb_hsv[:, :, 2] <= 140))
        )
        if hb_cream > 0.55 and hb_btn_dark > 0.50:
            return "handbook"

    # 3. Overworld HUD (bottom-center green HP bar)
    hp_strip = frame_bgr[int(h * 0.932) : int(h * 0.952), int(w * 0.42) : int(w * 0.58)]
    if hp_strip.size > 0:
        hp_hsv = cv2.cvtColor(hp_strip, cv2.COLOR_BGR2HSV)
        green_hp = float(
            np.mean(
                (hp_hsv[:, :, 0] >= 30)
                & (hp_hsv[:, :, 0] <= 65)
                & (hp_hsv[:, :, 1] > 100)
                & (hp_hsv[:, :, 2] > 130)
            )
        )
        if green_hp > 0.15:
            return "overworld"

    # 4. Paimon main menu (left warm profile banner)
    pm = frame_bgr[int(h * 0.02) : int(h * 0.26), int(w * 0.06) : int(w * 0.38)]
    if pm.size > 0:
        pm_hsv = cv2.cvtColor(pm, cv2.COLOR_BGR2HSV)
        warm_ratio = float(
            np.mean(
                ((pm_hsv[:, :, 0] <= 25) | (pm_hsv[:, :, 0] >= 165))
                & (pm_hsv[:, :, 1] > 100)
                & (pm_hsv[:, :, 2] > 130)
            )
        )
        if warm_ratio > 0.25:
            return "paimon_menu"

    # 5. World Map (multiple blue teleport waypoints visible)
    if len(find_world_map_waypoints(frame_bgr)) >= 3:
        return "world_map"

    return "unknown"
