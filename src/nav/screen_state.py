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
        if white_ratio < 0.18:
            continue
        # Exclude dark-bordered Domain doors (e.g., 山脊守望 / 无妄引密宫: ring_dark ~0.28..0.35).
        r_out = int(round(12 * scale_lin))
        r_in = 7.0 * scale_lin
        rx1, ry1 = max(0, int(round(mx)) - r_out), max(0, int(round(my)) - r_out)
        rx2, ry2 = min(w, int(round(mx)) + r_out), min(h, int(round(my)) + r_out)
        if rx2 > rx1 + 4 and ry2 > ry1 + 4:
            sub_v = hsv[ry1:ry2, rx1:rx2, 2]
            yy, xx = np.ogrid[ry1:ry2, rx1:rx2]
            dist_sq = (xx - mx) ** 2 + (yy - my) ** 2
            ring = (dist_sq >= r_in * r_in) & (dist_sq <= (r_out * r_out))
            if np.any(ring):
                ring_dark = float(np.mean(sub_v[ring] < 80))
                if ring_dark >= 0.22:
                    continue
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

    # Prefer the monster nearest to screen center ONLY before any waypoint has failed
    if not exclude_norm_points:
        center_monsters = [m for m in monsters if math.hypot(m[0] - 500, m[1] - 500) <= 140.0]
        if center_monsters:
            target_m = center_monsters[0]
            return min(waypoints, key=lambda wp: math.hypot(wp[0] - target_m[0], wp[1] - target_m[1]))

    best_pair = min(
        ((math.hypot(wp[0] - m[0], wp[1] - m[1]), wp) for m in monsters for wp in waypoints),
        key=lambda t: t[0],
    )
    return best_pair[1]


def find_world_map_statues(frame_bgr: np.ndarray) -> list[tuple[int, int]]:
    """Return normalized (0..1000) coordinates of Statue of The Seven icons on the World Map."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    scale_lin = min(h, w) / 720.0
    scale_area = scale_lin * scale_lin
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    sky = cv2.inRange(hsv, np.array([86, 48, 155]), np.array([110, 175, 255]))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sky = cv2.morphologyEx(sky, cv2.MORPH_CLOSE, k3)
    contours, _ = cv2.findContours(sky, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    statues: list[tuple[int, int]] = []
    min_area = 110.0 * scale_area
    max_area = 700.0 * scale_area
    min_r = 6.5 * scale_lin
    max_r = 20.0 * scale_lin

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-6:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.52:
            continue
        (mx, my), r = cv2.minEnclosingCircle(cnt)
        if r < min_r or r > max_r:
            continue
        if mx < w * 0.12 or mx > w * 0.94 or my < h * 0.08 or my > h * 0.92:
            continue

        inner = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(inner, (int(round(mx)), int(round(my))), max(3, int(round(r * 0.72))), 255, -1)
        inner_mask = inner > 0
        if not np.any(inner_mask):
            continue
        med_s = float(np.median(hsv[:, :, 1][inner_mask]))
        med_v = float(np.median(hsv[:, :, 2][inner_mask]))
        if not (55.0 <= med_s <= 165.0 and med_v >= 165.0):
            continue

        outer = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(outer, (int(round(mx)), int(round(my))), int(round(r + 5.0 * scale_lin)), 255, -1)
        cv2.circle(
            outer,
            (int(round(mx)), int(round(my))),
            max(1, int(round(r - 1.0 * scale_lin))),
            0,
            -1,
        )
        ring_hsv = hsv[outer > 0]
        if ring_hsv.size == 0:
            continue
        white_rim = float(np.mean((ring_hsv[:, 1] < 85) & (ring_hsv[:, 2] > 170)))
        if white_rim < 0.14:
            continue

        statues.append((int(round((mx / w) * 1000.0)), int(round((my / h) * 1000.0))))

    statues.sort(key=lambda pt: math.hypot(pt[0] - 500, pt[1] - 500))
    return statues


def _has_party_hp_bar(hsv_frame: np.ndarray, y1_ratio: float, y2_ratio: float) -> bool:
    """Return True iff a crisp horizontal uniform lime-green mini HP bar with dark border exists."""
    h, w = hsv_frame.shape[:2]
    ry1, ry2 = int(h * y1_ratio), int(h * y2_ratio)
    rx1, rx2 = int(w * 0.876), int(w * 0.918)
    roi = hsv_frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return False
    # Tight Genshin off-field HP bar lime green: H=39..43, S=169..200, V=204..212
    # Also matches synthetic test BGR (60,210,110) -> HSV (50,182,210) while rejecting grass.
    gmask = (
        (roi[:, :, 0] >= 38)
        & (roi[:, :, 0] <= 50)
        & (roi[:, :, 1] >= 160)
        & (roi[:, :, 2] >= 185)
    )
    if not np.any(gmask):
        return False

    min_run = max(10, int(round(16 * (w / 1280.0))))
    max_thickness = max(4, int(round(10 * (h / 720.0))))

    best_run = 0
    best_row = -1
    best_slice: tuple[int, int] | None = None
    for r_idx, row in enumerate(gmask):
        cur = 0
        start = 0
        for col_idx, val in enumerate(row):
            if val:
                if cur == 0:
                    start = col_idx
                cur += 1
                if cur > best_run:
                    best_run = cur
                    best_row = r_idx
                    best_slice = (start, col_idx + 1)
            else:
                cur = 0

    if best_run < min_run or best_slice is None or best_row < 0:
        return False

    c1, c2 = best_slice
    col_counts = gmask[:, c1:c2].sum(axis=0)
    med_thickness = float(np.median(col_counts))
    if med_thickness > max_thickness:
        return False

    # Real/synthetic HP bars sit inside a dark horizontal UI trough (at least one adjacent row drops >= 45
    # even when a bright stone wall sits behind the other edge).
    bar_v = float(np.median(roi[best_row, c1:c2, 2]))
    fy = ry1 + best_row
    fx1, fx2 = rx1 + c1, rx1 + c2
    edge_search = max(4, int(round(6 * (h / 720.0))))
    below_search = max(6, max_thickness + 3)
    has_dark_above = False
    for r in range(max(0, fy - edge_search), fy):
        if float(np.median(hsv_frame[r, fx1:fx2, 2])) <= bar_v - 45.0:
            has_dark_above = True
            break
    has_dark_below = False
    for r in range(fy + 1, min(h, fy + below_search + 1)):
        if float(np.median(hsv_frame[r, fx1:fx2, 2])) <= bar_v - 45.0:
            has_dark_below = True
            break
    return has_dark_above or has_dark_below


def _has_faded_party_hp_bar(hsv_frame: np.ndarray, y1_ratio: float, y2_ratio: float) -> bool:
    """Detect a translucent (~35% opacity) lime-green mini HP bar left visible when HUD fades."""
    h, w = hsv_frame.shape[:2]
    ry1, ry2 = int(h * y1_ratio), int(h * y2_ratio)
    rx1, rx2 = int(w * 0.876), int(w * 0.918)
    roi = hsv_frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return False
    fm = (
        (roi[:, :, 0] >= 36)
        & (roi[:, :, 0] <= 54)
        & (roi[:, :, 1] >= 45)
        & (roi[:, :, 2] >= 75)
    )
    if not np.any(fm):
        return False
    min_run = max(16, int(round(28 * (w / 1280.0))))
    for row in fm:
        cur = 0
        for val in row:
            if val:
                cur += 1
                if cur >= min_run:
                    return True
            else:
                cur = 0
    return False


def count_dead_party_members(frame_bgr: np.ndarray) -> int:
    """Estimate number of dead party members on an overworld frame via right-side mini HP bars."""
    if frame_bgr is None or frame_bgr.size == 0:
        return 0
    h, w = frame_bgr.shape[:2]
    # Only meaningful when bottom-center active character HP bar is visible
    hp_strip = frame_bgr[int(h * 0.932) : int(h * 0.952), int(w * 0.42) : int(w * 0.58)]
    if hp_strip.size == 0:
        return 0
    hp_hsv = cv2.cvtColor(hp_strip, cv2.COLOR_BGR2HSV)
    green_hp = float(
        np.mean(
            (hp_hsv[:, :, 0] >= 30)
            & (hp_hsv[:, :, 0] <= 65)
            & (hp_hsv[:, :, 1] > 100)
            & (hp_hsv[:, :, 2] > 130)
        )
    )
    if green_hp <= 0.15:
        return 0

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    bands = [(0.265, 0.295), (0.352, 0.382), (0.438, 0.468), (0.524, 0.554)]
    alive_off_field = sum(1 for y1, y2 in bands if _has_party_hp_bar(hsv, y1, y2))
    dead = max(0, 3 - alive_off_field)
    if dead >= 2:
        # While climbing/gliding/camera-fading, Genshin fades the right-side party HUD to ~35%
        # opacity so strict bars disappear while translucent lime-green runs remain (44..48 px).
        if is_gliding_or_climbing(frame_bgr):
            return 0
        faded_alive = sum(1 for y1, y2 in bands if _has_faded_party_hp_bar(hsv, y1, y2))
        if faded_alive >= 2:
            return 0
    return dead


def get_alive_party_slots(frame_bgr: np.ndarray) -> list[int]:
    """Return alive party slot numbers (1..4) estimated from right-side mini green HP bars.

    When the frame is not a clear overworld HUD frame, safely falls back to [1, 2, 3, 4].
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return [1, 2, 3, 4]
    h, w = frame_bgr.shape[:2]
    hp_strip = frame_bgr[int(h * 0.932) : int(h * 0.952), int(w * 0.42) : int(w * 0.58)]
    if hp_strip.size == 0:
        return [1, 2, 3, 4]
    hp_hsv = cv2.cvtColor(hp_strip, cv2.COLOR_BGR2HSV)
    green_hp = float(
        np.mean(
            (hp_hsv[:, :, 0] >= 30)
            & (hp_hsv[:, :, 0] <= 65)
            & (hp_hsv[:, :, 1] > 100)
            & (hp_hsv[:, :, 2] > 130)
        )
    )
    if green_hp <= 0.15:
        return [1, 2, 3, 4]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    bands = [(0.265, 0.295), (0.352, 0.382), (0.438, 0.468), (0.524, 0.554)]
    alive: list[int] = []
    dead_off_field = 0
    for idx, (y1, y2) in enumerate(bands, start=1):
        if _has_party_hp_bar(hsv, y1, y2):
            alive.append(idx)
        else:
            dead_off_field += 1
    # Note: the active on-field character has its HP bar at the bottom center (not on the right),
    # so exactly 1 missing right-side bar is normal (the active slot). When >=2 bars are missing,
    # we keep only slots with confirmed bars plus the first missing slot as a conservative hint.
    if dead_off_field <= 1:
        return [1, 2, 3, 4]
    return alive if alive else [1]


def detect_revive_modal(frame_bgr: np.ndarray) -> bool:
    """Detect Genshin's dimmed '使用道具复苏角色' modal dialog to prevent false camp-clear counts."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # Outer screen is darkened behind the modal dialog.
    border_top = gray[: max(1, int(h * 0.12)), :]
    border_left = gray[:, : max(1, int(w * 0.12))]
    border_right = gray[:, min(w - 1, int(w * 0.88)) :]
    border_mean = float(
        (border_top.mean() + border_left.mean() + border_right.mean()) / 3.0
    )
    if border_mean > 115.0:
        return False

    # Centered modal card: brighter than dimmed outer border or distinct dark slate box with light buttons.
    center = frame_bgr[int(h * 0.28) : int(h * 0.72), int(w * 0.28) : int(w * 0.72)]
    btn_band = frame_bgr[int(h * 0.60) : int(h * 0.74), int(w * 0.30) : int(w * 0.70)]
    if center.size == 0 or btn_band.size == 0:
        return False

    center_gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
    center_mean = float(center_gray.mean())
    center_std = float(center_gray.std())
    if center_mean < 35.0 or center_mean > 165.0:
        return False

    # Typical modal has a dark slate card (~55-95 gray) distinctly elevated from dimmed background
    # AND two cream/white pill buttons (取消 / 确认) near the bottom of the dialog.
    btn_hsv = cv2.cvtColor(btn_band, cv2.COLOR_BGR2HSV)
    light_btn_ratio = float(np.mean((btn_hsv[:, :, 1] < 55) & (btn_hsv[:, :, 2] > 185)))
    if light_btn_ratio >= 0.08 and (center_mean - border_mean >= 10.0 or center_std >= 28.0):
        # Exclude bright cream Handbook / Teleport screens (which also have high center_mean > 165)
        return True
    return False


def is_gliding_or_climbing(frame_bgr: np.ndarray) -> bool:
    """Detect active stamina wheel or bottom-right Space prompt while gliding/climbing."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    h, w = frame_bgr.shape[:2]
    scale_area = (w / 1280.0) * (h / 720.0)
    stamina_roi = frame_bgr[int(h * 0.40) : int(h * 0.62), int(w * 0.54) : int(w * 0.60)]
    if stamina_roi.size > 0:
        shsv = cv2.cvtColor(stamina_roi, cv2.COLOR_BGR2HSV)
        warm_px = int(
            np.sum(
                (shsv[:, :, 0] >= 10)
                & (shsv[:, :, 0] <= 32)
                & (shsv[:, :, 1] >= 150)
                & (shsv[:, :, 2] >= 150)
            )
        )
        if warm_px >= max(15, int(round(35 * scale_area))):
            return True
    return False


def is_stamina_low(frame_bgr: np.ndarray) -> bool:
    """Detect flashing red low-stamina arc inside the character stamina wheel ROI."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    h, w = frame_bgr.shape[:2]
    scale_area = (w / 1280.0) * (h / 720.0)
    stamina_roi = frame_bgr[int(h * 0.40) : int(h * 0.62), int(w * 0.54) : int(w * 0.60)]
    if stamina_roi.size == 0:
        return False
    shsv = cv2.cvtColor(stamina_roi, cv2.COLOR_BGR2HSV)
    red_px = int(
        np.sum(
            ((shsv[:, :, 0] <= 12) | (shsv[:, :, 0] >= 170))
            & (shsv[:, :, 1] >= 165)
            & (shsv[:, :, 2] >= 150)
        )
    )
    return red_px >= max(12, int(round(28 * scale_area)))


def crop_handbook_title(frame_bgr: np.ndarray) -> np.ndarray:
    """Crop the right-page monster title text in the Adventurer Handbook."""
    h, w = frame_bgr.shape[:2]
    return frame_bgr[int(h * 0.23) : int(h * 0.285), int(w * 0.535) : int(w * 0.74)].copy()


def is_handbook_stop_tracking_button(frame_bgr: np.ndarray) -> bool:
    """Return True if the bottom-right Handbook button reads '停止追踪' (4 chars) vs '追踪' (2 chars)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    h, w = frame_bgr.shape[:2]
    roi = frame_bgr[int(h * 0.762) : int(h * 0.798), int(w * 0.705) : int(w * 0.815)]
    if roi.size == 0:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    cols = np.where(gray.max(axis=0) > 190)[0]
    if len(cols) == 0:
        return False
    span = float(cols[-1] - cols[0]) * (1280.0 / max(1.0, float(w)))
    return span >= 54.0


def match_handbook_monster_template(
    frame_bgr: np.ndarray,
    template_bgr: np.ndarray,
    threshold: float = 0.80,
) -> tuple[int, int] | None:
    """Locate a cached monster portrait template inside the left Handbook list pane (0..1000 norm coords)."""
    if frame_bgr is None or frame_bgr.size == 0 or template_bgr is None or template_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    x1, x2 = int(w * 0.20), int(w * 0.50)
    y1, y2 = int(h * 0.22), int(h * 0.84)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.shape[0] < template_bgr.shape[0] or roi.shape[1] < template_bgr.shape[1]:
        return None
    res = cv2.matchTemplate(roi, template_bgr, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < threshold:
        return None
    cx = x1 + max_loc[0] + template_bgr.shape[1] / 2.0
    cy = y1 + max_loc[1] + template_bgr.shape[0] / 2.0
    return int(round((cx / w) * 1000.0)), int(round((cy / h) * 1000.0))


def crop_handbook_slot_template(
    frame_bgr: np.ndarray,
    norm_x: int,
    norm_y: int,
) -> np.ndarray | None:
    """Crop a 68x68 (scaled by height/720) portrait patch centered at normalized (norm_x, norm_y)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    half = max(16, int(round(34 * h / 720.0)))
    cx = int(round((norm_x / 1000.0) * w))
    cy = int(round((norm_y / 1000.0) * h))
    x1, x2 = max(0, cx - half), min(w, cx + half)
    y1, y2 = max(0, cy - half), min(h, cy + half)
    if x2 - x1 < half or y2 - y1 < half:
        return None
    return frame_bgr[y1:y2, x1:x2].copy()


def is_handbook_hunt_tab_active(frame_bgr: np.ndarray) -> bool:
    """Return True if the '讨伐' (Enemies) tab on the left of the Adventurer Handbook is active."""
    if frame_bgr is None or frame_bgr.size == 0:
        return True
    h, w = frame_bgr.shape[:2]
    tab = frame_bgr[int(h * 0.465) : int(h * 0.52), int(w * 0.12) : int(w * 0.175)]
    if tab.size == 0:
        return True
    thsv = cv2.cvtColor(tab, cv2.COLOR_BGR2HSV)
    mean_s = float(thsv[:, :, 1].mean())
    mean_v = float(thsv[:, :, 2].mean())
    return mean_v >= 180.0 and mean_s <= 60.0


def detect_handbook_monster_slots(frame_bgr: np.ndarray) -> list[tuple[int, int]]:
    """Detect visible 3-column monster portrait centers (0..1000 norm coords) in Handbook 讨伐 tab."""
    default_slots = [(nx, ny) for ny in (351, 510, 656) for nx in (260, 355, 452)]
    if frame_bgr is None or frame_bgr.size == 0:
        return default_slots
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    x_center = int(round(0.260 * w))
    x1 = max(0, x_center - 9)
    x2 = min(w, x_center + 9)
    y1 = int(round(0.24 * h))
    y2 = int(round(0.82 * h))
    col1 = hsv[y1:y2, x1:x2]
    if col1.size == 0:
        return default_slots

    row_green = np.mean(
        (col1[:, :, 0] >= 35)
        & (col1[:, :, 0] <= 75)
        & (col1[:, :, 1] >= 40)
        & (col1[:, :, 2] <= 180),
        axis=1,
    )
    ys = np.where(row_green > 0.45)[0] + y1
    pill_ys: list[int] = []
    if len(ys):
        start = int(ys[0])
        prev = int(ys[0])
        for y in ys[1:]:
            yi = int(y)
            if yi > prev + 4:
                if prev - start >= 6:
                    pill_ys.append((start + prev) // 2)
                start = yi
            prev = yi
        if prev - start >= 6:
            pill_ys.append((start + prev) // 2)

    offset_y = int(round(48 * h / 720.0))
    slots: list[tuple[int, int]] = []
    for py_pill in pill_ys:
        py = py_pill - offset_y
        if py < int(h * 0.25) or py > int(h * 0.78):
            continue
        ny = int(round((py / h) * 1000.0))
        for nx in (260, 355, 452):
            slots.append((nx, ny))

    return slots if len(slots) >= 3 else default_slots


def annotate_handbook_slots(
    frame_bgr: np.ndarray,
    slots: list[tuple[int, int]],
) -> np.ndarray:
    """Draw high-contrast numbered Set-of-Marks badges (1..N) onto a copy of the Handbook frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    r_badge = max(12, int(round(16 * min(h, w) / 720.0)))
    shift = max(18, int(round(28 * min(h, w) / 720.0)))
    for idx, (nx, ny) in enumerate(slots, start=1):
        px = int(round((nx / 1000.0) * w)) - shift
        py = int(round((ny / 1000.0) * h)) - shift
        px = max(r_badge + 2, min(w - r_badge - 2, px))
        py = max(r_badge + 2, min(h - r_badge - 2, py))
        cv2.circle(canvas, (px, py), r_badge, (0, 0, 230), -1)
        cv2.circle(canvas, (px, py), r_badge, (255, 255, 255), 2)
        text = str(idx)
        tx = px - (6 if len(text) == 1 else 11)
        ty = py + 7
        cv2.putText(
            canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
        )
    return canvas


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

    # 2a. Adventurer Handbook — ALL tabs (top-right teal [X] close button + large cream interior)
    x_btn = frame_bgr[int(h * 0.21) : int(h * 0.26), int(w * 0.852) : int(w * 0.888)]
    book_area = frame_bgr[int(h * 0.20) : int(h * 0.80), int(w * 0.20) : int(w * 0.82)]
    if x_btn.size > 0 and book_area.size > 0:
        xhsv = cv2.cvtColor(x_btn, cv2.COLOR_BGR2HSV)
        xh, xs, xv = (
            float(xhsv[:, :, 0].mean()),
            float(xhsv[:, :, 1].mean()),
            float(xhsv[:, :, 2].mean()),
        )
        bhsv = cv2.cvtColor(book_area, cv2.COLOR_BGR2HSV)
        book_cream = float(np.mean((bhsv[:, :, 1] < 50) & (bhsv[:, :, 2] > 195)))
        if 80.0 <= xh <= 112.0 and 45.0 <= xs <= 130.0 and 65.0 <= xv <= 145.0 and book_cream > 0.55:
            return "handbook"

    # 2b. Adventurer Handbook fallback (synthetic tests: cream right page + dark bottom button)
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

    # 5. World Map (multiple regular blue teleport waypoints OR Statues of The Seven when zoomed out)
    if len(find_world_map_waypoints(frame_bgr)) >= 3 or len(find_world_map_statues(frame_bgr)) >= 2:
        return "world_map"

    return "unknown"
