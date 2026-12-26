"""OpenCV minimap perception: player heading, yellow tracking marker, oculus star, displacement."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MarkerDetection:
    angle_deg: float
    norm_dist: float
    pixel_x: float
    pixel_y: float
    area: float
    elevation: str = "unknown"


def vector_to_bearing_deg(dx: float, dy: float) -> float:
    """Convert screen-space delta (dx right, dy down) to bearing [0, 360) where 0=North(Up), 90=East(Right)."""
    return (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0


def shortest_angle_diff(current_deg: float, target_deg: float) -> float:
    """Signed shortest turn angle from current_deg to target_deg in (-180, 180]. Positive = turn right."""
    diff = ((target_deg - current_deg + 180.0) % 360.0) - 180.0
    if diff == -180.0:
        return 180.0
    return diff


def _radial_mask(h: int, w: int, inner_ratio: float, outer_ratio: float) -> np.ndarray:
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    r_half = 0.5 * min(h, w)
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = (dist >= inner_ratio * r_half) & (dist <= outer_ratio * r_half)
    return mask.astype(np.uint8) * 255


def detect_camera_cone_heading(
    minimap_bgr: np.ndarray,
    min_peak: float = 100.0,
    min_snr: float = 3.5,
) -> float | None:
    """Detect Genshin's 90-degree white minimap camera FOV cone bearing [0, 360) from a single frame.

    Matches the sharp rising (+v, -s) edge at (theta - 45 deg) and falling edge at (theta + 45 deg)
    across radial rings r=18..0.72*r_half. Immune to 120-degree equilateral chevron flips.
    """
    if minimap_bgr is None or minimap_bgr.size == 0:
        return None
    h, w = minimap_bgr.shape[:2]
    r_half = 0.5 * min(h, w)
    r_max = int(r_half * 0.72)
    if r_max <= 20:
        return None
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    rs = np.arange(18, r_max, 2, dtype=np.float32)
    rads = np.radians(np.arange(360, dtype=np.float32))
    px = np.clip(np.round(cx + rs[:, None] * np.sin(rads)[None, :]).astype(np.int32), 0, w - 1)
    py = np.clip(np.round(cy + rs[:, None] * (-np.cos(rads))[None, :]).astype(np.int32), 0, h - 1)
    vp = v[py, px]
    sp = s[py, px]
    r_scores = np.zeros(360, dtype=np.float32)
    for ri in range(vp.shape[0]):
        row = vp[ri] - 0.30 * sp[ri]
        in_mean = (np.roll(row, -2) + np.roll(row, -4) + np.roll(row, -6)) / 3.0
        out_mean = (np.roll(row, 2) + np.roll(row, 4) + np.roll(row, 6)) / 3.0
        el = np.roll(in_mean - out_mean, 45)
        er = np.roll(out_mean - in_mean, -45)
        r_scores += np.clip(np.minimum(el, er), 0.0, 45.0)
    ext = np.concatenate([r_scores, r_scores, r_scores])
    sm = np.convolve(ext, np.ones(7, dtype=np.float32) / 7.0, mode="same")[360:720]
    best = int(np.argmax(sm))
    peak = float(sm[best])
    med = float(np.median(sm))
    snr = peak / max(1.0, med)
    if peak < min_peak or snr < min_snr:
        return None
    return float(best)


def detect_player_heading(minimap_bgr: np.ndarray) -> float | None:
    """Detect player/camera heading angle (0=N, 90=E, 180=S, 270=W).

    Prefers the crisp 90-degree white camera FOV cone on real Genshin minimaps (zero 120-deg flip)
    and falls back to the tight centered cyan arrow detector (for synthetic/no-cone frames).
    """
    if minimap_bgr is None or minimap_bgr.size == 0:
        return None
    cone = detect_camera_cone_heading(minimap_bgr)
    if cone is not None:
        return cone
    h, w = minimap_bgr.shape[:2]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0

    # Tight central circular mask around the player arrow (r <= 0.25 * r_half)
    # to avoid catching nearby blue teleport waypoints or rivers at r ~ 35-40px.
    center_mask = _radial_mask(h, w, 0.0, 0.25)
    hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV)
    cyan_mask = cv2.inRange(hsv, (82, 150, 165), (118, 255, 255))
    mask = cv2.bitwise_and(cyan_mask, center_mask)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels <= 1:
        return None
    best_lbl = max(range(1, num_labels), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
    if int(stats[best_lbl, cv2.CC_STAT_AREA]) < 8:
        return None

    ys, xs = np.nonzero(labels == best_lbl)
    acx = float(xs.mean())
    acy = float(ys.mean())
    dxs = xs.astype(np.float64) - acx
    dys = ys.astype(np.float64) - acy

    # Use cv2.minEnclosingTriangle on the arrow blob: the vertex with the smallest
    # interior angle is the arrowhead tip (immune to wide chevron tail wings).
    if len(xs) >= 12:
        try:
            pts = np.column_stack([xs, ys]).astype(np.float32)
            _area, tri = cv2.minEnclosingTriangle(pts)
            if tri is not None:
                tri_pts = tri.reshape(3, 2)
                best_ang = 999.0
                tip_dx = 0.0
                tip_dy = 0.0
                for k in range(3):
                    a = tri_pts[k]
                    v1 = tri_pts[(k + 1) % 3] - a
                    v2 = tri_pts[(k + 2) % 3] - a
                    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                    if denom <= 1e-6:
                        continue
                    cos_v = max(-1.0, min(1.0, float(np.dot(v1, v2) / denom)))
                    int_ang = math.degrees(math.acos(cos_v))
                    if int_ang < best_ang:
                        best_ang = int_ang
                        tip_dx = float(a[0]) - acx
                        tip_dy = float(a[1]) - acy
                if math.hypot(tip_dx, tip_dy) >= 1.5:
                    return vector_to_bearing_deg(tip_dx, tip_dy)
        except Exception:
            pass

    dists = np.hypot(dxs, dys)
    max_dist = float(dists.max())
    tip_mask = dists >= max(0.0, max_dist - 2.0)
    tip_dx = float(dxs[tip_mask].mean())
    tip_dy = float(dys[tip_mask].mean())
    if math.hypot(tip_dx, tip_dy) < 1.5:
        return None
    return vector_to_bearing_deg(tip_dx, tip_dy)


def estimate_camera_cone_angles(minimaps_bgr: list[np.ndarray]) -> list[float | None]:
    """Estimate each frame's minimap camera FOV cone bearing [0, 360) via minimum-background subtraction.

    Cancels static terrain and bright overlapping icons (e.g., Statue of The Seven) completely
    whenever the camera sweeps across at least two distinct headings.
    """
    if not minimaps_bgr:
        return []
    if len(minimaps_bgr) < 2:
        return [None for _ in minimaps_bgr]

    vs = [cv2.cvtColor(mm, cv2.COLOR_BGR2HSV)[:, :, 2].astype(np.float32) for mm in minimaps_bgr]
    h, w = vs[0].shape[:2]
    if h == 0 or w == 0 or any(v.shape[:2] != (h, w) for v in vs):
        return [None for _ in minimaps_bgr]

    bg = np.minimum.reduce(vs)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    r_half = 0.5 * min(h, w)
    yy, xx = np.mgrid[:h, :w]
    dx = xx - cx
    dy = yy - cy
    r = np.hypot(dx, dy)
    ring = (r >= 0.24 * r_half) & (r <= 0.78 * r_half)
    if not np.any(ring):
        return [None for _ in minimaps_bgr]

    ang = ((np.degrees(np.arctan2(dx, -dy)) + 360.0) % 360.0)[ring].astype(np.int32) % 360
    kernel = np.ones(90, dtype=np.float64)

    out: list[float | None] = []
    for v in vs:
        diff = np.maximum(0.0, v - bg)[ring]
        bins = np.zeros(360, dtype=np.float64)
        np.add.at(bins, ang, diff)
        ext = np.concatenate([bins, bins, bins])
        conv = np.convolve(ext, kernel, mode="same")[360:720]
        peak_val = float(conv.max())
        if peak_val < 1e-3 or (peak_val / 90.0) < 2.0:
            out.append(None)
        else:
            out.append(float(np.argmax(conv)))
    return out


def _is_excluded_minimap_corner(mx: float, my: float, w: int, h: int) -> bool:
    """Exclude top-left Paimon icon and bottom-left quest scroll overlaps on the minimap crop."""
    if mx < 0.27 * w and my < 0.34 * h:
        return True
    if mx < 0.24 * w and my > 0.72 * h:
        return True
    return False


def detect_marker_elevation(
    minimap_bgr: np.ndarray,
    pixel_x: float,
    pixel_y: float,
    radius: float = 10.0,
) -> str:
    """Detect Genshin's small white ▲ ('above') or ▼ ('below') elevation triangle next to a minimap marker."""
    if minimap_bgr is None or minimap_bgr.size == 0:
        return "unknown"
    h, w = minimap_bgr.shape[:2]
    scale = min(h, w) / 166.0
    hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV)
    half_x = max(4, int(round(6.0 * scale)))
    gap = max(1, int(round(1.5 * scale)))
    win_h = max(4, int(round(7.5 * scale)))

    x1 = max(0, int(round(pixel_x)) - half_x)
    x2 = min(w, int(round(pixel_x)) + half_x + 1)
    if x2 - x1 < 4:
        return "unknown"

    ay2 = max(0, int(round(pixel_y - radius)) - gap)
    ay1 = max(0, ay2 - win_h)
    by1 = min(h, int(round(pixel_y + radius)) + gap)
    by2 = min(h, by1 + win_h)

    white_mask = (hsv[:, :, 1] <= 75) & (hsv[:, :, 2] >= 200)
    min_px = max(4, int(round(4.0 * scale * scale)))

    def _window_score(y1: int, y2: int) -> tuple[int, float]:
        if y2 - y1 < 2:
            return 0, 0.0
        patch_w = white_mask[y1:y2, x1:x2]
        patch_v = hsv[y1:y2, x1:x2, 2]
        cnt = int(patch_w.sum())
        bg_mask = ~patch_w
        if cnt < min_px or int(bg_mask.sum()) < 4:
            return 0, 0.0
        contrast = float(patch_v[patch_w].mean()) - float(patch_v[bg_mask].mean())
        if contrast < 30.0:
            return 0, contrast
        return cnt, contrast

    above_cnt, above_contrast = _window_score(ay1, ay2)
    below_cnt, below_contrast = _window_score(by1, by2)

    if above_cnt >= min_px and above_cnt >= below_cnt + 2 and above_contrast >= 30.0:
        return "above"
    if below_cnt >= min_px and below_cnt >= above_cnt + 2 and below_contrast >= 30.0:
        return "below"
    return "level"


def detect_monster_badge_marker(
    minimap_bgr: np.ndarray,
    allow_fallback: bool = True,
) -> MarkerDetection | None:
    """Detect Genshin's white-rimmed, dark-navy circular monster tracking badge on the minimap.

    Handles both normal circular badges and badges bearing the white elevation arrow (▲/▼).
    """
    if minimap_bgr is None or minimap_bgr.size == 0:
        return None
    h, w = minimap_bgr.shape[:2]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    r_half = 0.5 * min(h, w)
    scale_lin = min(h, w) / 166.0
    scale_area = scale_lin * scale_lin

    hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    yy, xx = np.ogrid[:h, :w]

    # Pass 1: dark-navy disc interior + white outer rim (immune to ▲/▼ arrows and touching cliffs)
    dark_navy = cv2.inRange(hsv, np.array([85, 5, 15]), np.array([165, 165, 125]))
    dark_closed = cv2.morphologyEx(dark_navy, cv2.MORPH_CLOSE, k3)
    ring_inner = _radial_mask(h, w, 0.08, 0.94)
    dn_contours, _ = cv2.findContours(
        cv2.bitwise_and(dark_closed, ring_inner), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    white_px = (hsv[:, :, 1] <= 80) & (hsv[:, :, 2] >= 175)

    best_score = -1.0
    best_det: MarkerDetection | None = None

    for cnt in dn_contours:
        area = float(cv2.contourArea(cnt))
        if area < 110.0 * scale_area or area > 420.0 * scale_area:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-6:
            continue
        circularity = 4.0 * math.pi * area / (perim * perim)
        if circularity < 0.65:
            continue
        (mx, my), r = cv2.minEnclosingCircle(cnt)
        if r < 6.5 * scale_lin or r > 13.0 * scale_lin:
            continue
        if _is_excluded_minimap_corner(float(mx), float(my), w, h):
            continue
        d = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
        rim = (d >= r - 0.5) & (d <= r + 2.2 * scale_lin)
        if int(rim.sum()) < 14:
            continue
        rim_white_ratio = float(white_px[rim].mean())
        if rim_white_ratio < 0.28:
            continue
        score = area * circularity * rim_white_ratio
        if score > best_score:
            best_score = score
            dx = float(mx) - cx
            dy = float(my) - cy
            best_det = MarkerDetection(
                angle_deg=vector_to_bearing_deg(dx, dy),
                norm_dist=math.hypot(dx, dy) / max(1.0, r_half),
                pixel_x=float(mx),
                pixel_y=float(my),
                area=area,
                elevation=detect_marker_elevation(minimap_bgr, float(mx), float(my), float(r)),
            )

    # Pass 1b: FOV-cone-washed indigo monster badge (white 90° camera cone raises V to ~103..165)
    if best_det is None:
        washed = cv2.inRange(hsv, np.array([102, 18, 45]), np.array([155, 165, 165]))
        washed_closed = cv2.morphologyEx(washed, cv2.MORPH_CLOSE, k3)
        w_contours, _ = cv2.findContours(
            cv2.bitwise_and(washed_closed, ring_inner), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        white_px_strict = (hsv[:, :, 1] <= 80) & (hsv[:, :, 2] >= 180)
        for cnt in w_contours:
            area = float(cv2.contourArea(cnt))
            if area < 110.0 * scale_area or area > 420.0 * scale_area:
                continue
            perim = float(cv2.arcLength(cnt, True))
            if perim <= 1e-6:
                continue
            circularity = 4.0 * math.pi * area / (perim * perim)
            if circularity < 0.65:
                continue
            (mx, my), r = cv2.minEnclosingCircle(cnt)
            if r < 6.5 * scale_lin or r > 13.0 * scale_lin:
                continue
            if _is_excluded_minimap_corner(float(mx), float(my), w, h):
                continue
            d = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
            rim = (d >= r - 0.5) & (d <= r + 2.2 * scale_lin)
            if int(rim.sum()) < 14:
                continue
            rim_white_ratio = float(white_px_strict[rim].mean())
            if rim_white_ratio < 0.30:
                continue
            score = area * circularity * rim_white_ratio
            if score > best_score:
                best_score = score
                dx = float(mx) - cx
                dy = float(my) - cy
                best_det = MarkerDetection(
                    angle_deg=vector_to_bearing_deg(dx, dy),
                    norm_dist=math.hypot(dx, dy) / max(1.0, r_half),
                    pixel_x=float(mx),
                    pixel_y=float(my),
                    area=area,
                    elevation=detect_marker_elevation(minimap_bgr, float(mx), float(my), float(r)),
                )

    if best_det is not None or not allow_fallback:
        return best_det

    # Pass 2: fallback white-ring contour detector (handles synthetic/non-navy badges)
    white = cv2.inRange(hsv, np.array([0, 0, 175]), np.array([180, 75, 255]))
    white_bridged = cv2.dilate(white, k3, iterations=1)
    ring_mask = _radial_mask(h, w, 0.08, 0.96)
    masked = cv2.bitwise_and(white_bridged, ring_mask)
    contours, _ = cv2.findContours(masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 160.0 * scale_area
    max_area = 520.0 * scale_area
    min_r = 7.5 * scale_lin
    max_r = 15.0 * scale_lin

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-6:
            continue
        circularity = 4.0 * math.pi * area / (perim * perim)
        if circularity < 0.68:
            continue
        (mx, my), r = cv2.minEnclosingCircle(cnt)
        if r < min_r or r > max_r:
            continue
        if _is_excluded_minimap_corner(float(mx), float(my), w, h):
            continue

        inner = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(inner, (int(round(mx)), int(round(my))), max(2, int(round(r * 0.65))), 255, -1)
        v_vals = hsv[:, :, 2][inner > 0]
        if v_vals.size == 0:
            continue
        dark_ratio = float(np.mean(v_vals < 110))
        if dark_ratio < 0.35:
            continue

        score = area * circularity * dark_ratio
        if score > best_score:
            best_score = score
            dx = float(mx) - cx
            dy = float(my) - cy
            best_det = MarkerDetection(
                angle_deg=vector_to_bearing_deg(dx, dy),
                norm_dist=math.hypot(dx, dy) / max(1.0, r_half),
                pixel_x=float(mx),
                pixel_y=float(my),
                area=area,
                elevation=detect_marker_elevation(minimap_bgr, float(mx), float(my), float(r)),
            )

    return best_det


def detect_yellow_tracking_marker(minimap_bgr: np.ndarray) -> MarkerDetection | None:
    """Detect monster tracking badge (priority 1) or golden-yellow tracking marker (priority 2)."""
    if minimap_bgr is None or minimap_bgr.size == 0:
        return None
    # Priority 1: high-confidence dark-navy monster badge with white rim (real Genshin UI)
    badge = detect_monster_badge_marker(minimap_bgr, allow_fallback=False)
    if badge is not None:
        return badge

    h, w = minimap_bgr.shape[:2]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    r_half = 0.5 * min(h, w)
    scale_area = (min(h, w) / 166.0) ** 2

    ring_mask = _radial_mask(h, w, 0.13, 0.99)
    hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv, (15, 145, 170), (38, 255, 255))
    mask = cv2.bitwise_and(yellow_mask, ring_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = min(380.0 * scale_area, 0.14 * (math.pi * r_half * r_half))

    best_score = -1.0
    best_det: MarkerDetection | None = None

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 10.0 or area > max_area:
            continue
        _bx, _by, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1.0, float(bh))
        if aspect < 0.40 or aspect > 2.50:
            continue
        moments = cv2.moments(cnt)
        if moments["m00"] <= 1e-6:
            continue
        mx = float(moments["m10"] / moments["m00"])
        my = float(moments["m01"] / moments["m00"])
        if _is_excluded_minimap_corner(mx, my, w, h):
            continue

        cnt_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
        mean_hsv = cv2.mean(hsv, mask=cnt_mask)
        score = float(mean_hsv[1]) * float(mean_hsv[2]) * min(area, 250.0)
        if score > best_score:
            best_score = score
            dx = mx - cx
            dy = my - cy
            norm_dist = math.hypot(dx, dy) / max(1.0, r_half)
            best_det = MarkerDetection(
                angle_deg=vector_to_bearing_deg(dx, dy),
                norm_dist=norm_dist,
                pixel_x=mx,
                pixel_y=my,
                area=area,
                elevation=detect_marker_elevation(minimap_bgr, mx, my, max(6.0, 0.5 * max(bw, bh))),
            )

    if best_det is not None:
        return best_det
    return detect_monster_badge_marker(minimap_bgr, allow_fallback=True)


def detect_oculus_star(minimap_bgr: np.ndarray) -> MarkerDetection | None:
    """Detect pure white 4-point oculus star icon on the minimap with anti-snow contrast check."""
    if minimap_bgr is None or minimap_bgr.size == 0:
        return None
    h, w = minimap_bgr.shape[:2]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    r_half = 0.5 * min(h, w)

    ring_mask = _radial_mask(h, w, 0.16, 0.92)
    hsv = cv2.cvtColor(minimap_bgr, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, (0, 0, 235), (180, 35, 255))
    mask = cv2.bitwise_and(white_mask, ring_mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scale = (min(h, w) / 166.0) ** 2
    min_area = max(6.0, 10.0 * scale)
    max_area = max(40.0, 220.0 * scale)

    v_channel = hsv[:, :, 2]
    best_score = -1.0
    best_det: MarkerDetection | None = None

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        # Anti-snow false positive check: surrounding neighborhood must be darker than pure white
        pad = 6
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
        patch_v = v_channel[y1:y2, x1:x2]
        patch_white = white_mask[y1:y2, x1:x2]
        bg_mask = (patch_white == 0).astype(np.uint8) * 255
        if cv2.countNonZero(bg_mask) < 10:
            continue
        bg_mean_v = float(cv2.mean(patch_v, mask=bg_mask)[0])
        if bg_mean_v >= 210.0:
            continue

        moments = cv2.moments(cnt)
        if moments["m00"] <= 1e-6:
            continue
        mx = float(moments["m10"] / moments["m00"])
        my = float(moments["m01"] / moments["m00"])
        contrast = 255.0 - bg_mean_v
        score = contrast * area
        if score > best_score:
            best_score = score
            dx = mx - cx
            dy = my - cy
            best_det = MarkerDetection(
                angle_deg=vector_to_bearing_deg(dx, dy),
                norm_dist=math.hypot(dx, dy) / max(1.0, r_half),
                pixel_x=mx,
                pixel_y=my,
                area=area,
            )

    return best_det


def minimap_displacement_score(mm_a: np.ndarray, mm_b: np.ndarray) -> float:
    """Estimate terrain change on the minimap ring (0 = completely static / stuck)."""
    if mm_a is None or mm_b is None or mm_a.size == 0 or mm_b.size == 0:
        return 0.0
    gray_a = cv2.cvtColor(cv2.resize(mm_a, (120, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(cv2.resize(mm_b, (120, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    ring_mask = _radial_mask(120, 120, 0.18, 0.84)
    diff = cv2.absdiff(gray_a, gray_b)
    return float(cv2.mean(diff, mask=ring_mask)[0])


def annotate_minimap(
    minimap_bgr: np.ndarray,
    heading: float | None,
    marker: MarkerDetection | None,
    oculus: MarkerDetection | None,
) -> np.ndarray:
    """Draw detected heading ray, tracking marker, and oculus star onto a copy of the minimap."""
    canvas = minimap_bgr.copy()
    h, w = canvas.shape[:2]
    cx = int(round((w - 1) / 2.0))
    cy = int(round((h - 1) / 2.0))
    r_half = 0.5 * min(h, w)

    if heading is not None:
        rad = math.radians(heading)
        ex = int(round(cx + math.sin(rad) * r_half * 0.65))
        ey = int(round(cy - math.cos(rad) * r_half * 0.65))
        cv2.line(canvas, (cx, cy), (ex, ey), (255, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 3, (255, 255, 0), -1)

    if marker is not None:
        cv2.circle(canvas, (int(round(marker.pixel_x)), int(round(marker.pixel_y))), 8, (0, 255, 255), 2)

    if oculus is not None:
        cv2.circle(canvas, (int(round(oculus.pixel_x)), int(round(oculus.pixel_y))), 8, (255, 0, 255), 2)

    return canvas
