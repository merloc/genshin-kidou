"""Pure-vision 28-dim WorldState and 6-dim relaxed action encodings for the local physics model."""

from __future__ import annotations

import math

import numpy as np

from src.nav.minimap import shortest_angle_diff
from src.runtime.types import MotionIntent, WorldState

STATE_DIM = 28
ACTION_DIM = 6


def _clip(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if not math.isfinite(val):
        return 0.0
    return max(lo, min(hi, float(val)))


def encode_world_state(
    ws: WorldState,
    prev_yaw_rate: float = 0.0,
    minimap_disp: float = 0.0,
    bias_hint: float = 0.0,
    climbing: bool = False,
    prev_center_depth: float | None = None,
    max_yaw_dps: float = 180.0,
) -> np.ndarray:
    """Encode WorldState into a bounded float32 vector of length STATE_DIM (28)."""
    vec = np.zeros(STATE_DIM, dtype=np.float32)

    # [0:6] Minimap target polar coords + elevation one-hot (above, level, below)
    if ws.marker_norm_dist is not None:
        vec[0] = _clip(ws.marker_norm_dist, 0.0, 1.5)
    if ws.marker_angle_deg is not None and ws.heading_deg is not None:
        err_rad = math.radians(shortest_angle_diff(float(ws.heading_deg), float(ws.marker_angle_deg)))
        vec[1] = _clip(math.sin(err_rad))
        vec[2] = _clip(math.cos(err_rad))
    elev = (ws.marker_elev or "unknown").strip().lower()
    if elev == "above":
        vec[3] = 1.0
    elif elev == "level":
        vec[4] = 1.0
    elif elev == "below":
        vec[5] = 1.0

    # [6:12] Depth sectors (L, C, R, bottom_cliff), center depth velocity, stuck score
    if ws.depth_sectors is not None and len(ws.depth_sectors) >= 4:
        vec[6] = _clip(ws.depth_sectors[0], 0.0, 1.0)
        vec[7] = _clip(ws.depth_sectors[1], 0.0, 1.0)
        vec[8] = _clip(ws.depth_sectors[2], 0.0, 1.0)
        vec[9] = _clip(ws.depth_sectors[3], 0.0, 1.0)
        if prev_center_depth is not None:
            vec[10] = _clip((float(ws.depth_sectors[1]) - float(prev_center_depth)) * 4.0)
    else:
        vec[6:10] = 0.5
    vec[11] = _clip(ws.stuck_score, 0.0, 1.0)

    # [12:20] Self kinematics & vitals
    if ws.heading_deg is not None:
        hr = math.radians(float(ws.heading_deg))
        vec[12] = _clip(math.sin(hr))
        vec[13] = _clip(math.cos(hr))
    vec[14] = _clip(minimap_disp / 10.0, 0.0, 1.0)
    vec[15] = _clip(prev_yaw_rate / max(1.0, max_yaw_dps))
    vec[16] = 1.0 if ws.gliding else 0.0
    vec[17] = 1.0 if climbing else 0.0
    vec[18] = 0.0 if ws.stamina_low else 1.0
    vec[19] = _clip(max(0, 4 - int(ws.party_dead_count)) / 4.0, 0.0, 1.0)

    # [20:28] Closest/strongest detection + HUD flags + bias hint
    if ws.detections:
        best = max(ws.detections, key=lambda b: b.conf * max(1, b.area_norm))
        cx, cy = best.center_norm
        vec[20] = 1.0
        vec[21] = _clip((cx - 500.0) / 500.0)
        vec[22] = _clip((cy - 500.0) / 500.0)
        vec[23] = _clip(best.area_norm / 250000.0, 0.0, 1.0)
    vec[24] = 1.0 if ws.enemy_hp_present else 0.0
    vec[25] = 1.0 if ws.interact_items else 0.0
    vec[26] = 1.0 if ws.revive_modal_open else 0.0
    vec[27] = _clip(bias_hint)

    return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)


def encode_motion_intent(
    intent: MotionIntent | None,
    max_yaw_dps: float = 180.0,
) -> np.ndarray:
    """Encode MotionIntent into a 6-dim relaxed action vector."""
    act = np.zeros(ACTION_DIM, dtype=np.float32)
    if intent is None:
        return act
    act[0] = _clip(intent.move_x)
    act[1] = _clip(intent.move_y)
    act[2] = _clip(intent.yaw_rate_dps / max(1.0, max_yaw_dps))
    act[3] = 1.0 if intent.sprint else 0.0
    act[4] = 1.0 if intent.jump else 0.0
    act[5] = 1.0 if ("space" in intent.tap_keys) else 0.0
    return np.nan_to_num(act, nan=0.0, posinf=1.0, neginf=-1.0)


def decode_action_to_intent(
    action: np.ndarray,
    epoch_id: int,
    now_mono: float,
    max_yaw_dps: float = 180.0,
    ttl_sec: float = 0.45,
) -> MotionIntent:
    """Decode a 6-dim continuous policy action into a MotionIntent for ServoController."""
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    if a.size < ACTION_DIM:
        raise ValueError(f"Expected action vector of len {ACTION_DIM}, got {a.size}")
    move_x = _clip(float(a[0]))
    move_y = _clip(float(a[1]))
    yaw_rate = _clip(float(a[2])) * float(max_yaw_dps)
    sprint = float(a[3]) > 0.5
    jump = float(a[4]) > 0.6
    glide_tap = float(a[5]) > 0.6
    taps = ("space",) if glide_tap else ()
    return MotionIntent(
        epoch_id=epoch_id,
        base_frame_ts=now_mono,
        source="s1",
        ttl_sec=ttl_sec,
        move_x=0.0 if abs(move_x) < 0.12 else move_x,
        move_y=0.0 if abs(move_y) < 0.12 else move_y,
        sprint=sprint,
        jump=jump,
        yaw_rate_dps=0.0 if abs(yaw_rate) < 3.0 else yaw_rate,
        tap_keys=taps,
    )
