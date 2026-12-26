"""Read-only BetterGI sidecar observer harvesting Engine B physics transitions & Engine A SFT labels."""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np

from src.bridge.bgi_assets import BgiWaypoint, bgi_waypoint_to_dsl_label
from src.nav.minimap import shortest_angle_diff
from src.runtime.types import FramePacket, WorldState
from src.s0.event_recorder import EventFlywheelRecorder
from src.s2.quasi_stream import format_world_state_summary
from src.world_model.features import ACTION_DIM, encode_world_state

_VK_W = 0x57
_VK_A = 0x41
_VK_S = 0x53
_VK_D = 0x44
_VK_SHIFT = 0x10
_VK_SPACE = 0x20
_VK_F = 0x46
_VK_E = 0x45
_VK_Q = 0x51
_VK_LBUTTON = 0x01


@dataclass(frozen=True)
class InputSnapshot:
    move_x: float = 0.0
    move_y: float = 0.0
    sprint: bool = False
    jump: bool = False
    glide_tap: bool = False
    attack_click: bool = False
    f_tap: bool = False
    skill_tap: bool = False
    yaw_rate_dps: float = 0.0

    def to_action_vector(self, max_yaw_dps: float = 180.0) -> np.ndarray:
        yaw_norm = max(-1.0, min(1.0, self.yaw_rate_dps / max(1.0, max_yaw_dps)))
        return np.array(
            [
                max(-1.0, min(1.0, self.move_x)),
                max(-1.0, min(1.0, self.move_y)),
                yaw_norm,
                1.0 if self.sprint else 0.0,
                1.0 if self.jump else 0.0,
                1.0 if self.glide_tap else 0.0,
            ],
            dtype=np.float32,
        )


def probe_win32_input_state(
    prev_cursor_xy: tuple[int, int] | None = None,
    dt_sec: float = 0.1,
    yaw_gain_px_per_deg: float = 8.5,
) -> tuple[InputSnapshot, tuple[int, int] | None]:
    """Read-only Win32 key/cursor probe (zero injection, zero hooks)."""
    if not hasattr(ctypes, "windll"):
        return InputSnapshot(), prev_cursor_xy
    user32 = ctypes.windll.user32

    def _down(vk: int) -> bool:
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)

    move_y = (1.0 if _down(_VK_W) else 0.0) - (1.0 if _down(_VK_S) else 0.0)
    move_x = (1.0 if _down(_VK_D) else 0.0) - (1.0 if _down(_VK_A) else 0.0)
    sprint = _down(_VK_SHIFT)
    space = _down(_VK_SPACE)

    class _PT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    pt = _PT()
    cur_xy: tuple[int, int] | None = None
    yaw_rate = 0.0
    if user32.GetCursorPos(ctypes.byref(pt)):
        cur_xy = (int(pt.x), int(pt.y))
        if prev_cursor_xy is not None and dt_sec > 1e-3 and yaw_gain_px_per_deg > 1e-3:
            dx = cur_xy[0] - prev_cursor_xy[0]
            yaw_rate = max(-180.0, min(180.0, (dx / yaw_gain_px_per_deg) / dt_sec))

    return (
        InputSnapshot(
            move_x=move_x,
            move_y=move_y,
            sprint=sprint,
            jump=space,
            glide_tap=space,
            attack_click=_down(_VK_LBUTTON),
            f_tap=_down(_VK_F),
            skill_tap=_down(_VK_E) or _down(_VK_Q),
            yaw_rate_dps=yaw_rate,
        ),
        cur_xy,
    )


def infer_dsl_from_observation(
    ws: WorldState,
    inp: InputSnapshot,
    prev_gliding: bool = False,
) -> str | None:
    """Reverse-infer a CompactDSL label from observed WorldState + real key/mouse actions."""
    if ws.in_loading or ws.screen_state != "overworld":
        return None
    bearing = ws.marker_angle_deg if ws.marker_angle_deg is not None else ws.heading_deg
    brg_int = int(round(bearing or 0.0)) % 360

    if ws.enemy_hp_present and (inp.attack_click or inp.skill_tap):
        return "COMBAT profile=default mode=engage ttl=8.0"
    if ws.interact_items and inp.f_tap:
        return "KEY f"
    if ws.gliding or (
        not prev_gliding
        and inp.glide_tap
        and ws.depth_sectors is not None
        and ws.depth_sectors[3] < 0.28
    ):
        return f"GLIDE bearing={brg_int} ttl=4.0"
    if inp.move_y > 0.2:
        return f"NAV bearing={brg_int} sprint={1 if inp.sprint else 0} ttl=3.0"
    if abs(inp.yaw_rate_dps) >= 35.0:
        dx = int(round(max(-120.0, min(120.0, inp.yaw_rate_dps * 0.5))))
        return f"STEER dx={dx} dy=0 dur=0.5"
    return None


class BgiSidecarObserver:
    """Observes BetterGI runs at ~10Hz to record clean transitions and aligned SFT samples."""

    def __init__(
        self,
        recorder: EventFlywheelRecorder,
        input_probe_fn: Callable[[], InputSnapshot] | None = None,
        yaw_gain_px_per_deg: float = 8.5,
        save_sft_frames: bool = True,
        sft_min_interval_sec: float = 1.5,
    ) -> None:
        self.recorder = recorder
        self._input_probe_fn = input_probe_fn
        self.yaw_gain_px_per_deg = float(yaw_gain_px_per_deg)
        self.save_sft_frames = bool(save_sft_frames)
        self.sft_min_interval_sec = max(0.0, float(sft_min_interval_sec))

        self._prev_state_vec: np.ndarray | None = None
        self._prev_action_vec: np.ndarray | None = None
        self._prev_cursor_xy: tuple[int, int] | None = None
        self._prev_heading_deg: float | None = None
        self._prev_ts: float | None = None
        self._prev_gliding: bool = False
        self._last_sft_key: tuple[int, str] | None = None
        self._last_inferred_op: str = ""
        self._last_inferred_sft_ts: float = -1e9
        self.transitions_recorded: int = 0
        self.sft_recorded: int = 0

    def reset_sequence(self) -> None:
        """Reset sequential transition buffers between disconnected observation segments."""
        self._prev_state_vec = None
        self._prev_action_vec = None
        self._prev_heading_deg = None
        self._prev_gliding = False
        self._last_sft_key = None
        self._last_inferred_op = ""

    def _sample_input(self, dt_sec: float) -> InputSnapshot:
        if self._input_probe_fn is not None:
            return self._input_probe_fn()
        snap, cur_xy = probe_win32_input_state(
            prev_cursor_xy=self._prev_cursor_xy,
            dt_sec=dt_sec,
            yaw_gain_px_per_deg=self.yaw_gain_px_per_deg,
        )
        self._prev_cursor_xy = cur_xy
        return snap

    def step_once(
        self,
        frame_pkt: FramePacket | None,
        world_state: WorldState,
        bgi_progress: dict[str, Any] | None = None,
        now_mono: float | None = None,
    ) -> None:
        now = time.monotonic() if now_mono is None else now_mono
        dt_sec = 0.1 if self._prev_ts is None else max(0.02, min(0.5, now - self._prev_ts))
        self._prev_ts = now

        # Strictly drop loading & non-overworld screens to avoid teleport discontinuities.
        if world_state.in_loading or world_state.screen_state != "overworld":
            self.reset_sequence()
            return

        inp = self._sample_input(dt_sec)
        # Fallback to minimap heading delta when cursor delta is zero (DPI/window-size invariant).
        if (
            abs(inp.yaw_rate_dps) < 1e-3
            and self._prev_heading_deg is not None
            and world_state.heading_deg is not None
            and dt_sec > 1e-3
        ):
            est_yaw = shortest_angle_diff(self._prev_heading_deg, float(world_state.heading_deg)) / dt_sec
            inp = replace(inp, yaw_rate_dps=max(-180.0, min(180.0, est_yaw)))
        self._prev_heading_deg = (
            float(world_state.heading_deg) if world_state.heading_deg is not None else None
        )

        cur_state_vec = encode_world_state(world_state, prev_yaw_rate=inp.yaw_rate_dps)
        cur_action_vec = inp.to_action_vector()
        assert cur_action_vec.shape == (ACTION_DIM,)

        win_meta: dict[str, Any] = {}
        if frame_pkt is not None:
            win_meta["source_window_size"] = [
                int(frame_pkt.window_rect.width),
                int(frame_pkt.window_rect.height),
            ]

        if self._prev_state_vec is not None and self._prev_action_vec is not None:
            tr_action = self._prev_action_vec.copy()
            if abs(float(tr_action[2])) < 1e-3 and abs(float(cur_action_vec[2])) >= 1e-3:
                tr_action[2] = cur_action_vec[2]
            tr_meta: dict[str, Any] = {"source": "bgi_sidecar"}
            tr_meta.update(win_meta)
            self.recorder.record_transition(
                self._prev_state_vec,
                tr_action,
                cur_state_vec,
                meta=tr_meta,
            )
            self.transitions_recorded += 1

        self._prev_state_vec = cur_state_vec
        self._prev_action_vec = cur_action_vec

        if isinstance(bgi_progress, dict) and bgi_progress:
            wp = BgiWaypoint(
                id=int(bgi_progress.get("wp_index", 0) or 0),
                x=0.0,
                y=0.0,
                type=str(bgi_progress.get("wp_type", "path")),
                move_mode=str(bgi_progress.get("move_mode", "walk")),
                action=str(bgi_progress.get("action", "")),
            )
            bearing = world_state.marker_angle_deg if world_state.marker_angle_deg is not None else world_state.heading_deg
            dsl = bgi_waypoint_to_dsl_label(
                wp,
                bearing_deg=bearing,
                interact_items=world_state.interact_items,
                enemy_hp_present=world_state.enemy_hp_present,
            )
            if dsl:
                sft_key = (wp.id, dsl)
                if sft_key != self._last_sft_key:
                    self._last_sft_key = sft_key
                    sft_meta: dict[str, Any] = {
                        "wp_index": wp.id,
                        "bgi_move_mode": wp.move_mode,
                        "bgi_action": wp.action,
                    }
                    sft_meta.update(win_meta)
                    self.recorder.record_s2_decision(
                        frame_bgr=frame_pkt.bgr if frame_pkt is not None else None,
                        state_summary=format_world_state_summary(world_state),
                        dsl_raw=dsl,
                        dsl_op=dsl.split(None, 1)[0],
                        world_state=world_state,
                        source="bgi_sidecar",
                        meta=sft_meta,
                        save_frame=self.save_sft_frames,
                    )
                    self.sft_recorded += 1
        else:
            inferred_dsl = infer_dsl_from_observation(
                world_state,
                inp,
                prev_gliding=self._prev_gliding,
            )
            if inferred_dsl:
                op = inferred_dsl.split(None, 1)[0]
                if (op != self._last_inferred_op) or (
                    (now - self._last_inferred_sft_ts) >= self.sft_min_interval_sec
                ):
                    self._last_inferred_op = op
                    self._last_inferred_sft_ts = now
                    self.recorder.record_s2_decision(
                        frame_bgr=frame_pkt.bgr if frame_pkt is not None else None,
                        state_summary=format_world_state_summary(world_state),
                        dsl_raw=inferred_dsl,
                        dsl_op=op,
                        world_state=world_state,
                        source="bgi_inferred",
                        meta=win_meta or None,
                        save_frame=self.save_sft_frames,
                    )
                    self.sft_recorded += 1

        self._prev_gliding = bool(world_state.gliding)
