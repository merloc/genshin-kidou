"""Shared immutable/lightweight contracts across S0, S1, S2, and Flywheel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from src.capture.screen import WindowRect


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    ts_mono: float
    bgr: np.ndarray
    window_rect: WindowRect
    motion_score: float = 0.0
    capture_backend: str = "dxcam"


@dataclass(frozen=True)
class DetectionBox:
    label: str
    conf: float
    x1_norm: int  # 0..1000
    y1_norm: int
    x2_norm: int
    y2_norm: int

    @property
    def center_norm(self) -> tuple[int, int]:
        return ((self.x1_norm + self.x2_norm) // 2, (self.y1_norm + self.y2_norm) // 2)

    @property
    def area_norm(self) -> int:
        return max(0, self.x2_norm - self.x1_norm) * max(0, self.y2_norm - self.y1_norm)


@dataclass(frozen=True)
class WorldState:
    ts_mono: float
    epoch_id: int
    heading_deg: float | None = None
    # (left, center, right, bottom_cliff) normalized traversability in [0, 1]
    depth_sectors: tuple[float, float, float, float] | None = None
    detections: tuple[DetectionBox, ...] = ()
    low_conf_detections: tuple[DetectionBox, ...] = ()
    interact_items: tuple[str, ...] = ()
    pickup_toasts: tuple[str, ...] = ()
    enemy_hp_present: bool = False
    party_dead_count: int = 0
    alive_party_slots: tuple[int, ...] = (1, 2, 3, 4)
    revive_modal_open: bool = False
    in_loading: bool = False
    gliding: bool = False
    stuck_score: float = 0.0
    vram_free_gb: float | None = None
    marker_angle_deg: float | None = None
    marker_norm_dist: float | None = None
    marker_elev: str = "unknown"
    stamina_low: bool = False
    oculus_detected: bool = False
    screen_state: str = "overworld"
    enemy_hp_x_norm: int | None = None


@dataclass(frozen=True)
class MotionIntent:
    epoch_id: int
    base_frame_ts: float
    source: Literal["s1", "s2", "combat", "safety"]
    ttl_sec: float = 0.5
    move_x: float = 0.0  # -1(A) .. +1(D)
    move_y: float = 0.0  # -1(S) .. +1(W)
    sprint: bool = False
    jump: bool = False
    yaw_rate_dps: float = 0.0
    pitch_rate_dps: float = 0.0
    tap_keys: tuple[str, ...] = ()
    click_norm_xy: tuple[int, int] | None = None
    click_button: Literal["left", "right"] = "left"


@dataclass(frozen=True)
class Subgoal:
    op: str  # NOOP | UI_CLICK | KEY | NAV | APPROACH | STEER | COMBAT | WAIT | DONE | ASK_BGI
    args: dict[str, Any] = field(default_factory=dict)
    epoch_id: int = 1
    created_ts: float = 0.0
    ttl_sec: float = 4.0
    raw: str = ""


@dataclass(frozen=True)
class GoalSpec:
    text: str
    target_name: str = ""
    target_count: int = 10
    combat_profile: str = "default"
    max_cost_cny: float = 2.0
    max_steps: int = 80


@dataclass
class ExecutionFeedback:
    epoch_id: int
    ts_mono: float
    last_command: str = ""
    effective_disp: float = 0.0
    heading_delta: float = 0.0
    preempted_by_human: bool = False
    dropped_stale_count: int = 0
    pickup_confirmed: list[str] = field(default_factory=list)
    note: str = ""
