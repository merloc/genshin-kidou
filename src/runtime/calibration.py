"""Closed-loop mouse sensitivity calibration using minimap heading deltas."""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from src.nav.minimap import estimate_camera_cone_angles, shortest_angle_diff


@dataclass(frozen=True)
class CalibrationSample:
    dx_px: int
    before_deg: float
    after_deg: float
    delta_deg: float
    px_per_deg: float


@dataclass(frozen=True)
class CalibrationResult:
    yaw_gain_px_per_deg: float
    median_abs_err_deg: float
    samples: tuple[CalibrationSample, ...]
    saved_path: Path | None = None


def save_yaw_gain_to_local_config(project_root: Path, yaw_gain_px_per_deg: float) -> Path:
    """Persist calibrated yaw_gain_px_per_deg into config.local.yaml without clobbering other keys."""
    local_path = project_root / "config.local.yaml"
    data: dict = {}
    if local_path.exists():
        with local_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                data = loaded
    s0 = data.setdefault("s0", {})
    if not isinstance(s0, dict):
        s0 = {}
        data["s0"] = s0
    gain = round(float(yaw_gain_px_per_deg), 4)
    s0["yaw_gain_px_per_deg"] = gain
    ctrl = data.setdefault("control", {})
    if isinstance(ctrl, dict):
        ctrl["mouse_sensitivity_scale"] = gain
    with local_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return local_path


class MouseCalibrator:
    """Measures real degrees rotated per pixel delta using the minimap arrow."""

    def __init__(
        self,
        capture_minimap: Callable[[], np.ndarray],
        move_mouse_rel: Callable[[int, int], None],
        sleep_fn: Callable[[float], None] = time.sleep,
        heading_detector: Callable[[np.ndarray], float | None] | None = None,
    ) -> None:
        self.capture_minimap = capture_minimap
        self.move_mouse_rel = move_mouse_rel
        self.sleep_fn = sleep_fn
        self.heading_detector = heading_detector

    def run(
        self,
        test_deltas: tuple[int, ...] = (700, 700, 700, 700),
        settle_sec: float = 0.35,
    ) -> CalibrationResult:
        samples: list[CalibrationSample] = []

        if self.heading_detector is not None:
            for dx in test_deltas:
                if dx == 0:
                    continue
                before_deg = self.heading_detector(self.capture_minimap())
                if before_deg is None:
                    continue
                self.move_mouse_rel(int(dx), 0)
                if settle_sec > 0:
                    self.sleep_fn(settle_sec)
                after_deg = self.heading_detector(self.capture_minimap())
                if after_deg is None:
                    continue
                delta_deg = shortest_angle_diff(before_deg, after_deg)
                if abs(delta_deg) < 2.0:
                    continue
                ratio = abs(float(dx)) / abs(delta_deg)
                samples.append(
                    CalibrationSample(
                        dx_px=int(dx),
                        before_deg=before_deg,
                        after_deg=after_deg,
                        delta_deg=delta_deg,
                        px_per_deg=ratio,
                    )
                )
        else:
            # Multi-frame camera FOV cone background subtraction (immune to Statue/waypoint overlap).
            minimaps: list[np.ndarray] = [self.capture_minimap()]
            executed_deltas: list[int] = []
            for dx in test_deltas:
                if dx == 0:
                    continue
                self.move_mouse_rel(int(dx), 0)
                if settle_sec > 0:
                    self.sleep_fn(settle_sec)
                minimaps.append(self.capture_minimap())
                executed_deltas.append(int(dx))

            angles = estimate_camera_cone_angles(minimaps)
            for idx, dx in enumerate(executed_deltas):
                before_deg = angles[idx]
                after_deg = angles[idx + 1]
                if before_deg is None or after_deg is None:
                    continue
                delta_deg = shortest_angle_diff(before_deg, after_deg)
                if abs(delta_deg) < 5.0 or (dx * delta_deg) <= 0:
                    continue
                ratio = abs(float(dx)) / abs(delta_deg)
                samples.append(
                    CalibrationSample(
                        dx_px=dx,
                        before_deg=before_deg,
                        after_deg=after_deg,
                        delta_deg=delta_deg,
                        px_per_deg=ratio,
                    )
                )

        if not samples:
            raise RuntimeError("鼠标标定失败：未能从小地图稳定检测到朝向角变化。")

        gain = float(statistics.median(s.px_per_deg for s in samples))
        errors = [abs(abs(s.delta_deg) - (abs(s.dx_px) / gain)) for s in samples]
        med_err = float(statistics.median(errors))
        return CalibrationResult(
            yaw_gain_px_per_deg=gain,
            median_abs_err_deg=med_err,
            samples=tuple(samples),
        )
