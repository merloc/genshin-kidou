"""Zero-token minimap yellow-marker tracker with stuck detection and oculus alert."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from src.capture.screen import crop_minimap
from src.config import GameConfig, NavigationConfig
from src.nav.minimap import (
    detect_oculus_star,
    detect_player_heading,
    detect_yellow_tracking_marker,
    minimap_displacement_score,
    shortest_angle_diff,
)
from src.nav.screen_state import count_dead_party_members, is_gliding_or_climbing
from src.tasks.domain_detectors import has_enemy_hp_hint, is_loading_screen


@dataclass(frozen=True)
class TrackingResult:
    status: str  # arrived | enemy_encountered | stuck | marker_lost | timeout
    elapsed_sec: float
    steps_taken: int
    last_marker_dist: float | None
    oculus_detected: bool
    enemy_detected: bool
    note: str = ""
    mean_displacement: float = 0.0


class TrackingNavigator:
    """Follows Adventurer Handbook yellow tracking markers using pure local OpenCV."""

    def __init__(
        self,
        capturer: Any,
        primitives: Any,
        game_config: GameConfig,
        nav_config: NavigationConfig,
        fallback_fullscreen: bool = False,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.capturer = capturer
        self.primitives = primitives
        self.game_config = game_config
        self.nav_config = nav_config
        self.fallback_fullscreen = fallback_fullscreen
        self._on_event = on_event

    def _emit(self, message: str) -> None:
        if self._on_event is not None:
            self._on_event(message)

    def follow_tracking_marker(
        self,
        max_seconds: float = 25.0,
        sprint: bool = True,
        stop_on_enemy: bool = True,
        initial_dead_count: int = 0,
    ) -> TrackingResult:
        safety = self.primitives.driver.safety
        t0 = time.perf_counter()
        deadline = t0 + max(0.5, float(max_seconds))

        prev_mm = None
        stuck_strikes = 0
        dead_strikes = 0
        missing_marker_strikes = 0
        oculus_seen = False
        steps_taken = 0
        last_dist: float | None = None
        disp_sum = 0.0
        disp_count = 0

        while time.perf_counter() < deadline:
            safety.check_or_raise()
            frame = self.capturer.capture_game(fallback_fullscreen=self.fallback_fullscreen)
            img = frame.target_bgr

            if is_loading_screen(img):
                safety.sleep(0.5)
                continue

            dead_now = count_dead_party_members(img)
            if dead_now > initial_dead_count:
                dead_strikes += 1
                if dead_strikes >= 2:
                    elapsed = time.perf_counter() - t0
                    note = f"检测到队伍阵亡 ({dead_now} 人)，立刻中止当前路线"
                    self._emit(note)
                    return TrackingResult(
                        status="party_member_died",
                        elapsed_sec=elapsed,
                        steps_taken=steps_taken,
                        last_marker_dist=last_dist,
                        oculus_detected=oculus_seen,
                        enemy_detected=False,
                        note=note,
                        mean_displacement=(disp_sum / disp_count) if disp_count else 0.0,
                    )
                safety.sleep(0.25)
                continue
            dead_strikes = 0

            gliding = is_gliding_or_climbing(img)

            if stop_on_enemy and has_enemy_hp_hint(img):
                elapsed = time.perf_counter() - t0
                note = "导航途中检测到怪物血条，交回战斗小脑"
                self._emit(note)
                return TrackingResult(
                    status="enemy_encountered",
                    elapsed_sec=elapsed,
                    steps_taken=steps_taken,
                    last_marker_dist=last_dist,
                    oculus_detected=oculus_seen,
                    enemy_detected=True,
                    note=note,
                    mean_displacement=(disp_sum / disp_count) if disp_count else 0.0,
                )

            mm = crop_minimap(img, self.game_config.minimap_roi)

            if self.nav_config.detect_oculus and not oculus_seen:
                oculus = detect_oculus_star(mm)
                if oculus is not None:
                    oculus_seen = True
                    self._emit(
                        f"✨ 顺路发现疑似神瞳白星！(方位 {oculus.angle_deg:.0f}°, 距离比 {oculus.norm_dist:.2f})"
                    )

            marker = detect_yellow_tracking_marker(mm)
            if marker is None:
                missing_marker_strikes += 1
                if missing_marker_strikes >= 2:
                    elapsed = time.perf_counter() - t0
                    note = "小地图未检测到黄色讨伐追踪标"
                    return TrackingResult(
                        status="marker_lost",
                        elapsed_sec=elapsed,
                        steps_taken=steps_taken,
                        last_marker_dist=last_dist,
                        oculus_detected=oculus_seen,
                        enemy_detected=False,
                        note=note,
                        mean_displacement=(disp_sum / disp_count) if disp_count else 0.0,
                    )
                safety.sleep(0.15)
                continue

            missing_marker_strikes = 0
            last_dist = marker.norm_dist
            if marker.norm_dist <= self.nav_config.arrival_norm_dist:
                elapsed = time.perf_counter() - t0
                note = f"已抵达讨伐追踪目标附近 (dist={marker.norm_dist:.2f})"
                self._emit(note)
                return TrackingResult(
                    status="arrived",
                    elapsed_sec=elapsed,
                    steps_taken=steps_taken,
                    last_marker_dist=last_dist,
                    oculus_detected=oculus_seen,
                    enemy_detected=False,
                    note=note,
                    mean_displacement=(disp_sum / disp_count) if disp_count else 0.0,
                )

            heading = detect_player_heading(mm)
            if heading is not None:
                diff = shortest_angle_diff(heading, marker.angle_deg)
                if abs(diff) > self.nav_config.heading_deadzone_deg:
                    turn = max(
                        -self.nav_config.max_turn_step_deg,
                        min(self.nav_config.max_turn_step_deg, diff * self.nav_config.turn_gain),
                    )
                    self.primitives.turn_camera(turn, 0.0)

            if prev_mm is not None:
                disp = minimap_displacement_score(prev_mm, mm)
                disp_sum += disp
                disp_count += 1
                if disp < self.nav_config.stuck_threshold:
                    stuck_strikes += 1
                    if stuck_strikes == 1 and not gliding:
                        self._emit(f"小地图位移偏小 (disp={disp:.2f})，尝试跳跃脱障")
                        self.primitives.press_key("space", count=1)
                    elif stuck_strikes >= self.nav_config.stuck_max_strikes:
                        elapsed = time.perf_counter() - t0
                        note = f"连续 {stuck_strikes} 次卡住 (disp={disp:.2f})，请求大脑 VLM 脱困"
                        self._emit(note)
                        return TrackingResult(
                            status="stuck",
                            elapsed_sec=elapsed,
                            steps_taken=steps_taken,
                            last_marker_dist=last_dist,
                            oculus_detected=oculus_seen,
                            enemy_detected=False,
                            note=note,
                            mean_displacement=(disp_sum / disp_count) if disp_count else 0.0,
                        )
                else:
                    stuck_strikes = 0

            prev_mm = mm
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            walk_sec = min(self.nav_config.step_walk_sec, max(0.1, remaining))
            self.primitives.move_forward(walk_sec, sprint=(sprint and not gliding), spam_f=False)
            steps_taken += 1

        elapsed = time.perf_counter() - t0
        return TrackingResult(
            status="timeout",
            elapsed_sec=elapsed,
            steps_taken=steps_taken,
            last_marker_dist=last_dist,
            oculus_detected=oculus_seen,
            enemy_detected=False,
            note=f"追踪导航达到最大时长 {max_seconds:.1f}s",
            mean_displacement=(disp_sum / disp_count) if disp_count else 0.0,
        )
