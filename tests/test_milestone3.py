"""Unit tests for Milestone 3: minimap navigation, world hunt, and material route recorder/replayer."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.brain.client import BrainDecision
from src.brain.cost import CostTracker
from src.brain.tools import MATERIAL_ROUTE_TOOLS, WORLD_HUNT_TOOLS, ParsedToolCall
from src.capture.screen import CapturedFrame, WindowRect
from src.combat import CombatRunResult
from src.config import ControlConfig, NavigationConfig, WorldHuntConfig, load_config
from src.control.primitives import ActionPrimitives
from src.control.safety import SafetyGuard
from src.control.win_input import WinInputDriver
from src.nav import (
    MaterialRoute,
    RouteReplayer,
    RouteWaypoint,
    TrackingNavigator,
    annotate_minimap,
    detect_oculus_star,
    detect_player_heading,
    detect_yellow_tracking_marker,
    events_to_waypoints,
    list_routes,
    load_route,
    minimap_displacement_score,
    save_route,
    shortest_angle_diff,
)
from src.tasks import MaterialRouteTask, WorldHuntTask


def _draw_synthetic_minimap(
    size: int = 166,
    heading_deg: float | None = 0.0,
    marker_deg: float | None = None,
    marker_dist: float = 0.72,
    oculus_deg: float | None = None,
    oculus_dist: float = 0.58,
    bg_color: tuple[int, int, int] = (45, 75, 50),
    textured: bool = False,
    shift_x: int = 0,
) -> np.ndarray:
    mm = np.full((size, size, 3), bg_color, dtype=np.uint8)
    if textured:
        for y in range(0, size, 16):
            for x in range(0, size, 16):
                if ((x + shift_x) // 16 + y // 16) % 2 == 0:
                    cv2.rectangle(mm, (x, y), (min(size - 1, x + 10), min(size - 1, y + 10)), (85, 115, 70), -1)

    cx = size // 2
    cy = size // 2
    r_half = size / 2.0

    # Player cyan arrow centered at minimap (BGR pure cyan-blue matching HSV H~95)
    if heading_deg is not None:
        rad = math.radians(heading_deg)
        tip = (int(round(cx + math.sin(rad) * 18)), int(round(cy - math.cos(rad) * 18)))
        left_wing = (
            int(round(cx + math.sin(rad - 2.35) * 11)),
            int(round(cy - math.cos(rad - 2.35) * 11)),
        )
        right_wing = (
            int(round(cx + math.sin(rad + 2.35) * 11)),
            int(round(cy - math.cos(rad + 2.35) * 11)),
        )
        pts = np.array([tip, left_wing, right_wing], dtype=np.int32)
        cv2.fillPoly(mm, [pts], (255, 220, 20))

    # Golden-yellow tracking marker (BGR matching HSV H~25, high S & V)
    if marker_deg is not None:
        rad = math.radians(marker_deg)
        mx = int(round(cx + math.sin(rad) * marker_dist * r_half))
        my = int(round(cy - math.cos(rad) * marker_dist * r_half))
        cv2.circle(mm, (mx, my), 7, (10, 220, 255), -1)

    # Pure white 4-point oculus star
    if oculus_deg is not None:
        rad = math.radians(oculus_deg)
        ox = int(round(cx + math.sin(rad) * oculus_dist * r_half))
        oy = int(round(cy - math.cos(rad) * oculus_dist * r_half))
        star = np.array(
            [
                (ox, oy - 7),
                (ox + 3, oy - 3),
                (ox + 7, oy),
                (ox + 3, oy + 3),
                (ox, oy + 7),
                (ox - 3, oy + 3),
                (ox - 7, oy),
                (ox - 3, oy - 3),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mm, [star], (255, 255, 255))

    return mm


def _embed_minimap_in_frame(
    minimap_bgr: np.ndarray,
    minimap_roi: tuple[float, float, float, float],
    add_enemy_bar: bool = False,
) -> CapturedFrame:
    frame = np.full((720, 1280, 3), (60, 85, 70), dtype=np.uint8)
    frame[300:600, 400:1000] = (90, 110, 85)
    x1 = int(round(minimap_roi[0] * 1280))
    y1 = int(round(minimap_roi[1] * 720))
    x2 = int(round(minimap_roi[2] * 1280))
    y2 = int(round(minimap_roi[3] * 720))
    frame[y1:y2, x1:x2] = cv2.resize(minimap_bgr, (x2 - x1, y2 - y1))
    if add_enemy_bar:
        frame[220:232, 500:760] = (10, 10, 240)
    rect = WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)
    return CapturedFrame(raw_bgr=frame, target_bgr=frame, window_rect=rect, timestamp=time.time(), backend_used="mock")


class _MockCapturer:
    def __init__(self, frames: list[CapturedFrame]) -> None:
        self._frames = list(frames)
        self._idx = 0

    def capture_game(self, fallback_fullscreen: bool = False) -> CapturedFrame:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame


class _MockBrain:
    def __init__(self, calls: list[ParsedToolCall], cost_per_call: float = 0.001) -> None:
        self._calls = list(calls)
        self._idx = 0
        self.cost_tracker = CostTracker(price_per_1m_input_cny=1.0, price_per_1m_output_cny=4.0)
        self._cost_per_call = cost_per_call

    def decide_from_frame(self, frame_bgr, user_instruction, system_prompt, tools, jpeg_quality=82):
        tc = self._calls[min(self._idx, len(self._calls) - 1)]
        self._idx += 1
        in_tok = int(round(self._cost_per_call * 1_000_000))
        rec = self.cost_tracker.record(prompt_tokens=in_tok, completion_tokens=0, latency_sec=0.4)
        return BrainDecision(
            backend_name="mock",
            model="mock-vlm",
            content=f"step {self._idx}",
            tool_calls=[tc],
            prompt_tokens=rec.prompt_tokens,
            completion_tokens=rec.completion_tokens,
            latency_sec=rec.latency_sec,
            estimated_cost_cny=rec.cost_cny,
            image_bytes=1024,
        )


def _make_dry_primitives() -> tuple[SafetyGuard, WinInputDriver, ActionPrimitives]:
    safety = SafetyGuard(stop_key="f12")
    driver = WinInputDriver(safety=safety, dry_run=True)
    rect = WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)
    primitives = ActionPrimitives(
        driver=driver,
        control_config=ControlConfig(
            click_jitter_px=0,
            action_delay_ms_min=1,
            action_delay_ms_max=2,
            mouse_sensitivity_scale=8.5,
        ),
        window_rect_provider=lambda: rect,
    )
    return safety, driver, primitives


def test_minimap_heading_detection_four_cardinals() -> None:
    for expected in (0.0, 90.0, 180.0, 270.0):
        mm = _draw_synthetic_minimap(heading_deg=expected)
        detected = detect_player_heading(mm)
        assert detected is not None
        assert abs(shortest_angle_diff(expected, detected)) <= 12.0

    assert shortest_angle_diff(350.0, 10.0) == pytest.approx(20.0)
    assert shortest_angle_diff(10.0, 350.0) == pytest.approx(-20.0)


def test_minimap_yellow_marker_and_oculus_detection() -> None:
    mm = _draw_synthetic_minimap(heading_deg=0.0, marker_deg=45.0, marker_dist=0.72, oculus_deg=225.0, oculus_dist=0.58)
    marker = detect_yellow_tracking_marker(mm)
    oculus = detect_oculus_star(mm)
    assert marker is not None
    assert abs(shortest_angle_diff(45.0, marker.angle_deg)) <= 10.0
    assert marker.norm_dist == pytest.approx(0.72, abs=0.1)

    assert oculus is not None
    assert abs(shortest_angle_diff(225.0, oculus.angle_deg)) <= 12.0

    annotated = annotate_minimap(mm, 0.0, marker, oculus)
    assert annotated.shape == mm.shape

    # Solid white snowy terrain must NOT trigger false oculus alert
    snow_mm = _draw_synthetic_minimap(heading_deg=0.0, oculus_deg=225.0, bg_color=(248, 248, 248))
    assert detect_oculus_star(snow_mm) is None


def test_minimap_displacement_stuck_vs_moving() -> None:
    mm_a = _draw_synthetic_minimap(heading_deg=0.0, textured=True, shift_x=0)
    mm_b = _draw_synthetic_minimap(heading_deg=0.0, textured=True, shift_x=16)
    assert minimap_displacement_score(mm_a, mm_a.copy()) < 1.0
    assert minimap_displacement_score(mm_a, mm_b) > 5.0


def test_tracking_navigator_arrived_enemy_stuck() -> None:
    cfg = load_config("config.yaml")
    roi = cfg.game.minimap_roi
    nav_cfg = NavigationConfig(step_walk_sec=0.1, stuck_threshold=2.2, stuck_max_strikes=2, arrival_norm_dist=0.28)

    # 1. Arrived after turning right toward marker + oculus detected
    _, driver, prim = _make_dry_primitives()
    far_frame = _embed_minimap_in_frame(_draw_synthetic_minimap(heading_deg=0.0, marker_deg=60.0, marker_dist=0.7, oculus_deg=240.0), roi)
    near_frame = _embed_minimap_in_frame(_draw_synthetic_minimap(heading_deg=60.0, marker_deg=60.0, marker_dist=0.2), roi)
    nav = TrackingNavigator(_MockCapturer([far_frame, near_frame]), prim, cfg.game, nav_cfg)
    res = nav.follow_tracking_marker(max_seconds=5.0)
    assert res.status == "arrived"
    assert res.oculus_detected is True
    assert any(a.startswith("move_rel:") for a in driver.action_log)

    # 2. Enemy encountered mid-navigation
    _, _, prim2 = _make_dry_primitives()
    enemy_frame = _embed_minimap_in_frame(_draw_synthetic_minimap(heading_deg=0.0, marker_deg=0.0, marker_dist=0.7), roi, add_enemy_bar=True)
    nav2 = TrackingNavigator(_MockCapturer([enemy_frame]), prim2, cfg.game, nav_cfg)
    res2 = nav2.follow_tracking_marker(max_seconds=5.0)
    assert res2.status == "enemy_encountered"
    assert res2.enemy_detected is True

    # 3. Stuck on obstacle -> hops once then returns stuck
    _, driver3, prim3 = _make_dry_primitives()
    static_frame = _embed_minimap_in_frame(_draw_synthetic_minimap(heading_deg=0.0, marker_deg=0.0, marker_dist=0.7, textured=True), roi)
    nav3 = TrackingNavigator(_MockCapturer([static_frame]), prim3, cfg.game, nav_cfg)
    res3 = nav3.follow_tracking_marker(max_seconds=5.0)
    assert res3.status == "stuck"
    assert "key_down:space" in driver3.action_log


def test_route_recorder_events_and_serialization(tmp_path: Path) -> None:
    events = [
        {"type": "key_down", "key": "w", "t": 0.0, "heading_deg": 15.2},
        {"type": "key_down", "key": "shift", "t": 0.2},
        {"type": "key_up", "key": "shift", "t": 0.3},
        {"type": "key_up", "key": "w", "t": 1.4},
        {"type": "key_down", "key": "space", "t": 1.6},
        {"type": "key_up", "key": "space", "t": 1.7},
        {"type": "key_down", "key": "f", "t": 2.0},
        {"type": "key_up", "key": "f", "t": 2.1},
        # Accidental tiny tap (<0.12s) should be ignored
        {"type": "key_down", "key": "w", "t": 2.5},
        {"type": "key_up", "key": "w", "t": 2.55},
    ]
    wps = events_to_waypoints(events)
    assert len(wps) == 3
    assert wps[0].action == "move_forward" and wps[0].sprint is True and wps[0].target_heading_deg == 15.2
    assert wps[1].action == "press_key" and wps[1].key == "space"
    assert wps[2].action == "collect"

    route = MaterialRoute(name="test_qingxin", material="清心", description="demo", teleport_hint="绝云间", waypoints=wps)
    saved = save_route(route, tmp_path)
    assert saved.exists()
    loaded = load_route("test_qingxin", tmp_path)
    assert loaded.name == "test_qingxin" and len(loaded.waypoints) == 3
    assert len(list_routes(tmp_path)) == 1

    # Built-in sample route must load cleanly
    cfg = load_config("config.yaml")
    sample = load_route("qingxin_sample", cfg.routes_path)
    assert sample.material == "清心" and len(sample.waypoints) >= 2


def test_route_replayer_with_combat_stuck_and_oculus() -> None:
    cfg = load_config("config.yaml")
    roi = cfg.game.minimap_roi
    safety, _, prim = _make_dry_primitives()
    route = MaterialRoute(
        name="r1",
        material="清心",
        description="",
        teleport_hint="",
        waypoints=[
            RouteWaypoint(action="move_forward", seconds=0.9, target_heading_deg=90.0),
            RouteWaypoint(action="collect", seconds=0.4, note="悬崖边"),
        ],
    )
    frame_enemy = _embed_minimap_in_frame(_draw_synthetic_minimap(heading_deg=0.0, oculus_deg=220.0, textured=True), roi, add_enemy_bar=True)
    replayer = RouteReplayer(_MockCapturer([frame_enemy]), prim, cfg.game, cfg.navigation)

    flags = {"enemy": 0, "stuck": 0, "collect": 0, "oculus": 0}
    res = replayer.replay(
        route,
        on_enemy=lambda _f: flags.__setitem__("enemy", flags["enemy"] + 1),
        on_stuck=lambda _f, _w: flags.__setitem__("stuck", flags["stuck"] + 1),
        on_collect_point=lambda _f, _w: flags.__setitem__("collect", flags["collect"] + 1),
        on_oculus=lambda _f: flags.__setitem__("oculus", flags["oculus"] + 1),
    )
    assert res.waypoints_completed == 2
    assert flags["enemy"] >= 1
    assert flags["stuck"] == 1
    assert flags["collect"] == 1
    assert flags["oculus"] >= 1
    assert safety.get_held_state() == (set(), set())


def test_world_hunt_end_to_end_camp_and_chest(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    roi = cfg.game.minimap_roi
    safety, _, prim = _make_dry_primitives()

    class _FastCombat:
        def run_loop(self, profile_name: str, duration_sec: float = 12.0):
            return CombatRunResult(profile_name=profile_name, elapsed_sec=0.1, cycles_completed=1, steps_executed=5)

    class _MockNav:
        def follow_tracking_marker(self, max_seconds=20.0, sprint=True, stop_on_enemy=True):
            from src.nav import TrackingResult

            return TrackingResult(
                status="enemy_encountered",
                elapsed_sec=0.5,
                steps_taken=2,
                last_marker_dist=0.35,
                oculus_detected=True,
                enemy_detected=True,
                note="encountered hilichurls",
            )

    frame_marker = _embed_minimap_in_frame(_draw_synthetic_minimap(heading_deg=0.0, marker_deg=0.0), roi)
    brain = _MockBrain(
        [
            ParsedToolCall("press_key", {"key": "f1", "count": 1}),
            ParsedToolCall("click_ui", {"x": 500, "y": 500}),
            ParsedToolCall("follow_tracking_marker", {"max_seconds": 15.0, "sprint": True}),
            ParsedToolCall("report_camp_cleared", {"chests_opened": 1, "note": "顺手开了精致宝箱"}),
        ],
        cost_per_call=0.001,
    )
    assert any(t["function"]["name"] == "follow_tracking_marker" for t in WORLD_HUNT_TOOLS)
    assert any(t["function"]["name"] == "replay_route" for t in MATERIAL_ROUTE_TOOLS)

    task = WorldHuntTask(
        app_config=cfg,
        hunt_config=WorldHuntConfig(target_monster="丘丘人", target_camps=1, max_cost_cny=1.0, save_debug_frames=True),
        capturer=_MockCapturer([frame_marker]),
        primitives=prim,
        combat_runner=_FastCombat(),
        navigator=_MockNav(),
        brain_client=brain,
        log_dir=tmp_path / "hunt_log",
    )
    report = task.run()
    assert report.camps_cleared == 1
    assert report.chests_opened == 1
    assert report.oculus_alerts == 1
    assert report.nav_runs == 1
    assert report.combat_runs == 1
    assert report.vlm_calls == 4
    assert safety.get_held_state() == (set(), set())
    trace_lines = [json.loads(l) for l in (report.log_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(trace_lines) == 4


def test_material_route_task_offline_and_vlm_escort(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    roi = cfg.game.minimap_roi
    _, _, prim = _make_dry_primitives()
    route = MaterialRoute(
        name="qx",
        material="清心",
        description="",
        teleport_hint="庆云顶",
        waypoints=[
            RouteWaypoint(action="move_forward", seconds=0.9),
            RouteWaypoint(action="collect", seconds=0.4, note="崖边"),
        ],
    )
    static_frame = _embed_minimap_in_frame(_draw_synthetic_minimap(heading_deg=0.0, textured=True), roi)

    class _FastCombat:
        def run_loop(self, profile_name: str, duration_sec: float = 12.0):
            return CombatRunResult(profile_name=profile_name, elapsed_sec=0.1, cycles_completed=1, steps_executed=3)

    # 1. Offline pure-local mode (0 tokens)
    replayer_off = RouteReplayer(_MockCapturer([static_frame]), prim, cfg.game, cfg.navigation)
    task_off = MaterialRouteTask(
        app_config=cfg,
        route=route,
        capturer=_MockCapturer([static_frame]),
        primitives=prim,
        combat_runner=_FastCombat(),
        replayer=replayer_off,
        brain_client=None,
        log_dir=tmp_path / "route_off",
    )
    rep_off = task_off.run()
    assert rep_off.waypoints_completed == 2
    assert rep_off.vlm_calls == 0
    assert rep_off.total_cost_cny == 0.0

    # 2. VLM-escorted mode (unstuck + collect spotter)
    brain = _MockBrain(
        [
            ParsedToolCall("turn_camera", {"dx_deg": 45.0}),
            ParsedToolCall("wait_and_observe", {"seconds": 0.1}),
        ],
        cost_per_call=0.001,
    )
    replayer_ai = RouteReplayer(_MockCapturer([static_frame]), prim, cfg.game, cfg.navigation)
    task_ai = MaterialRouteTask(
        app_config=cfg,
        route=route,
        capturer=_MockCapturer([static_frame]),
        primitives=prim,
        combat_runner=_FastCombat(),
        replayer=replayer_ai,
        brain_client=brain,
        max_cost_cny=1.0,
        log_dir=tmp_path / "route_ai",
    )
    rep_ai = task_ai.run()
    assert rep_ai.waypoints_completed == 2
    assert rep_ai.unstuck_calls == 1
    assert rep_ai.vlm_calls == 2
    assert rep_ai.total_cost_cny == pytest.approx(0.002)
