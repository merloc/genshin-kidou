"""Unit tests for horizontal-contour dead detection, Statue of The Seven finder, minimap corner exclusion, and auto-revive."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.brain.client import BrainDecision
from src.brain.cost import CostTracker
from src.brain.tools import ParsedToolCall
from src.capture.screen import CapturedFrame, WindowRect
from src.combat import CombatRunResult
from src.config import ControlConfig, WorldHuntConfig, load_config
from src.control import ActionPrimitives, SafetyGuard, WinInputDriver
from src.nav.minimap import detect_yellow_tracking_marker
from src.nav.screen_state import count_dead_party_members, find_world_map_statues, get_alive_party_slots
from src.nav.statue_revive import revive_party_at_statue
from src.s1.ocr import PickupOCR
from src.tasks.world_hunt import WorldHuntTask


def _make_rect() -> WindowRect:
    return WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)


def _make_primitives() -> tuple[SafetyGuard, WinInputDriver, ActionPrimitives]:
    safety = SafetyGuard(stop_key="f12")
    driver = WinInputDriver(safety=safety, dry_run=True)
    rect = _make_rect()
    prim = ActionPrimitives(
        driver=driver,
        control_config=ControlConfig(click_jitter_px=0, action_delay_ms_min=1, action_delay_ms_max=2),
        window_rect_provider=lambda: rect,
    )
    return safety, driver, prim


def _make_ow(alive_slots: list[int], with_grass_noise: bool = False, with_hill: bool = False) -> np.ndarray:
    img = np.full((720, 1280, 3), (55, 65, 55), dtype=np.uint8)
    # Active bottom-center HP bar
    img[672:684, 540:740] = (50, 220, 120)
    bands = [(0.265, 0.295), (0.352, 0.382), (0.438, 0.468), (0.524, 0.554)]
    for idx, (y1, y2) in enumerate(bands, start=1):
        top = int(720 * y1) + 6
        if idx in alive_slots:
            # Thin 3px real-style bright lime HP bar (BGR matching HSV H~45, S~180, V~210)
            img[top : top + 3, int(1280 * 0.875) : int(1280 * 0.912)] = (60, 210, 110)
        elif with_grass_noise:
            # Scattered grass blades inside dead slot band
            for dx in (0, 8, 16, 24, 32, 40):
                img[top : top + 4, int(1280 * 0.875) + dx : int(1280 * 0.875) + dx + 3] = (60, 210, 110)
        elif with_hill:
            # Solid 18px green bush/hill filling the band vertically
            img[int(720 * y1) : int(720 * y1) + 18, int(1280 * 0.875) : int(1280 * 0.912)] = (60, 210, 110)
    return img


def _make_map_with_statue(statue_xy: tuple[int, int] = (640, 360)) -> np.ndarray:
    img = np.full((720, 1280, 3), (75, 110, 80), dtype=np.uint8)
    # 3 small regular blue waypoints so classify_hunt_screen == "world_map"
    for wx, wy in ((420, 320), (880, 260), (760, 520)):
        cv2.circle(img, (wx, wy), 10, (245, 245, 245), -1)
        cv2.circle(img, (wx, wy), 5, (235, 185, 35), -1)
    # Saturated cyan player arrow (must be rejected by median S <= 165)
    arrow = np.array([(520, 420), (542, 434), (526, 444), (518, 456)], dtype=np.int32)
    cv2.fillPoly(img, [arrow], (255, 225, 10))
    # Statue of The Seven icon: white outer pin rim + sky-cyan disc (HSV H~96, S~98, V~210)
    sx, sy = statue_xy
    cv2.circle(img, (sx, sy), 14, (240, 242, 245), -1)
    cv2.circle(img, (sx, sy), 10, (215, 188, 125), -1)
    return img


def _make_popup() -> np.ndarray:
    img = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
    img[250:615, 970:1245] = (230, 238, 244)
    img[650:690, 995:1230] = (95, 88, 78)
    return img


def _make_loading() -> np.ndarray:
    return np.full((720, 1280, 3), (245, 245, 245), dtype=np.uint8)


class _SeqCapturer:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = list(frames)
        self.rect = _make_rect()
        self.idx = 0

    def capture_game(self, fallback_fullscreen: bool = False) -> CapturedFrame:
        img = self.frames[min(self.idx, len(self.frames) - 1)]
        self.idx += 1
        return CapturedFrame(raw_bgr=img, target_bgr=img, window_rect=self.rect, timestamp=0.0, backend_used="mock")


def test_dead_party_detection_rejects_grass_and_hill() -> None:
    assert count_dead_party_members(_make_ow([1, 2, 3])) == 0
    assert count_dead_party_members(_make_ow([1, 3])) == 1
    assert count_dead_party_members(_make_ow([1, 3], with_grass_noise=True)) == 1
    assert count_dead_party_members(_make_ow([1, 3], with_hill=True)) == 1
    assert count_dead_party_members(_make_ow([1], with_grass_noise=True)) == 2
    assert get_alive_party_slots(_make_ow([1, 3], with_grass_noise=True)) == [1, 3]


def test_find_world_map_statues_filters_player_arrow_and_waypoints() -> None:
    frame = _make_map_with_statue((640, 360))
    statues = find_world_map_statues(frame)
    assert len(statues) == 1
    nx, ny = statues[0]
    assert 485 <= nx <= 515
    assert 485 <= ny <= 515


def test_minimap_ignores_paimon_corner_and_prefers_navy_badge() -> None:
    mm = np.full((166, 166, 3), (85, 115, 95), dtype=np.uint8)
    # Bright golden Paimon crown artifact in top-left corner (must be excluded)
    cv2.circle(mm, (22, 28), 14, (20, 220, 255), -1)
    # Real dark-navy circular monster badge at west rim (~280 deg)
    cv2.circle(mm, (22, 68), 11, (240, 240, 240), -1)
    cv2.circle(mm, (22, 68), 9, (65, 38, 32), -1)

    det = detect_yellow_tracking_marker(mm)
    assert det is not None
    assert 268.0 <= det.angle_deg <= 295.0


def test_revive_party_at_statue_end_to_end() -> None:
    _, driver, prim = _make_primitives()
    cap = _SeqCapturer(
        [
            _make_ow([1, 3]),            # initial dead=1 overworld
            _make_map_with_statue(),     # map opened
            _make_popup(),               # after clicking statue
            _make_loading(),             # teleport loading
            _make_ow([1, 2, 3]),         # landed at statue
            _make_ow([1, 2, 3]),         # post-heal verify dead=0
        ]
    )
    ocr = PickupOCR(enabled=True, ocr_fn=lambda _crop: ["七天神像-岩"])
    res = revive_party_at_statue(cap, prim, ocr=ocr)
    assert res.success is True
    assert res.already_alive is False
    assert res.dead_before == 1
    assert res.dead_after == 0
    assert res.ocr_confirmed is True
    assert any(a == "key_down:m" for a in driver.action_log)


def test_world_hunt_auto_revives_instead_of_aborting(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    _, _, prim = _make_primitives()

    # Overworld with 1 dead -> auto-revive (dead -> map -> popup -> loading -> healed ow)
    # Then proceed to clear 1 camp via handbook fast-path or VLM fallback.
    dead_ow = _make_ow([1, 3])
    alive_ow = _make_ow([1, 2, 3])
    cv2.circle(alive_ow, (55, 86), 11, (240, 240, 240), -1)
    cv2.circle(alive_ow, (55, 86), 9, (65, 38, 32), -1)

    cap = _SeqCapturer(
        [
            dead_ow,                 # initial check triggers auto-revive
            dead_ow,                 # revive_party_at_statue initial capture
            _make_map_with_statue(), # map opened
            _make_popup(),           # popup confirmed
            _make_loading(),         # teleport loading
            alive_ow,                # landed
            alive_ow,                # verify dead=0
            alive_ow,                # next hunt step: overworld with marker
        ]
    )

    class _FakeNav:
        def follow_tracking_marker(self, max_seconds=18.0, sprint=True, stop_on_enemy=True, initial_dead_count=0):
            from src.nav.tracker import TrackingResult

            return TrackingResult(
                status="arrived",
                elapsed_sec=0.1,
                steps_taken=1,
                last_marker_dist=0.2,
                oculus_detected=False,
                enemy_detected=True,
                note="ok",
            )

    class _FakeCombat:
        def run_loop(self, profile_name: str, duration_sec: float = 12.0):
            return CombatRunResult(profile_name=profile_name, elapsed_sec=0.1, cycles_completed=1, steps_executed=4)

    class _FakeBrain:
        def __init__(self) -> None:
            self.cost_tracker = CostTracker(0.0, 0.0)

        def decide_from_frame(self, **kwargs):
            return BrainDecision(
                backend_name="ollama",
                model="qwen3-vl:4b",
                content="ok",
                tool_calls=[ParsedToolCall(name="finish_task", arguments={"reason": "revived"})],
                prompt_tokens=10,
                completion_tokens=5,
                latency_sec=0.1,
                estimated_cost_cny=0.0,
                image_bytes=100,
            )

    task = WorldHuntTask(
        app_config=cfg,
        hunt_config=WorldHuntConfig(target_monster="深渊法师", target_camps=1, max_steps_per_camp=8, max_total_steps=10, save_debug_frames=False),
        capturer=cap,
        primitives=prim,
        combat_runner=_FakeCombat(),
        navigator=_FakeNav(),
        brain_client=_FakeBrain(),
        auto_revive=True,
        log_dir=tmp_path / "hunt_revive",
    )
    # Inject deterministic OCR for the statue popup check
    task._ocr = PickupOCR(enabled=True, ocr_fn=lambda _crop: ["七天神像"])
    report = task.run()
    assert report.total_steps >= 2
    assert "安全保护触发" not in report.stop_reason
    trace = (report.log_dir / "trace.jsonl").read_text(encoding="utf-8")
    assert "fast_auto_revive_statue" in trace
