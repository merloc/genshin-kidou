"""Unit tests for Milestone 2: combat cerebellum and automated domain farming loop."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from src.brain.client import BrainDecision
from src.brain.cost import CostTracker
from src.brain.tools import DOMAIN_FARM_TOOLS, ParsedToolCall
from src.capture.screen import CapturedFrame, WindowRect
from src.combat import (
    CombatRunner,
    list_combat_profiles,
    load_combat_profile,
)
from src.config import ControlConfig, DomainFarmConfig, load_config
from src.control.primitives import ActionPrimitives
from src.control.safety import EmergencyStopTriggered, SafetyGuard
from src.control.win_input import WinInputDriver
from src.tasks import DomainFarmTask, frames_are_similar, has_enemy_hp_hint, is_loading_screen


def _make_frame(color_bgr: tuple[int, int, int] = (40, 80, 120), noise: bool = True) -> CapturedFrame:
    arr = np.full((720, 1280, 3), color_bgr, dtype=np.uint8)
    if noise:
        # Ensure frame is not falsely flagged as solid loading screen
        arr[100:300, 100:600] = (200, 150, 90)
        arr[350:500, 600:900] = (60, 190, 110)
    rect = WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)
    return CapturedFrame(raw_bgr=arr, target_bgr=arr, window_rect=rect, timestamp=time.time(), backend_used="mock")


class _MockCapturer:
    def __init__(self, frames: list[CapturedFrame]) -> None:
        self._frames = list(frames)
        self._idx = 0

    def capture_game(self, fallback_fullscreen: bool = False) -> CapturedFrame:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame


class _MockBrain:
    def __init__(self, scripted_calls: list[ParsedToolCall], cost_per_call: float = 0.001) -> None:
        self._calls = list(scripted_calls)
        self._idx = 0
        self.cost_tracker = CostTracker(price_per_1m_input_cny=1.0, price_per_1m_output_cny=4.0)
        self.instructions_seen: list[str] = []
        self._cost_per_call = cost_per_call

    def decide_from_frame(self, frame_bgr, user_instruction, system_prompt, tools, jpeg_quality=82):
        self.instructions_seen.append(user_instruction)
        tc = self._calls[min(self._idx, len(self._calls) - 1)]
        self._idx += 1
        # Record ~1000 input + 0 output if cost_per_call == 0.001
        in_tokens = int(round(self._cost_per_call * 1_000_000))
        rec = self.cost_tracker.record(prompt_tokens=in_tokens, completion_tokens=0, latency_sec=0.5)
        return BrainDecision(
            backend_name="mock",
            model="mock-vlm",
            content=f"mock step {self._idx}",
            tool_calls=[tc],
            prompt_tokens=rec.prompt_tokens,
            completion_tokens=rec.completion_tokens,
            latency_sec=rec.latency_sec,
            estimated_cost_cny=rec.cost_cny,
            image_bytes=1024,
        )


def _make_dry_runner(profiles_dir: Path) -> tuple[SafetyGuard, WinInputDriver, ActionPrimitives, CombatRunner]:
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
    runner = CombatRunner(driver=driver, primitives=primitives, profiles_dir=profiles_dir)
    return safety, driver, primitives, runner


def test_combat_profiles_load_all() -> None:
    cfg = load_config("config.yaml")
    profiles = list_combat_profiles(cfg.combat_profiles_path)
    names = {p.name for p in profiles}
    assert {"default", "nahida_hyperbloom", "neuvillette_hyper"}.issubset(names)

    nahida = load_combat_profile("nahida_hyperbloom", cfg.combat_profiles_path)
    assert len(nahida.slots) == 4
    assert any(s.action == "skill_hold" and s.spin_deg > 0 for s in nahida.rotation)
    assert any(t["function"]["name"] == "run_combat" for t in DOMAIN_FARM_TOOLS)
    assert any(t["function"]["name"] == "complete_run_and_click" for t in DOMAIN_FARM_TOOLS)


def test_combat_runner_dry_run_and_spin() -> None:
    cfg = load_config("config.yaml")
    safety, driver, _, runner = _make_dry_runner(cfg.combat_profiles_path)

    res_nahida = runner.run_loop("nahida_hyperbloom", duration_sec=2.0)
    assert res_nahida.steps_executed >= 2
    assert "key_down:e" in driver.action_log
    assert "key_up:e" in driver.action_log
    assert any(entry.startswith("move_rel:") for entry in driver.action_log)
    assert safety.get_held_state() == (set(), set())

    driver.action_log.clear()
    res_neuvi = runner.run_loop("neuvillette_hyper", duration_sec=5.5)
    assert res_neuvi.steps_executed >= 10
    assert "mouse_down:left" in driver.action_log
    assert "mouse_up:left" in driver.action_log
    assert safety.get_held_state() == (set(), set())


def test_combat_runner_emergency_stop_releases_charge_and_skill(tmp_path: Path) -> None:
    # 1. Mid skill_hold stop
    skill_yaml = tmp_path / "hold_only.yaml"
    skill_yaml.write_text(
        "name: hold_only\nrotation:\n  - { action: skill_hold, duration: 5.0, spin_deg: 180 }\n",
        encoding="utf-8",
    )
    safety, driver, _, runner = _make_dry_runner(tmp_path)
    threading.Timer(0.08, safety.trigger, args=("stop skill_hold",)).start()
    t0 = time.perf_counter()
    with pytest.raises(EmergencyStopTriggered):
        runner.run_loop("hold_only", duration_sec=5.0)
    assert time.perf_counter() - t0 < 0.6
    assert "key_up:e" in driver.action_log
    assert safety.get_held_state() == (set(), set())

    # 2. Mid charge stop
    charge_yaml = tmp_path / "charge_only.yaml"
    charge_yaml.write_text(
        "name: charge_only\nrotation:\n  - { action: charge, duration: 5.0, spin_deg: 360 }\n",
        encoding="utf-8",
    )
    safety2, driver2, _, runner2 = _make_dry_runner(tmp_path)
    threading.Timer(0.08, safety2.trigger, args=("stop charge",)).start()
    t1 = time.perf_counter()
    with pytest.raises(EmergencyStopTriggered):
        runner2.run_loop("charge_only", duration_sec=5.0)
    assert time.perf_counter() - t1 < 0.6
    assert "mouse_up:left" in driver2.action_log
    assert safety2.get_held_state() == (set(), set())


def test_combat_runner_early_stop_callback() -> None:
    cfg = load_config("config.yaml")
    _, _, _, runner = _make_dry_runner(cfg.combat_profiles_path)
    checks = {"n": 0}

    def _should_stop() -> bool:
        checks["n"] += 1
        return checks["n"] >= 3

    res = runner.run_loop("default", duration_sec=10.0, should_stop=_should_stop)
    assert res.stopped_early_reason == "should_stop"
    assert res.elapsed_sec < 2.0


def test_domain_detectors() -> None:
    white = np.full((720, 1280, 3), 252, dtype=np.uint8)
    black = np.full((720, 1280, 3), 3, dtype=np.uint8)
    normal = _make_frame().target_bgr
    different = _make_frame((180, 40, 20), noise=False).target_bgr

    assert is_loading_screen(white) is True
    assert is_loading_screen(black) is True
    assert is_loading_screen(normal) is False

    assert frames_are_similar(normal, normal.copy()) is True
    assert frames_are_similar(normal, different) is False

    # Plain blue frame has no enemy HP bar hint; synthetic bright red strip triggers hint
    blue = np.full((720, 1280, 3), (200, 100, 50), dtype=np.uint8)
    assert has_enemy_hp_hint(blue) is False
    blue[220:232, 500:760] = (10, 10, 240)  # BGR pure red
    assert has_enemy_hp_hint(blue) is True


def test_domain_farm_end_to_end_two_runs(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    safety, _, primitives, _ = _make_dry_runner(cfg.combat_profiles_path)

    class _FastCombat:
        def run_loop(self, profile_name: str, duration_sec: float = 12.0):
            from src.combat import CombatRunResult

            return CombatRunResult(
                profile_name=profile_name, elapsed_sec=0.1, cycles_completed=1, steps_executed=6
            )

    white_loading = _make_frame((253, 253, 253), noise=False)
    normal = _make_frame()
    capturer = _MockCapturer([normal, white_loading, normal, normal, normal, normal, normal, normal, normal, normal, normal])
    brain = _MockBrain(
        [
            ParsedToolCall("move_forward", {"seconds": 0.1, "sprint": True, "spam_f": True}),
            ParsedToolCall("run_combat", {"duration_sec": 10.0}),
            ParsedToolCall("move_forward", {"seconds": 0.1, "sprint": True, "spam_f": True}),
            ParsedToolCall("click_ui", {"x": 420, "y": 680}),
            ParsedToolCall("complete_run_and_click", {"next_action": "retry", "x": 640, "y": 890, "resin_used": "condensed"}),
            ParsedToolCall("move_forward", {"seconds": 0.1, "sprint": True, "spam_f": True}),
            ParsedToolCall("run_combat", {"duration_sec": 10.0}),
            ParsedToolCall("click_ui", {"x": 420, "y": 680}),
            ParsedToolCall("complete_run_and_click", {"next_action": "exit", "x": 360, "y": 890, "resin_used": "condensed"}),
        ],
        cost_per_call=0.001,
    )
    farm_cfg = DomainFarmConfig(
        target_runs=2,
        resin_preference="condensed_first",
        max_steps_per_run=10,
        max_total_steps=30,
        max_cost_cny=1.0,
        save_debug_frames=True,
    )
    task = DomainFarmTask(
        app_config=cfg,
        farm_config=farm_cfg,
        capturer=capturer,
        primitives=primitives,
        combat_runner=_FastCombat(),
        brain_client=brain,
        loading_wait_sec=0.01,
        log_dir=tmp_path / "run_log",
    )
    report = task.run()
    assert report.runs_completed == 2
    assert report.skipped_loading_frames == 1
    assert report.combat_runs == 2
    assert report.combat_total_sec == pytest.approx(20.0)
    assert report.vlm_calls == 9
    assert report.total_cost_cny == pytest.approx(0.009)
    assert safety.get_held_state() == (set(), set())

    trace_file = report.log_dir / "trace.jsonl"
    assert trace_file.exists()
    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 9


def test_domain_farm_budget_circuit_breaker(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    _, _, primitives, runner = _make_dry_runner(cfg.combat_profiles_path)
    capturer = _MockCapturer([_make_frame()])
    brain = _MockBrain([ParsedToolCall("wait_and_observe", {"seconds": 0.1})], cost_per_call=0.001)

    task = DomainFarmTask(
        app_config=cfg,
        farm_config=DomainFarmConfig(target_runs=4, max_cost_cny=0.002, save_debug_frames=False),
        capturer=capturer,
        primitives=primitives,
        combat_runner=runner,
        brain_client=brain,
        log_dir=tmp_path / "budget_log",
    )
    report = task.run()
    assert report.vlm_calls == 2
    assert "预算熔断" in report.stop_reason


def test_domain_farm_out_of_resin_finish_task(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    _, _, primitives, runner = _make_dry_runner(cfg.combat_profiles_path)
    capturer = _MockCapturer([_make_frame()])
    brain = _MockBrain([ParsedToolCall("finish_task", {"reason": "体力/树脂不足"})], cost_per_call=0.001)

    task = DomainFarmTask(
        app_config=cfg,
        farm_config=DomainFarmConfig(target_runs=4, save_debug_frames=False),
        capturer=capturer,
        primitives=primitives,
        combat_runner=runner,
        brain_client=brain,
        log_dir=tmp_path / "resin_log",
    )
    report = task.run()
    assert report.runs_completed == 0
    assert report.stop_reason == "体力/树脂不足"


def test_domain_farm_emergency_stop(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    safety, _, primitives, runner = _make_dry_runner(cfg.combat_profiles_path)
    capturer = _MockCapturer([_make_frame()])
    brain = _MockBrain([ParsedToolCall("move_forward", {"seconds": 0.1})], cost_per_call=0.001)
    safety.trigger("user pressed F12")

    task = DomainFarmTask(
        app_config=cfg,
        farm_config=DomainFarmConfig(target_runs=4, save_debug_frames=False),
        capturer=capturer,
        primitives=primitives,
        combat_runner=runner,
        brain_client=brain,
        log_dir=tmp_path / "stop_log",
    )
    report = task.run()
    assert report.vlm_calls == 0
    assert "F12" in report.stop_reason
    assert safety.get_held_state() == (set(), set())
