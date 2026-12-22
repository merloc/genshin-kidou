"""Unit tests for Milestone 1 foundation modules."""

from __future__ import annotations

import ctypes
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from src.brain.cost import CostTracker
from src.brain.tools import MILESTONE1_TOOLS, parse_tool_calls_from_message
from src.capture.screen import WindowRect, crop_minimap, draw_coord_grid, encode_jpeg_base64
from src.config import ControlConfig, load_config
from src.control.primitives import ActionPrimitives
from src.control.safety import EmergencyStopTriggered, SafetyGuard
from src.control.win_input import INPUT, SCAN_CODES, WinInputDriver


def test_load_config_and_backend_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOLCENGINE_API_KEY", "test-volc-key")
    monkeypatch.setenv("KIDOU_MODEL_OVERRIDE", "ep-test-12345")
    cfg = load_config("config.yaml")

    volc = cfg.get_backend("volcengine")
    assert volc.resolve_api_key() == "test-volc-key"
    assert volc.resolve_model() == "ep-test-12345"

    ollama = cfg.get_backend("ollama")
    assert ollama.resolve_api_key() == "ollama"
    assert ollama.price_per_1m_input_cny == 0.0


def test_window_rect_norm_to_screen() -> None:
    rect = WindowRect(hwnd=1, title="原神", left=100, top=50, width=1280, height=720)
    assert rect.norm_to_screen(0, 0) == (100, 50)
    assert rect.norm_to_screen(1000, 1000) == (1379, 769)
    assert rect.norm_to_screen(500, 500) == (740, 410)
    # Out-of-range coordinates clamp safely
    assert rect.norm_to_screen(-50, 1500) == (100, 769)


def test_capture_helpers_minimap_grid_and_jpeg() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    mm = crop_minimap(frame, (0.025, 0.020, 0.155, 0.250))
    assert mm.shape[1] == round(0.155 * 1280) - round(0.025 * 1280)
    assert mm.shape[0] == round(0.250 * 720) - round(0.020 * 720)

    grid = draw_coord_grid(frame, minimap_roi=(0.025, 0.020, 0.155, 0.250))
    assert grid.shape == frame.shape
    assert int(grid.sum()) > 0

    b64, size = encode_jpeg_base64(frame, quality=80)
    assert len(b64) > 50 and size > 0


def test_win32_input_struct_size_and_scancodes() -> None:
    # Critical Windows x64 ABI check: INPUT struct MUST be 40 bytes on 64-bit Windows
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(INPUT) == 40
    for key in ("w", "a", "s", "d", "f", "e", "q", "m", "f1", "f12", "shift", "space", "1", "4"):
        assert key in SCAN_CODES


def test_safety_guard_emergency_stop_releases_all_keys() -> None:
    safety = SafetyGuard(stop_key="f12")
    driver = WinInputDriver(safety=safety, dry_run=True)

    driver.key_down("w")
    driver.mouse_down("left")
    keys, mouse = safety.get_held_state()
    assert keys == {"w"} and mouse == {"left"}

    # Trigger emergency stop -> must automatically send key_up & mouse_up
    safety.trigger("test stop")
    keys_after, mouse_after = safety.get_held_state()
    assert keys_after == set() and mouse_after == set()
    assert "key_up:w" in driver.action_log
    assert "mouse_up:left" in driver.action_log

    with pytest.raises(EmergencyStopTriggered):
        driver.press_key("f")


def test_primitives_interruptible_move_forward() -> None:
    safety = SafetyGuard(stop_key="f12")
    driver = WinInputDriver(safety=safety, dry_run=True)
    rect = WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)
    prim = ActionPrimitives(
        driver=driver,
        control_config=ControlConfig(
            click_jitter_px=0,
            action_delay_ms_min=1,
            action_delay_ms_max=2,
            mouse_sensitivity_scale=10.0,
        ),
        window_rect_provider=lambda: rect,
    )

    msg = prim.click_ui(500, 500)
    assert "500, 500" in msg
    assert "move_abs:640,360" in driver.action_log

    turn_msg = prim.turn_camera(45.0, -5.0)
    assert "450px" in turn_msg
    assert "move_rel:450,-50" in driver.action_log

    # Trigger emergency stop 80ms into a 5s walk -> must abort quickly and release 'w'
    timer = threading.Timer(0.08, safety.trigger, args=("mid-walk stop",))
    timer.start()
    t0 = time.perf_counter()
    with pytest.raises(EmergencyStopTriggered):
        prim.move_forward(5.0, sprint=True, spam_f=True)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.6
    assert safety.get_held_state() == (set(), set())


def test_cost_tracker_and_tool_call_parsers() -> None:
    tracker = CostTracker(price_per_1m_input_cny=1.0, price_per_1m_output_cny=4.0)
    rec = tracker.record(prompt_tokens=2000, completion_tokens=250, latency_sec=1.2)
    assert pytest.approx(rec.cost_cny, rel=1e-6) == 0.003
    assert "calls=1" in tracker.summary()

    # Native OpenAI tool_calls format
    native_msg = SimpleNamespace(
        content="发现确认按钮",
        tool_calls=[
            SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(name="click_ui", arguments='{"x": 620, "y": 780}'),
            )
        ],
    )
    calls = parse_tool_calls_from_message(native_msg)
    assert len(calls) == 1
    assert calls[0].name == "click_ui"
    assert calls[0].arguments == {"x": 620, "y": 780}

    # JSON-in-content fallback format (for small local models like qwen3-vl:4b)
    fallback_msg = SimpleNamespace(
        content='当前在秘境入口。\n```json\n{"name": "move_forward", "arguments": {"seconds": 3.0, "spam_f": true}}\n```',
        tool_calls=[],
    )
    fcalls = parse_tool_calls_from_message(fallback_msg)
    assert len(fcalls) == 1
    assert fcalls[0].name == "move_forward"
    assert fcalls[0].arguments["spam_f"] is True
    assert len(MILESTONE1_TOOLS) >= 5
