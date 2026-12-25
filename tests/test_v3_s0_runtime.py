"""Unit tests for v3.0 M5: RuntimeBus, dwExtraInfo preemption, ServoController, CombatStepper, EventFlywheelRecorder, and revive modal guard."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import FlywheelConfig, S0Config, load_config
from src.control.safety import SafetyGuard
from src.control.win_input import KIDOU_INJECT_MAGIC, WinInputDriver
from src.nav.screen_state import detect_revive_modal, get_alive_party_slots
from src.runtime.bus import RuntimeBus
from src.runtime.calibration import MouseCalibrator, save_yaw_gain_to_local_config
from src.runtime.engine import AgentRuntime
from src.runtime.types import MotionIntent, Subgoal, WorldState
from src.s0.capture_thread import CaptureThread, make_synthetic_captured_frame
from src.s0.combat_stepper import CombatStepper
from src.s0.event_recorder import EventFlywheelRecorder
from src.s0.preemption import HumanOverrideHook
from src.s0.servo import ServoController


def test_win_input_stamps_magic_extra_info() -> None:
    captured = []
    safety = SafetyGuard()
    driver = WinInputDriver(safety=safety, dry_run=False)
    driver._send_input = lambda inp: captured.append(inp)  # type: ignore[method-assign]

    driver.key_down("w")
    driver.key_up("w", bypass_stop_check=True)
    driver.mouse_down("left")
    driver.mouse_up("left", bypass_stop_check=True)
    driver.move_mouse_rel(10, -4, steps=1, step_delay=0.0)
    driver.scroll(-120)

    assert len(captured) == 6
    assert captured[0].ki.dwExtraInfo == KIDOU_INJECT_MAGIC
    assert captured[1].ki.dwExtraInfo == KIDOU_INJECT_MAGIC
    assert captured[2].mi.dwExtraInfo == KIDOU_INJECT_MAGIC
    assert captured[3].mi.dwExtraInfo == KIDOU_INJECT_MAGIC
    assert captured[4].mi.dwExtraInfo == KIDOU_INJECT_MAGIC
    assert captured[5].mi.dwExtraInfo == KIDOU_INJECT_MAGIC


def test_runtime_bus_epoch_drops_stale_intents() -> None:
    bus = RuntimeBus(frame_buf_size=4)
    now = time.monotonic()
    ep1 = bus.epoch_id
    assert bus.publish_intent(MotionIntent(epoch_id=ep1, base_frame_ts=now, source="s2", move_y=1.0))

    ep2 = bus.bump_epoch("human_override:mouse_move(30,0)")
    assert ep2 == ep1 + 1
    assert bus.preempt_count == 1
    assert bus.consume_active_intent(now) is None

    # Stale intent from ep1 MUST be rejected
    assert not bus.publish_intent(MotionIntent(epoch_id=ep1, base_frame_ts=now, source="s2", move_y=1.0))
    assert bus.dropped_stale_count == 1

    # Fresh intent from ep2 accepted, then expires after TTL
    assert bus.publish_intent(MotionIntent(epoch_id=ep2, base_frame_ts=now, source="s1", ttl_sec=0.3, move_y=1.0))
    assert bus.consume_active_intent(now + 0.1) is not None
    assert bus.consume_active_intent(now + 0.5) is None


def test_human_override_filters_magic_and_preempts_physical() -> None:
    bus = RuntimeBus()
    safety = SafetyGuard()
    events = []
    preempt_reasons = []
    safety.register_preempt_callback(preempt_reasons.append)

    hook = HumanOverrideHook(
        bus=bus,
        safety=safety,
        mouse_preempt_px=18,
        cooldown_sec=1.5,
        on_override=lambda trig, meta: events.append((trig, meta)),
    )

    # AI-injected event MUST be ignored
    assert not hook.process_raw_event("mouse_move", KIDOU_INJECT_MAGIC, dx=100, dy=100, now_mono=10.0)
    assert not hook.process_raw_event("key", KIDOU_INJECT_MAGIC, key_name="w", now_mono=10.0)
    # Small physical jitter below deadzone ignored
    assert not hook.process_raw_event("mouse_move", 0, dx=5, dy=3, now_mono=10.0)
    # Emergency stop key handled by SafetyGuard, not override hook
    assert not hook.process_raw_event("key", 0, key_name="f12", now_mono=10.0)
    assert bus.epoch_id == 1

    # Real physical mouse move >= 18px triggers preemption
    assert hook.process_raw_event("mouse_move", 0, dx=24, dy=0, now_mono=10.5)
    assert bus.epoch_id == 2
    assert hook.is_in_cooldown(11.0)
    assert not hook.is_in_cooldown(12.2)
    assert len(preempt_reasons) == 1
    assert events and events[0][0] == "HUMAN_OVERRIDE"


def test_servo_controller_smoothing_ttl_and_click_mutex() -> None:
    bus = RuntimeBus()
    safety = SafetyGuard()
    driver = WinInputDriver(safety=safety, dry_run=True)
    cfg = S0Config(yaw_gain_px_per_deg=8.0, max_yaw_rate_dps=120.0, yaw_smoothing_alpha=0.5)
    servo = ServoController(bus=bus, driver=driver, s0_config=cfg, hz=60)

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    cap = make_synthetic_captured_frame(frame)
    from src.runtime.types import FramePacket

    bus.push_frame(FramePacket(frame_id=1, ts_mono=10.0, bgr=frame, window_rect=cap.window_rect))

    # Active move + yaw intent
    bus.publish_intent(
        MotionIntent(
            epoch_id=bus.epoch_id,
            base_frame_ts=10.0,
            source="s1",
            ttl_sec=0.5,
            move_y=1.0,
            sprint=True,
            yaw_rate_dps=200.0,  # clamped to 120.0
        )
    )
    assert servo.tick(now_mono=10.05)
    assert "key_down:w" in driver.action_log
    assert "key_down:shift" in driver.action_log
    assert any(a.startswith("move_rel:") for a in driver.action_log)

    # Expired intent immediately releases movement keys
    assert not servo.tick(now_mono=10.80)
    assert "key_up:w" in driver.action_log
    assert "key_up:shift" in driver.action_log

    # Click mutex suspends relative yaw for >=2 ticks
    driver.action_log.clear()
    bus.publish_intent(
        MotionIntent(
            epoch_id=bus.epoch_id,
            base_frame_ts=11.0,
            source="s2",
            ttl_sec=1.0,
            yaw_rate_dps=100.0,
            click_norm_xy=(500, 500),
        )
    )
    assert servo.tick(now_mono=11.01)
    assert any(a.startswith("move_abs:") for a in driver.action_log)
    assert not any(a.startswith("move_rel:") for a in driver.action_log)
    assert servo.tick(now_mono=11.03)
    assert not any(a.startswith("move_rel:") for a in driver.action_log)


def test_combat_stepper_skips_dead_slots_and_stops_on_revive_modal() -> None:
    profiles_dir = Path(__file__).resolve().parent.parent / "src" / "combat" / "profiles"
    stepper = CombatStepper(profiles_dir=profiles_dir, profile_name="default")

    # Slot 2 is dead -> must skip switching to 2
    ws = WorldState(ts_mono=1.0, epoch_id=1, alive_party_slots=(1, 3, 4), party_dead_count=1)
    tapped = []
    for _ in range(12):
        intent = stepper.step(dt_sec=1.0, world_state=ws, epoch_id=1, now_mono=1.0)
        if intent and intent.tap_keys:
            tapped.extend(intent.tap_keys)
    assert "2" not in tapped
    assert stepper.skipped_dead_switches >= 1

    # Revive modal open -> must immediately tap esc
    ws_revive = WorldState(ts_mono=2.0, epoch_id=1, revive_modal_open=True)
    esc_intent = stepper.step(dt_sec=0.1, world_state=ws_revive, epoch_id=1, now_mono=2.0)
    assert esc_intent is not None and esc_intent.tap_keys == ("esc",)

    # Resume active combat on epoch 1, then bump to epoch 2 -> must reset and emit None once
    ws_ok1 = WorldState(ts_mono=2.5, epoch_id=1, alive_party_slots=(1, 2, 3, 4))
    assert stepper.step(dt_sec=1.0, world_state=ws_ok1, epoch_id=1, now_mono=2.5) is not None
    ws_ok2 = WorldState(ts_mono=3.0, epoch_id=2, alive_party_slots=(1, 2, 3, 4))
    assert stepper.step(dt_sec=1.0, world_state=ws_ok2, epoch_id=2, now_mono=3.0) is None


def test_event_flywheel_recorder_saves_clip_and_respects_cooldown(tmp_path: Path) -> None:
    fw_cfg = FlywheelConfig(enabled=True, output_dir="flywheel", ring_buffer_sec=2.0, clip_cooldown_sec=3.0)
    rec = EventFlywheelRecorder(config=fw_cfg, project_root=tmp_path, sample_fps=5)
    frame = np.full((180, 320, 3), 80, dtype=np.uint8)
    cap = make_synthetic_captured_frame(frame)
    from src.runtime.types import FramePacket

    for i in range(3):
        rec.record_frame(
            FramePacket(frame_id=i, ts_mono=float(i) * 0.3, bgr=frame, window_rect=cap.window_rect)
        )
    rec.record_state(WorldState(ts_mono=0.6, epoch_id=1, stuck_score=0.9))
    rec.record_intent(MotionIntent(epoch_id=1, base_frame_ts=0.6, source="s1", move_y=1.0))

    assert rec.trigger("HUMAN_OVERRIDE", {"reason": "test"}, now_mono=10.0)
    assert not rec.trigger("HUMAN_OVERRIDE", {"reason": "dup"}, now_mono=11.0)
    assert rec.trigger("HUMAN_OVERRIDE", {"reason": "after_cd"}, now_mono=14.0)
    assert rec.clips_saved == 2

    clips = sorted((tmp_path / "flywheel").iterdir())
    assert len(clips) == 2
    meta = json.loads((clips[0] / "metadata.json").read_text(encoding="utf-8"))
    assert meta["trigger"] == "HUMAN_OVERRIDE"
    assert meta["frame_count"] == 3
    assert any(clips[0].glob("frame_*.jpg"))
    assert (clips[0] / "actions.jsonl").exists()


def test_mouse_calibrator_and_local_config_save(tmp_path: Path) -> None:
    heading = {"deg": 0.0}
    true_gain = 8.0

    def _move(dx: int, _dy: int) -> None:
        heading["deg"] = (heading["deg"] + dx / true_gain) % 360.0

    cal = MouseCalibrator(
        capture_minimap=lambda: np.zeros((100, 100, 3), dtype=np.uint8),
        move_mouse_rel=_move,
        sleep_fn=lambda _s: None,
        heading_detector=lambda _img: heading["deg"],
    )
    res = cal.run(test_deltas=(240, -240, 320, -320), settle_sec=0.0)
    assert abs(res.yaw_gain_px_per_deg - true_gain) < 0.05
    assert res.median_abs_err_deg < 0.1

    saved = save_yaw_gain_to_local_config(tmp_path, res.yaw_gain_px_per_deg)
    assert saved.exists()
    text = saved.read_text(encoding="utf-8")
    assert "yaw_gain_px_per_deg" in text


def test_mouse_calibrator_fov_cone_handles_statue_overlap() -> None:
    """Synthetic minimap with bright cyan Statue blob at center + rotating 90-degree FOV cone."""
    state = {"deg": 120.0}
    true_gain = 8.0

    def _render() -> np.ndarray:
        h, w = 166, 166
        mm = np.full((h, w, 3), (70, 120, 95), dtype=np.uint8)
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
        yy, xx = np.mgrid[:h, :w]
        r = np.hypot(xx - cx, yy - cy)
        ang = (np.degrees(np.arctan2(xx - cx, -(yy - cy))) + 360.0) % 360.0
        diff = ((ang - state["deg"] + 180.0) % 360.0) - 180.0
        cone = (np.abs(diff) <= 45.0) & (r <= 72.0)
        mm[cone] = np.clip(mm[cone].astype(np.int32) + 55, 0, 255).astype(np.uint8)
        # Bright static cyan Statue icon at center (would break cyan arrow detector!)
        cv2.circle(mm, (int(cx), int(cy)), 18, (255, 220, 20), -1)
        return mm

    def _move(dx: int, _dy: int) -> None:
        state["deg"] = (state["deg"] + dx / true_gain) % 360.0

    cal = MouseCalibrator(
        capture_minimap=_render,
        move_mouse_rel=_move,
        sleep_fn=lambda _s: None,
    )
    res = cal.run(test_deltas=(700, 700, 700, 700), settle_sec=0.0)
    assert abs(res.yaw_gain_px_per_deg - true_gain) < 0.5
    assert res.median_abs_err_deg < 2.0


def test_revive_modal_and_alive_party_slots() -> None:
    # Synthetic dimmed revive modal
    modal = np.full((720, 1280, 3), 25, dtype=np.uint8)
    cv2.rectangle(modal, (380, 200), (900, 520), (85, 78, 72), -1)
    cv2.rectangle(modal, (440, 455), (600, 495), (235, 230, 220), -1)
    cv2.rectangle(modal, (680, 455), (840, 495), (235, 230, 220), -1)
    assert detect_revive_modal(modal)

    # Normal bright overworld frame is NOT a revive modal
    bright = np.full((720, 1280, 3), 160, dtype=np.uint8)
    assert not detect_revive_modal(bright)

    # Overworld frame with bottom HP bar + only 1 right-side green mini HP bar (slots 2 & 3 dead/missing)
    ow = np.full((720, 1280, 3), 60, dtype=np.uint8)
    # Bottom-center active HP bar (bright green in HSV: BGR ~(40, 210, 80))
    ow[int(720 * 0.935) : int(720 * 0.950), int(1280 * 0.44) : int(1280 * 0.56)] = (40, 220, 80)
    # Right-side slot 1 alive only
    ow[int(720 * 0.270) : int(720 * 0.286), int(1280 * 0.875) : int(1280 * 0.912)] = (40, 220, 80)
    alive = get_alive_party_slots(ow)
    assert alive == [1]


def test_agent_runtime_lifecycle_and_config_v3_fields() -> None:
    cfg = load_config()
    assert cfg.s2.primary_verify_backend == "ollama"
    assert cfg.s1.vram_min_free_gb == 1.5
    assert cfg.flywheel.enabled is True

    bus = RuntimeBus()
    safety = SafetyGuard()
    driver = WinInputDriver(safety=safety, dry_run=True)
    frame = np.full((180, 320, 3), 100, dtype=np.uint8)
    cap_thread = CaptureThread(
        bus=bus,
        game_config=cfg.game,
        fps=30,
        frame_provider=lambda: make_synthetic_captured_frame(frame),
    )
    servo = ServoController(bus=bus, driver=driver, s0_config=cfg.s0, hz=30)
    rt = AgentRuntime(bus=bus, capture_thread=cap_thread, servo_controller=servo)
    bus.done_reason = "unit_test_done"
    summary = rt.run_until_done(max_duration_sec=1.0, poll_sec=0.05)
    assert summary.stop_reason == "unit_test_done"


def test_wait_fresh_world_state_blocks_until_new_epoch() -> None:
    import threading

    bus = RuntimeBus()
    bus.set_world_state(WorldState(ts_mono=1.0, epoch_id=1, screen_state="overworld"))

    def _publish_fresh() -> None:
        time.sleep(0.05)
        bus.set_world_state(WorldState(ts_mono=time.monotonic(), epoch_id=2, screen_state="world_map"))

    t0 = time.monotonic()
    th = threading.Thread(target=_publish_fresh, daemon=True)
    th.start()
    ws = bus.wait_fresh_world_state(min_epoch_id=2, min_ts_mono=t0, timeout_sec=0.8, poll_sec=0.015)
    th.join(timeout=1.0)
    assert ws is not None and ws.epoch_id == 2 and ws.screen_state == "world_map"


def test_combat_in_place_click_preserves_yaw_and_attack_burst() -> None:
    from src.capture.screen import WindowRect
    from src.runtime.types import FramePacket

    bus = RuntimeBus()
    safety = SafetyGuard("f12")
    driver = WinInputDriver(safety=safety, dry_run=True)
    servo = ServoController(
        bus=bus,
        driver=driver,
        s0_config=S0Config(yaw_gain_px_per_deg=8.0, max_yaw_rate_dps=180.0, yaw_smoothing_alpha=1.0),
        hz=60,
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    rect = WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)
    bus.push_frame(FramePacket(frame_id=1, ts_mono=1.0, bgr=frame, window_rect=rect))
    bus.publish_intent(
        MotionIntent(
            epoch_id=bus.epoch_id,
            base_frame_ts=1.0,
            source="combat",
            ttl_sec=0.5,
            click_norm_xy=(500, 500),
            click_button="left",
            yaw_rate_dps=90.0,
        )
    )
    assert servo.tick(now_mono=1.02) is True
    assert "mouse_down:left" in driver.action_log
    assert "mouse_up:left" in driver.action_log
    assert not any(a.startswith("move_abs:") for a in driver.action_log)
    assert any(a.startswith("move_rel:") for a in driver.action_log)

    # CombatStepper breaks long attack steps into rapid bursts
    profiles_dir = Path(__file__).resolve().parent.parent / "src" / "combat" / "profiles"
    stepper = CombatStepper(profiles_dir=profiles_dir, profile_name="default")
    ws = WorldState(ts_mono=1.0, epoch_id=1, alive_party_slots=(1, 2, 3, 4))
    seen_clicks = 0
    t = 1.0
    for _ in range(30):
        it = stepper.step(dt_sec=0.26, world_state=ws, epoch_id=1, now_mono=t)
        if it is not None and it.click_norm_xy is not None:
            seen_clicks += 1
        t += 0.26
    assert seen_clicks >= 2

