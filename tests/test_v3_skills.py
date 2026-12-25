"""Unit tests for v3 end-to-end upgrade: native Ollama no-think, domain filter, HP X-lock, VisualServo COMBAT/LOOT, V3SkillExecutor, and rim-marker displacement."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.capture.screen import CapturedFrame, WindowRect
from src.config import BackendConfig, ControlConfig, NavigationConfig, S2Config, load_config
from src.control import ActionPrimitives, SafetyGuard, WinInputDriver
from src.nav.screen_state import find_world_map_waypoints
from src.nav.tracker import TrackingNavigator
from src.runtime.bus import RuntimeBus
from src.runtime.types import Subgoal, WorldState
from src.s0.combat_stepper import CombatStepper
from src.s1.ocr import PickupOCR
from src.s1.visual_servo import VisualServo
from src.s2.protocol import parse_compact_dsl
from src.s2.quasi_stream import QuasiStreamBrain, _ollama_native_chat_url
from src.s2.skills import V3SkillExecutor
from src.tasks.domain_detectors import find_enemy_hp_center_x_norm, has_enemy_hp_hint


def _make_rect() -> WindowRect:
    return WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)


class _FakeHttpResp(io.BytesIO):
    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def test_ollama_native_no_think_prefill_payload() -> None:
    assert _ollama_native_chat_url("http://127.0.0.1:11470/v1") == "http://127.0.0.1:11470/api/chat"
    assert _ollama_native_chat_url("http://127.0.0.1:11470") == "http://127.0.0.1:11470/api/chat"

    bus = RuntimeBus()
    bcfg = BackendConfig(
        name="ollama",
        base_url="http://127.0.0.1:11470/v1",
        model="qwen3-vl:4b",
        api_key_env="",
        default_api_key="ollama",
    )
    brain = QuasiStreamBrain(bus=bus, s2_config=S2Config(), goal_text="刷深渊法师", backend_config=bcfg)
    frm = np.full((360, 640, 3), 80, dtype=np.uint8)
    captured: dict = {}

    def _fake_urlopen(req, timeout=30):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        resp = {
            "message": {"content": "NAV bearing=240 sprint=1 ttl=5.0"},
            "prompt_eval_count": 320,
            "eval_count": 12,
        }
        return _FakeHttpResp(json.dumps(resp).encode("utf-8"))

    with patch("src.s2.quasi_stream.urllib.request.urlopen", side_effect=_fake_urlopen):
        text, p_tok, c_tok, lat = brain._call_ollama_native([frm], "test prompt")

    assert captured["url"] == "http://127.0.0.1:11470/api/chat"
    assert captured["body"]["think"] is False
    assert captured["body"]["options"]["num_predict"] == 48
    assert captured["body"]["messages"][-1] == {"role": "assistant", "content": "<think>\n\n</think>\n"}
    assert text == "NAV bearing=240 sprint=1 ttl=5.0"
    assert p_tok == 320 and c_tok == 12 and lat >= 0.0


def test_parse_compact_dsl_v3_skills() -> None:
    c1 = parse_compact_dsl("REVIVE")
    assert c1.op == "REVIVE"

    c2 = parse_compact_dsl("TRACK 深渊法师")
    assert c2.op == "TRACK" and c2.args["monster"] == "深渊法师"

    c3 = parse_compact_dsl('TRACK monster="遗迹守卫"')
    assert c3.op == "TRACK" and c3.args["monster"] == "遗迹守卫"

    c4 = parse_compact_dsl("TELEPORT")
    assert c4.op == "TELEPORT"

    c5 = parse_compact_dsl("LOOT ttl=5.0")
    assert c5.op == "LOOT" and c5.args["ttl"] == 5.0


def test_find_world_map_waypoints_excludes_domain_doors() -> None:
    img = np.full((720, 1280, 3), (95, 130, 95), dtype=np.uint8)
    # Regular waypoint: white circle + cyan core (low ring_dark)
    cv2.circle(img, (480, 360), 11, (245, 245, 245), -1)
    cv2.circle(img, (480, 360), 5, (235, 185, 35), -1)
    # Domain door: dark charcoal outer diamond/square + white inner rim + cyan core (high ring_dark)
    cv2.rectangle(img, (746, 346), (774, 374), (25, 25, 25), -1)
    cv2.circle(img, (760, 360), 8, (245, 245, 245), -1)
    cv2.circle(img, (760, 360), 5, (235, 185, 35), -1)

    wps = find_world_map_waypoints(img)
    assert len(wps) == 1
    assert 365 <= wps[0][0] <= 385

    real_map = Path("logs/abyss_live3/0_map.jpg")
    if real_map.exists():
        rm = cv2.imread(str(real_map))
        rwps = find_world_map_waypoints(rm)
        # All 3 dark-bordered Domain doors on 0_map.jpg ((782,256), (589,228), (489,206)) must be excluded.
        for dx, dy in ((782, 256), (589, 228), (489, 206)):
            assert all(abs(wx - dx) > 15 or abs(wy - dy) > 15 for wx, wy in rwps)
        assert len(rwps) >= 6


def test_find_enemy_hp_center_x_norm() -> None:
    frame = np.full((720, 1280, 3), (40, 45, 45), dtype=np.uint8)
    assert find_enemy_hp_center_x_norm(frame) is None
    assert has_enemy_hp_hint(frame) is False
    # Red HP bar centered at x = 960 -> norm 750
    frame[220:230, 920:1000] = (10, 10, 240)
    cx = find_enemy_hp_center_x_norm(frame)
    assert cx is not None and 740 <= cx <= 760
    assert has_enemy_hp_hint(frame) is True


def test_visual_servo_combat_lock_on_and_loot() -> None:
    cfg = load_config("config.yaml")
    stepper = CombatStepper(profiles_dir=cfg.combat_profiles_path, profile_name="default")
    servo = VisualServo(combat_stepper=stepper, ocr=PickupOCR(enabled=False))

    # 1. Off-center red enemy HP bar turns camera right toward x=800
    sg_combat = Subgoal(op="COMBAT", args={"mode": "engage"}, epoch_id=1, created_ts=0.0, ttl_sec=10.0)
    ws_right = WorldState(ts_mono=1.0, epoch_id=1, enemy_hp_present=True, enemy_hp_x_norm=800)
    intent_r, _ = servo.compute_intent(sg_combat, ws_right, now_mono=1.0)
    assert intent_r is not None and intent_r.yaw_rate_dps > 40.0

    # 2. Teleported-behind enemy (no HP bar, marker at 180°, heading 0°) rotates to re-acquire
    ws_behind = WorldState(
        ts_mono=1.2,
        epoch_id=1,
        enemy_hp_present=False,
        enemy_hp_x_norm=None,
        heading_deg=0.0,
        marker_angle_deg=180.0,
    )
    intent_b, _ = servo.compute_intent(sg_combat, ws_behind, now_mono=1.2)
    assert intent_b is not None and abs(intent_b.yaw_rate_dps) >= 60.0

    # 3. LOOT op taps F immediately when valid drop is in interact_items, otherwise sweeps
    sg_loot = Subgoal(op="LOOT", args={}, epoch_id=1, created_ts=0.0, ttl_sec=5.0)
    ws_drop = WorldState(ts_mono=2.0, epoch_id=1, interact_items=("地脉的旧枝",))
    intent_drop, _ = servo.compute_intent(sg_loot, ws_drop, now_mono=2.0)
    assert intent_drop is not None and "f" in intent_drop.tap_keys

    ws_empty = WorldState(ts_mono=2.2, epoch_id=1, interact_items=())
    intent_sweep, _ = servo.compute_intent(sg_loot, ws_empty, now_mono=2.2)
    assert intent_sweep is not None and intent_sweep.move_y > 0.0 and intent_sweep.yaw_rate_dps > 0.0


def test_v3_skill_executor_teleport_rejects_domain_and_track_ocr() -> None:
    cfg = load_config("config.yaml")
    bus = RuntimeBus()
    safety = SafetyGuard("f12")
    driver = WinInputDriver(safety=safety, dry_run=True)
    rect = _make_rect()
    prim = ActionPrimitives(
        driver=driver,
        control_config=ControlConfig(click_jitter_px=0, action_delay_ms_min=1, action_delay_ms_max=2),
        window_rect_provider=lambda: rect,
    )

    def _make_map() -> np.ndarray:
        img = np.full((720, 1280, 3), (95, 130, 95), dtype=np.uint8)
        for wx, wy in ((560, 420), (420, 360), (760, 300)):
            cv2.circle(img, (wx, wy), 11, (245, 245, 245), -1)
            cv2.circle(img, (wx, wy), 5, (230, 195, 40), -1)
        # Monster badge near (560, 420)
        cv2.circle(img, (600, 405), 16, (245, 245, 245), -1)
        cv2.circle(img, (600, 405), 13, (45, 35, 38), -1)
        cv2.circle(img, (600, 405), 5, (245, 245, 245), -1)
        return img

    def _make_popup() -> np.ndarray:
        img = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
        img[250:615, 970:1245] = (230, 238, 244)
        img[650:690, 995:1230] = (95, 88, 78)
        return img

    def _make_ow() -> np.ndarray:
        img = np.full((720, 1280, 3), (55, 65, 55), dtype=np.uint8)
        img[672:684, 540:740] = (50, 220, 120)
        return img

    class _SeqCap:
        def __init__(self, frames: list[np.ndarray]) -> None:
            self.frames = frames
            self.i = 0

        def capture_game(self, fallback_fullscreen: bool = False) -> CapturedFrame:
            fr = self.frames[min(self.i, len(self.frames) - 1)]
            self.i += 1
            return CapturedFrame(raw_bgr=fr, target_bgr=fr, window_rect=rect, timestamp=0.0, backend_used="mock")

    ocr_responses = iter([["秘境", "山脊守望"], ["传送锚点", "璃月"]])
    ocr = PickupOCR(enabled=True, ocr_fn=lambda _c: next(ocr_responses, []))
    # Only return popup header lines on full header crops (height > 100)
    def _smart_ocr(crop):
        if crop.shape[0] > 120:
            return next(ocr_responses, ["传送锚点"])
        return []
    ocr = PickupOCR(enabled=True, ocr_fn=_smart_ocr)

    cap = _SeqCap(
        [
            _make_ow(),     # initial check
            _make_map(),    # attempt 1 map
            _make_popup(),  # attempt 1 popup (rejected: 秘境!)
            _make_map(),    # attempt 2 map
            _make_popup(),  # attempt 2 popup (accepted: 传送锚点)
            _make_ow(),     # landed
        ]
    )
    ex = V3SkillExecutor(
        bus=bus,
        driver=driver,
        primitives=prim,
        app_config=cfg,
        ocr=ocr,
        capturer=cap,
        sleep_fn=lambda _s: None,
    )
    ok, note = ex.execute("TELEPORT", {})
    assert ok is True
    assert len(ex.failed_waypoints) == 1
    assert "已安全传送" in note
    assert bus.bgi_locked is False

    # TRACK confirms title via OCR and clicks 追踪
    hb = np.full((720, 1280, 3), (30, 35, 40), dtype=np.uint8)
    hb[155:520, 690:1050] = (225, 236, 245)
    hb[542:582, 892:1040] = (95, 86, 76)
    ex2 = V3SkillExecutor(
        bus=bus,
        driver=driver,
        primitives=prim,
        app_config=cfg,
        ocr=PickupOCR(enabled=True, ocr_fn=lambda _c: ["深渊法师"]),
        capturer=_SeqCap([hb, hb]),
        sleep_fn=lambda _s: None,
    )
    ok2, note2 = ex2.execute("TRACK", {"monster": "深渊法师"})
    assert ok2 is True and "深渊法师" in note2
    assert ex2.teleported_for_track is False


def test_tracking_navigator_reports_mean_displacement() -> None:
    cfg = load_config("config.yaml")
    rect = _make_rect()
    driver = WinInputDriver(SafetyGuard("f12"), dry_run=True)
    prim = ActionPrimitives(
        driver=driver,
        control_config=ControlConfig(click_jitter_px=0, action_delay_ms_min=1, action_delay_ms_max=2),
        window_rect_provider=lambda: rect,
    )

    def _frame(shift: int) -> CapturedFrame:
        img = np.full((720, 1280, 3), (55, 65, 55), dtype=np.uint8)
        img[672:684, 540:740] = (50, 220, 120)
        for y1r, y2r in ((0.270, 0.282), (0.358, 0.370), (0.445, 0.457)):
            img[int(720 * y1r) : int(720 * y2r), int(1280 * 0.876) : int(1280 * 0.912)] = (60, 210, 110)
        # Textured minimap shifted horizontally
        x1, y1 = int(0.025 * 1280), int(0.020 * 720)
        x2, y2 = int(0.155 * 1280), int(0.250 * 720)
        mm = np.full((y2 - y1, x2 - x1, 3), (40, 70, 45), dtype=np.uint8)
        for yy in range(0, mm.shape[0], 16):
            for xx in range(0, mm.shape[1], 16):
                if ((xx + shift) // 16 + yy // 16) % 2 == 0:
                    cv2.rectangle(mm, (xx, yy), (min(mm.shape[1] - 1, xx + 10), min(mm.shape[0] - 1, yy + 10)), (95, 130, 80), -1)
        # Yellow marker at north rim
        cv2.circle(mm, (mm.shape[1] // 2, 16), 7, (10, 220, 255), -1)
        img[y1:y2, x1:x2] = mm
        return CapturedFrame(raw_bgr=img, target_bgr=img, window_rect=rect, timestamp=0.0, backend_used="mock")

    seq = [_frame(0), _frame(16), _frame(32), _frame(48)]
    idx = {"i": 0}

    class _Cap:
        def capture_game(self, fallback_fullscreen: bool = False):
            f = seq[min(idx["i"], len(seq) - 1)]
            idx["i"] += 1
            return f

    nav = TrackingNavigator(_Cap(), prim, cfg.game, NavigationConfig(step_walk_sec=0.05, stuck_max_strikes=3))
    res = nav.follow_tracking_marker(max_seconds=0.35)
    assert res.mean_displacement > 3.5


def test_v3_suggest_command_priority_router() -> None:
    cfg = load_config("config.yaml")
    bus = RuntimeBus()
    driver = WinInputDriver(SafetyGuard("f12"), dry_run=True)
    rect = _make_rect()
    prim = ActionPrimitives(
        driver=driver,
        control_config=ControlConfig(click_jitter_px=0, action_delay_ms_min=1, action_delay_ms_max=2),
        window_rect_provider=lambda: rect,
    )
    ex = V3SkillExecutor(bus=bus, driver=driver, primitives=prim, app_config=cfg, sleep_fn=lambda _s: None)
    goal = "刷取1个深渊法师营地的材料"

    assert ex.suggest_command(WorldState(ts_mono=1.0, epoch_id=1, party_dead_count=1), goal, 1.0).op == "REVIVE"
    assert ex.suggest_command(WorldState(ts_mono=1.0, epoch_id=1, screen_state="paimon_menu"), goal, 1.0).op == "KEY"
    assert ex.suggest_command(WorldState(ts_mono=1.0, epoch_id=1, screen_state="overworld", marker_angle_deg=None), goal, 1.0).op == "TRACK"
    assert ex.suggest_command(WorldState(ts_mono=1.0, epoch_id=1, screen_state="overworld", marker_angle_deg=260.0, marker_norm_dist=0.72), goal, 1.0).op == "TELEPORT"

    ex.teleported_for_track = True
    nav_cmd = ex.suggest_command(WorldState(ts_mono=2.0, epoch_id=1, screen_state="overworld", marker_angle_deg=260.0, marker_norm_dist=0.72), goal, 2.0)
    assert nav_cmd is not None and nav_cmd.op == "NAV"

    # Prolonged stuck delegates to VLM (returns None)
    assert ex.suggest_command(WorldState(ts_mono=3.0, epoch_id=1, screen_state="overworld", marker_angle_deg=260.0, stuck_score=0.95), goal, 3.0).op == "NAV"
    assert ex.suggest_command(WorldState(ts_mono=5.0, epoch_id=1, screen_state="overworld", marker_angle_deg=260.0, stuck_score=0.95), goal, 5.0) is None

    # Combat -> post-combat LOOT
    assert ex.suggest_command(WorldState(ts_mono=6.0, epoch_id=1, screen_state="overworld", enemy_hp_present=True, marker_angle_deg=260.0), goal, 6.0).op == "COMBAT"
    assert ex.suggest_command(WorldState(ts_mono=7.0, epoch_id=1, screen_state="overworld", enemy_hp_present=False, marker_angle_deg=260.0), goal, 7.0).op == "LOOT"


def test_s1_perception_filters_ocr_pickup_noise() -> None:
    from src.runtime.types import FramePacket
    from src.s1.perception import S1PerceptionThread

    cfg = load_config("config.yaml")
    bus = RuntimeBus()
    rect = _make_rect()
    img = np.full((720, 1280, 3), (55, 65, 55), dtype=np.uint8)
    img[672:684, 540:740] = (50, 220, 120)
    for y1r, y2r in ((0.270, 0.282), (0.358, 0.370), (0.445, 0.457)):
        img[int(720 * y1r) : int(720 * y2r), int(1280 * 0.876) : int(1280 * 0.912)] = (60, 210, 110)
    bus.push_frame(FramePacket(frame_id=1, ts_mono=1.0, bgr=img, window_rect=rect))

    ocr = PickupOCR(enabled=True, ocr_fn=lambda _c: ["丨", "店", "123"])
    stepper = CombatStepper(profiles_dir=cfg.combat_profiles_path, profile_name="default")
    s1 = S1PerceptionThread(bus=bus, game_config=cfg.game, servo_logic=VisualServo(stepper, ocr=ocr), ocr=ocr)

    # Tick 1: OCR runs -> noise ["丨", "店", "123"] MUST NOT trigger pickup_confirmed
    s1.step_once(now_mono=1.0)
    assert bus.pickup_count == 0
    ocr2 = PickupOCR(enabled=True, ocr_fn=lambda _c: ["地脉的旧枝"])
    s1.ocr = ocr2
    s1._tick_idx = 10  # next tick (11) hits % 10 == 1
    s1.step_once(now_mono=2.0)
    assert bus.pickup_count == 1
