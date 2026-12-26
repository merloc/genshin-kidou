"""Comprehensive unit tests for v3.1 Teyvat specialization & BetterGI experience reuse."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from scripts.export_s2_sft import export_s2_sft_jsonl
from src.brain.prompts import build_stream_s2_system_prompt
from src.bridge.bgi_assets import (
    BgiWaypoint,
    bgi_waypoint_to_dsl_label,
    convert_bgi_combat_script,
    export_combat_profile_yaml,
    parse_bgi_pathing_json,
)
from src.bridge.bgi_http_server import BgiBridgeServer
from src.combat.profile import load_combat_profile
from src.config import BackendConfig, FlywheelConfig, S2Config, load_config
from src.nav.minimap import detect_marker_elevation
from src.nav.screen_state import is_stamina_low
from src.runtime.bus import RuntimeBus
from src.runtime.types import DetectionBox, FramePacket, MotionIntent, Subgoal, WorldState
from src.s0.bgi_observer import BgiSidecarObserver, InputSnapshot, infer_dsl_from_observation
from src.s0.capture_thread import make_synthetic_captured_frame
from src.s0.combat_stepper import CombatStepper
from src.s0.event_recorder import EventFlywheelRecorder
from src.s1.detector import filter_hud_and_self_boxes
from src.s1.ocr import AsyncOCRWorker, PickupOCR
from src.s1.visual_servo import VisualServo
from src.s1.wm_policy import WorldModelPolicy
from src.s2.knowledge import MaterialKnowledgeBase
from src.s2.protocol import VALID_OPS, parse_compact_dsl
from src.s2.quasi_stream import QuasiStreamBrain
from src.world_model.dataset import load_transitions_jsonl, load_transitions_npz, save_transitions_npz
from src.world_model.dynamics import NumpyEnsemble, NumpyMLP, NumpyPolicy, save_numpy_checkpoint
from src.world_model.features import (
    ACTION_DIM,
    STATE_DIM,
    decode_action_to_intent,
    encode_motion_intent,
    encode_world_state,
)


def test_bgi_pathing_parser_and_knowledge_base_route_matching(tmp_path: Path) -> None:
    sub = tmp_path / "清心"
    sub.mkdir()
    bgi_file = sub / "清心-庆云顶锚点-高差路线.json"
    payload = {
        "info": {
            "name": "清心-庆云顶锚点-高差路线",
            "author": "community",
            "description": "从庆云顶锚点起飞采集",
        },
        "positions": [
            {"id": 1, "x": 100.0, "y": 200.0, "type": "teleport", "move_mode": "walk", "action": ""},
            {"id": 2, "x": 110.0, "y": 210.0, "type": "path", "move_mode": "fly", "action": "stop_flying"},
            {"id": 3, "x": 120.0, "y": 220.0, "type": "path", "move_mode": "climb", "action": "fight"},
            {"id": 4, "x": 130.0, "y": 230.0, "type": "target", "move_mode": "dash", "action": ""},
            {"id": 5, "x": 140.0, "y": 240.0, "type": "target", "move_mode": "swim", "action": ""},
        ],
    }
    bgi_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    summ = parse_bgi_pathing_json(bgi_file, root_dir=tmp_path)
    assert summ is not None
    assert summ.material == "清心"
    assert summ.recommended_anchor == "庆云顶锚点"
    assert summ.teleport_count == 1
    assert summ.target_count == 2
    assert set(summ.terrain_tags) == {"高差滑翔", "需攀爬", "涉水", "含战斗", "下落防摔"}

    kb = MaterialKnowledgeBase(tmp_path)
    best = kb.find_best_bgi_route("去帮我收集 10 朵清心")
    assert best is not None and best.rel_path == "清心/清心-庆云顶锚点-高差路线.json"

    hint_with_bgi = kb.format_hint("收集清心", include_bgi_routes=True)
    assert "terrain=[" in hint_with_bgi
    assert "BGI路线:" in hint_with_bgi

    hint_no_bgi = kb.format_hint("收集清心", include_bgi_routes=False)
    assert "BGI路线:" not in hint_no_bgi
    assert "terrain=[" in hint_no_bgi


def test_bgi_combat_script_import_and_yaml_roundtrip(tmp_path: Path) -> None:
    script = """
    // 纳西妲草神激化队
    纳西妲 e(hold),q
    久岐忍 e,wait(0.2); 那维莱特 charge(3.0),attack(0.5),dash
    """
    profile = convert_bgi_combat_script(script, profile_name="bgi_test_team")
    assert profile.slots == {"1": "纳西妲", "2": "久岐忍", "3": "那维莱特"}
    actions = [s.action for s in profile.rotation]
    assert actions == [
        "switch", "skill_hold", "burst",
        "switch", "skill", "wait",
        "switch", "charge", "attack", "dash",
    ]
    out_yaml = export_combat_profile_yaml(profile, tmp_path / "bgi_test_team.yaml")
    reloaded = load_combat_profile(str(out_yaml), tmp_path)
    assert reloaded.name == "bgi_test_team"
    assert len(reloaded.rotation) == len(profile.rotation)


def test_bgi_bridge_progress_and_waypoint_dsl_mapping() -> None:
    srv = BgiBridgeServer(host="127.0.0.1", port=0)
    srv.start()
    try:
        base = f"http://127.0.0.1:{srv.port}"
        req = urllib.request.Request(
            f"{base}/enqueue",
            data=json.dumps({"path": "qingxin.json"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            tid = json.loads(r.read().decode("utf-8"))["task"]["id"]
        with urllib.request.urlopen(f"{base}/poll", timeout=3) as r:
            assert json.loads(r.read().decode("utf-8"))["task"]["id"] == tid

        prog_req = urllib.request.Request(
            f"{base}/progress",
            data=json.dumps(
                {"id": tid, "wp_index": 3, "wp_type": "path", "move_mode": "fly", "action": ""}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(prog_req, timeout=3) as r:
            resp = json.loads(r.read().decode("utf-8"))
        assert resp["ok"] is True
        prog = srv.get_active_progress()
        assert prog is not None and prog["wp_index"] == 3 and prog["move_mode"] == "fly"
    finally:
        srv.stop()

    assert bgi_waypoint_to_dsl_label(BgiWaypoint(1, 0, 0, type="teleport")) is None
    assert bgi_waypoint_to_dsl_label(BgiWaypoint(2, 0, 0, move_mode="fly"), bearing_deg=95.2) == "GLIDE bearing=95 ttl=4.0"
    assert bgi_waypoint_to_dsl_label(BgiWaypoint(3, 0, 0, action="fight")) == "COMBAT profile=default mode=engage ttl=8.0"
    assert bgi_waypoint_to_dsl_label(BgiWaypoint(4, 0, 0, type="target"), interact_items=("清心",)) == "LOOT ttl=3.0"
    assert bgi_waypoint_to_dsl_label(BgiWaypoint(5, 0, 0, move_mode="dash"), bearing_deg=180) == "NAV bearing=180 sprint=1 ttl=3.0"


def test_minimap_elevation_triangles_and_low_stamina() -> None:
    mm_above = np.full((166, 166, 3), (40, 60, 40), dtype=np.uint8)
    # White ▲ above marker at (83, 83) radius 10
    tri_up = np.array([[83, 66], [78, 72], [88, 72]], dtype=np.int32)
    cv2.fillPoly(mm_above, [tri_up], (245, 245, 245))
    assert detect_marker_elevation(mm_above, 83.0, 83.0, radius=10.0) == "above"

    mm_below = np.full((166, 166, 3), (40, 60, 40), dtype=np.uint8)
    tri_dn = np.array([[83, 100], [78, 94], [88, 94]], dtype=np.int32)
    cv2.fillPoly(mm_below, [tri_dn], (245, 245, 245))
    assert detect_marker_elevation(mm_below, 83.0, 83.0, radius=10.0) == "below"

    mm_level = np.full((166, 166, 3), (40, 60, 40), dtype=np.uint8)
    assert detect_marker_elevation(mm_level, 83.0, 83.0, radius=10.0) == "level"

    frame_ok = np.full((720, 1280, 3), (80, 120, 80), dtype=np.uint8)
    assert is_stamina_low(frame_ok) is False
    frame_red = frame_ok.copy()
    frame_red[int(720 * 0.45) : int(720 * 0.50), int(1280 * 0.55) : int(1280 * 0.57)] = (30, 30, 235)
    assert is_stamina_low(frame_red) is True


def test_glide_dsl_state_machine_and_passive_antifall() -> None:
    assert "GLIDE" in VALID_OPS
    cmd = parse_compact_dsl("GLIDE bearing=120 ttl=4.0")
    assert cmd.op == "GLIDE" and cmd.args["bearing"] == 120 and cmd.args["ttl"] == 4.0
    cmd_pos = parse_compact_dsl("GLIDE 270")
    assert cmd_pos.op == "GLIDE" and cmd_pos.args["bearing"] == 270.0

    profiles_dir = Path(__file__).resolve().parent.parent / "src" / "combat" / "profiles"
    servo = VisualServo(CombatStepper(profiles_dir), ocr=PickupOCR(enabled=False))

    sg_glide = Subgoal(op="GLIDE", args={"bearing": 90.0}, epoch_id=1, created_ts=1.0, ttl_sec=6.0)
    # 1. Misaligned -> turn first without jumping
    i1, _ = servo.compute_intent(
        sg_glide,
        WorldState(ts_mono=1.0, epoch_id=1, heading_deg=0.0, depth_sectors=(0.8, 0.8, 0.8, 0.10)),
        now_mono=1.0,
    )
    assert i1 is not None and not i1.jump and i1.yaw_rate_dps > 0.0

    # 2. Aligned -> intentionally bypass cliff brake, sprint + jump
    i2, _ = servo.compute_intent(
        sg_glide,
        WorldState(ts_mono=1.2, epoch_id=1, heading_deg=90.0, depth_sectors=(0.8, 0.8, 0.8, 0.10)),
        now_mono=1.2,
    )
    assert i2 is not None and i2.jump is True and i2.sprint is True and i2.move_y == 1.0

    # 3. 0.3s later, not gliding -> auto-deploy Space
    i3, _ = servo.compute_intent(
        sg_glide,
        WorldState(ts_mono=1.5, epoch_id=1, heading_deg=90.0, gliding=False, depth_sectors=(0.8, 0.8, 0.8, 0.10)),
        now_mono=1.5,
    )
    assert i3 is not None and i3.tap_keys == ("space",)

    # 4. Low stamina while gliding -> cancel with X
    i4, _ = servo.compute_intent(
        sg_glide,
        WorldState(ts_mono=2.1, epoch_id=1, heading_deg=90.0, gliding=True, stamina_low=True),
        now_mono=2.1,
    )
    assert i4 is not None and i4.tap_keys == ("x",) and i4.source == "safety"

    # 5. Passive anti-fall reflex outside GLIDE
    sg_wait = Subgoal(op="STEER", args={"dx": 0, "dur": 1.0}, epoch_id=1, created_ts=3.0, ttl_sec=2.0)
    ws_fall = WorldState(ts_mono=3.0, epoch_id=1, gliding=False, depth_sectors=(0.8, 0.85, 0.8, 0.08))
    servo.compute_intent(sg_wait, ws_fall, now_mono=3.0)
    i_fall, trigs = servo.compute_intent(sg_wait, ws_fall, now_mono=3.1)
    assert i_fall is not None and i_fall.source == "safety" and i_fall.tap_keys == ("space",)
    assert "STUCK_OR_FALL" in trigs


def test_ask_bgi_lock_guard_prompt_async_ocr_and_party_avatar_filter() -> None:
    # Prompt hides ASK_BGI when bridge disabled
    assert "ASK_BGI" not in build_stream_s2_system_prompt(bgi_enabled=False)
    assert "ASK_BGI" in build_stream_s2_system_prompt(bgi_enabled=True)

    # Disabled bridge MUST NOT deadlock RuntimeBus when S2 hallucinates ASK_BGI
    bus = RuntimeBus()
    s2_cfg = S2Config(min_interval_sec=0.1, max_idle_sec=1.0)
    bcfg = BackendConfig(name="ollama", base_url="http://127.0.0.1:11470/v1", model="qwen3-vl:4b", api_key_env="")
    frame = np.full((360, 640, 3), 90, dtype=np.uint8)
    cap = make_synthetic_captured_frame(frame)
    bus.push_frame(FramePacket(frame_id=1, ts_mono=1.0, bgr=frame, window_rect=cap.window_rect, motion_score=5.0))
    bus.set_world_state(WorldState(ts_mono=1.0, epoch_id=1))

    brain = QuasiStreamBrain(
        bus=bus,
        s2_config=s2_cfg,
        goal_text="采集清心",
        backend_config=bcfg,
        on_bgi_request=None,
        infer_fn=lambda _imgs, _p: ('ASK_BGI path="qingxin.json"', 10, 5, 0.1),
    )
    cmd = brain.step_once(now_mono=1.0)
    assert cmd is not None and cmd.op == "ASK_BGI"
    assert bus.bgi_locked is False

    # Right-side party portrait filtered out
    raw = [
        DetectionBox("person", 0.72, 910, 260, 980, 360),  # HUD avatar -> drop
        DetectionBox("person", 0.75, 620, 340, 700, 520),  # enemy in world -> keep
    ]
    kept = filter_hud_and_self_boxes(raw)
    assert len(kept) == 1 and kept[0].x1_norm == 620

    # AsyncOCRWorker produces non-blocking latest results
    worker = AsyncOCRWorker(PickupOCR(enabled=True, ocr_fn=lambda _img: ["清心"]))
    worker.start()
    try:
        worker.submit(frame, ts_mono=12.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            items, _toasts, ts = worker.latest()
            if ts >= 12.0:
                assert "清心" in items
                break
            time.sleep(0.02)
        else:
            raise AssertionError("AsyncOCRWorker timed out")
    finally:
        worker.stop()


def test_world_model_features_dataset_and_ood_fallback(tmp_path: Path) -> None:
    ws = WorldState(
        ts_mono=1.0,
        epoch_id=1,
        heading_deg=45.0,
        marker_angle_deg=90.0,
        marker_norm_dist=0.4,
        marker_elev="below",
        depth_sectors=(0.7, 0.8, 0.6, 0.5),
        stamina_low=False,
    )
    s_vec = encode_world_state(ws, prev_yaw_rate=45.0)
    assert s_vec.shape == (STATE_DIM,) and np.all(np.isfinite(s_vec))
    assert s_vec[5] == 1.0  # below one-hot

    intent = MotionIntent(epoch_id=1, base_frame_ts=1.0, source="s1", move_x=0.3, move_y=0.9, sprint=True, yaw_rate_dps=90.0)
    a_vec = encode_motion_intent(intent)
    assert a_vec.shape == (ACTION_DIM,)
    decoded = decode_action_to_intent(a_vec, epoch_id=2, now_mono=2.0)
    assert decoded.sprint is True and decoded.move_y > 0.5

    # Dataset filters NaNs and large teleport jumps
    tr_path = tmp_path / "wm_transitions.jsonl"
    good = {"s": s_vec.tolist(), "a": a_vec.tolist(), "s_next": (s_vec + 0.05).tolist()}
    jump = {"s": s_vec.tolist(), "a": a_vec.tolist(), "s_next": (s_vec + 10.0).tolist()}
    tr_path.write_text(json.dumps(good) + "\n" + json.dumps(jump) + "\n", encoding="utf-8")
    batch = load_transitions_jsonl(tr_path, max_state_jump=5.0)
    assert len(batch) == 1
    npz_path = save_transitions_npz(batch, tmp_path / "wm.npz")
    assert len(load_transitions_npz(npz_path)) == 1

    # Pure-NumPy checkpoint: identical models -> 0 var (confident); divergent models -> high var (fallback)
    w_in = np.zeros((STATE_DIM + ACTION_DIM, STATE_DIM), dtype=np.float32)
    b_out = np.zeros(STATE_DIM, dtype=np.float32)
    p_w = np.zeros((STATE_DIM, ACTION_DIM), dtype=np.float32)
    p_b = np.array([0.0, 2.0, 0.0, 1.0, -2.0, -2.0], dtype=np.float32)
    pol = NumpyPolicy(NumpyMLP([p_w], [p_b]))
    ens_ok = NumpyEnsemble([NumpyMLP([w_in], [b_out]), NumpyMLP([w_in], [b_out])])
    ckpt_ok = save_numpy_checkpoint(tmp_path / "ok.npz", ens_ok, pol)
    wm_ok = WorldModelPolicy.from_checkpoint(ckpt_ok, max_uncertainty=0.05)
    assert wm_ok.predict(ws, Subgoal(op="NAV", epoch_id=1), now_mono=1.0) is not None

    ens_ood = NumpyEnsemble([NumpyMLP([w_in], [np.zeros(STATE_DIM, dtype=np.float32)]), NumpyMLP([w_in], [np.full(STATE_DIM, 2.0, dtype=np.float32)])])
    wm_ood = WorldModelPolicy(ens_ood, pol, max_uncertainty=0.05)
    assert wm_ood.predict(ws, Subgoal(op="NAV", epoch_id=1), now_mono=1.0) is None

    # VisualServo seamlessly falls back to heuristic NAV and triggers WM_OOD
    profiles_dir = Path(__file__).resolve().parent.parent / "src" / "combat" / "profiles"
    servo = VisualServo(CombatStepper(profiles_dir), wm_policy=wm_ood)
    fb_intent, fb_trigs = servo.compute_intent(Subgoal(op="NAV", args={"bearing": 90.0}, epoch_id=1), ws, now_mono=1.0)
    assert fb_intent is not None and "WM_OOD" in fb_trigs


def test_bgi_sidecar_observer_and_s2_sft_exporter(tmp_path: Path) -> None:
    cfg = load_config()
    fw_cfg = FlywheelConfig(enabled=True, output_dir="fw")
    recorder = EventFlywheelRecorder(fw_cfg, project_root=tmp_path)
    obs = BgiSidecarObserver(
        recorder=recorder,
        input_probe_fn=lambda: InputSnapshot(move_y=1.0, sprint=True),
        save_sft_frames=False,
    )
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    cap = make_synthetic_captured_frame(frame)
    pkt = FramePacket(frame_id=1, ts_mono=1.0, bgr=frame, window_rect=cap.window_rect)

    # Loading frame skipped
    obs.step_once(pkt, WorldState(ts_mono=1.0, epoch_id=1, in_loading=True, screen_state="loading"), now_mono=1.0)
    assert obs.transitions_recorded == 0

    # Two overworld frames produce 1 transition and 1 GLIDE SFT label
    ws1 = WorldState(ts_mono=1.1, epoch_id=1, screen_state="overworld", heading_deg=90.0, marker_angle_deg=90.0)
    ws2 = WorldState(ts_mono=1.2, epoch_id=1, screen_state="overworld", heading_deg=90.0, marker_angle_deg=90.0)
    prog = {"wp_index": 2, "wp_type": "path", "move_mode": "fly", "action": ""}
    obs.step_once(pkt, ws1, bgi_progress=prog, now_mono=1.1)
    obs.step_once(pkt, ws2, bgi_progress=prog, now_mono=1.2)
    assert obs.transitions_recorded == 1
    assert obs.sft_recorded == 1

    # Add synthetic bad/good/override records and verify SFT quality filtering + 3x override weighting
    recorder.record_s2_decision(None, "empty f", "KEY f", "KEY", WorldState(ts_mono=2.0, epoch_id=1, interact_items=()), source="s2:volcengine", save_frame=False)
    recorder.record_s2_decision(None, "good combat", "COMBAT profile=default mode=engage ttl=8.0", "COMBAT", WorldState(ts_mono=2.1, epoch_id=1, enemy_hp_present=True), source="s2:volcengine", save_frame=False)
    recorder.record_s2_decision(None, "override", "NAV bearing=45 sprint=1 ttl=3.0", "NAV", WorldState(ts_mono=2.2, epoch_id=1), source="HUMAN_OVERRIDE", save_frame=False)

    sft_out = tmp_path / "sft.jsonl"
    stats = export_s2_sft_jsonl(tmp_path / "fw" / "s2_decisions.jsonl", sft_out, override_weight=3)
    assert stats["total_read"] == 4
    assert stats["dropped"] == 1  # empty KEY f dropped
    assert stats["exported"] == 5  # 1 bgi GLIDE + 1 good COMBAT + 3x HUMAN_OVERRIDE
    assert stats["by_source"]["HUMAN_OVERRIDE"] == 3
    assert sft_out.exists()


def test_bgi_reverse_dsl_inference_and_throttling(tmp_path: Path) -> None:
    # Pure helper priority checks
    ws_load = WorldState(ts_mono=1.0, epoch_id=1, in_loading=True, screen_state="loading")
    assert infer_dsl_from_observation(ws_load, InputSnapshot(move_y=1.0)) is None

    ws_combat = WorldState(ts_mono=1.0, epoch_id=1, screen_state="overworld", enemy_hp_present=True)
    assert (
        infer_dsl_from_observation(ws_combat, InputSnapshot(attack_click=True))
        == "COMBAT profile=default mode=engage ttl=8.0"
    )
    assert (
        infer_dsl_from_observation(ws_combat, InputSnapshot(skill_tap=True))
        == "COMBAT profile=default mode=engage ttl=8.0"
    )

    ws_loot = WorldState(ts_mono=1.0, epoch_id=1, screen_state="overworld", interact_items=("清心",))
    assert infer_dsl_from_observation(ws_loot, InputSnapshot(f_tap=True)) == "KEY f"

    ws_cliff = WorldState(
        ts_mono=1.0,
        epoch_id=1,
        screen_state="overworld",
        heading_deg=120.0,
        depth_sectors=(0.8, 0.9, 0.8, 0.15),
    )
    assert (
        infer_dsl_from_observation(ws_cliff, InputSnapshot(glide_tap=True), prev_gliding=False)
        == "GLIDE bearing=120 ttl=4.0"
    )
    ws_nav = WorldState(ts_mono=1.0, epoch_id=1, screen_state="overworld", marker_angle_deg=45.0)
    assert (
        infer_dsl_from_observation(ws_nav, InputSnapshot(move_y=1.0, sprint=True))
        == "NAV bearing=45 sprint=1 ttl=3.0"
    )
    assert (
        infer_dsl_from_observation(ws_nav, InputSnapshot(yaw_rate_dps=80.0))
        == "STEER dx=40 dy=0 dur=0.5"
    )

    # Standalone observer (bgi_progress=None) records transitions + throttled bgi_inferred SFT
    fw_cfg = FlywheelConfig(enabled=True, output_dir="fw")
    recorder = EventFlywheelRecorder(fw_cfg, project_root=tmp_path)
    cur_inp = {"snap": InputSnapshot(move_y=1.0, sprint=True)}
    obs = BgiSidecarObserver(
        recorder=recorder,
        input_probe_fn=lambda: cur_inp["snap"],
        save_sft_frames=False,
        sft_min_interval_sec=1.5,
    )
    frame = np.full((360, 640, 3), 100, dtype=np.uint8)
    cap = make_synthetic_captured_frame(frame)
    pkt = FramePacket(frame_id=1, ts_mono=1.0, bgr=frame, window_rect=cap.window_rect)

    # 3 rapid NAV ticks -> 2 transitions, only 1 inferred NAV (throttled)
    obs.step_once(pkt, ws_nav, bgi_progress=None, now_mono=1.0)
    obs.step_once(pkt, ws_nav, bgi_progress=None, now_mono=1.2)
    obs.step_once(pkt, ws_nav, bgi_progress=None, now_mono=1.4)
    assert obs.transitions_recorded == 2
    assert obs.sft_recorded == 1

    # Immediate emit on op change -> COMBAT
    cur_inp["snap"] = InputSnapshot(skill_tap=True)
    obs.step_once(pkt, ws_combat, bgi_progress=None, now_mono=1.5)
    assert obs.sft_recorded == 2

    # After interval elapsed, same op emits again
    obs.step_once(pkt, ws_combat, bgi_progress=None, now_mono=3.2)
    assert obs.sft_recorded == 3

    # reset_sequence breaks cross-gap transition stitching
    obs.reset_sequence()
    t_before = obs.transitions_recorded
    obs.step_once(pkt, ws_nav, bgi_progress=None, now_mono=4.0)
    assert obs.transitions_recorded == t_before

    # Export pipeline accepts bgi_inferred samples cleanly
    stats = export_s2_sft_jsonl(tmp_path / "fw" / "s2_decisions.jsonl", tmp_path / "sft.jsonl")
    assert stats["by_source"]["bgi_inferred"] == 3
    assert stats["exported"] == 3


def test_s1_perception_auto_observes_while_bgi_locked_and_cli_flags() -> None:
    from src.main import build_parser
    from src.s1.perception import S1PerceptionThread

    cfg = load_config()
    bus = RuntimeBus()
    frame = np.full((720, 1280, 3), (55, 65, 55), dtype=np.uint8)
    # Bottom-center active HP bar so classify_hunt_screen -> "overworld"
    frame[672:684, 540:740] = (50, 220, 120)
    cap = make_synthetic_captured_frame(frame)
    bus.push_frame(FramePacket(frame_id=1, ts_mono=1.0, bgr=frame, window_rect=cap.window_rect))
    bus.set_subgoal(Subgoal(op="NAV", args={"bearing": 0.0}, epoch_id=1, created_ts=1.0, ttl_sec=5.0))

    class _MockObserver:
        def __init__(self) -> None:
            self.calls: list[dict | None] = []
            self.resets: int = 0

        def step_once(self, _pkt, _ws, bgi_progress=None, now_mono=None) -> None:
            self.calls.append(bgi_progress)

        def reset_sequence(self) -> None:
            self.resets += 1

    mock_obs = _MockObserver()
    s1 = S1PerceptionThread(
        bus=bus,
        game_config=cfg.game,
        servo_logic=VisualServo(CombatStepper(cfg.combat_profiles_path), ocr=PickupOCR(enabled=False)),
        ocr=PickupOCR(enabled=False),
        bgi_observer=mock_obs,
        bgi_progress_fn=lambda: {"wp_index": 7, "wp_type": "path", "move_mode": "fly", "action": ""},
    )

    # Not locked -> observer NOT called, normal intent published
    s1.step_once(now_mono=1.0)
    assert len(mock_obs.calls) == 0 and mock_obs.resets == 0
    assert bus.consume_active_intent(1.0) is not None

    # Locked -> observer called with bridge progress, NO MotionIntent published
    bus.set_bgi_locked(True, "delegated_route")
    s1.step_once(now_mono=1.1)
    assert len(mock_obs.calls) == 1
    assert mock_obs.calls[0] == {"wp_index": 7, "wp_type": "path", "move_mode": "fly", "action": ""}
    assert bus.consume_active_intent(1.1) is None

    # Unlocked -> reset_sequence() called once to break segment
    bus.set_bgi_locked(False, "done")
    s1.step_once(now_mono=1.2)
    assert mock_obs.resets == 1

    # CLI parser accepts new bgi-observe flags
    parser = build_parser()
    args = parser.parse_args(
        ["bgi-observe", "--duration", "1", "--no-depth", "--no-ocr", "--bridge-url", "http://127.0.0.1:18765", "--dry-run"]
    )
    assert args.command == "bgi-observe"
    assert args.no_depth is True
    assert args.no_ocr is True
    assert args.bridge_url == "http://127.0.0.1:18765"
    assert args.dry_run is True


def test_high_res_downsampling_low_graphics_aug_and_heading_yaw_fallback(tmp_path: Path) -> None:
    from src.capture.screen import WindowRect
    from src.main import build_parser
    from src.s0.event_recorder import downsample_for_s2

    # 1. Direct downsample_for_s2 + simulate_low_graphics
    hi_res = np.random.randint(0, 255, (1440, 2560, 3), dtype=np.uint8)
    ds_clean = downsample_for_s2(hi_res, target_size=(640, 360), simulate_low_graphics=False)
    ds_low = downsample_for_s2(hi_res, target_size=(640, 360), simulate_low_graphics=True, render_scale=0.72)
    assert ds_clean.shape == (360, 640, 3)
    assert ds_low.shape == (360, 640, 3)
    assert not np.array_equal(ds_clean, ds_low)

    # 2. EventFlywheelRecorder caps RAM ring buffer to 1280x720 and saves S2 frames at 640x360
    fw_cfg = FlywheelConfig(
        enabled=True,
        output_dir="fw",
        s2_frame_size=(640, 360),
        s2_jpeg_quality=75,
        simulate_low_graphics=False,
    )
    recorder = EventFlywheelRecorder(fw_cfg, project_root=tmp_path)
    rect_2k = WindowRect(hwnd=1, title="原神", left=0, top=0, width=2560, height=1440)
    pkt_2k = FramePacket(frame_id=1, ts_mono=1.0, bgr=hi_res, window_rect=rect_2k)
    recorder.record_frame(pkt_2k)
    assert recorder._frames[-1][2].shape == (720, 1280, 3)

    # 3. BgiSidecarObserver falls back to minimap heading delta when cursor yaw_rate == 0
    obs = BgiSidecarObserver(
        recorder=recorder,
        input_probe_fn=lambda: InputSnapshot(move_y=1.0, sprint=True, yaw_rate_dps=0.0),
        save_sft_frames=True,
        sft_min_interval_sec=0.0,
    )
    ws1 = WorldState(ts_mono=1.0, epoch_id=1, screen_state="overworld", heading_deg=10.0)
    ws2 = WorldState(ts_mono=1.1, epoch_id=1, screen_state="overworld", heading_deg=25.0)
    obs.step_once(pkt_2k, ws1, bgi_progress=None, now_mono=1.0)
    obs.step_once(pkt_2k, ws2, bgi_progress=None, now_mono=1.1)

    tr_lines = (tmp_path / "fw" / "wm_transitions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(tr_lines) == 1
    tr_rec = json.loads(tr_lines[0])
    assert tr_rec["source_window_size"] == [2560, 1440]
    # delta=+15 deg over 0.1s => +150 dps => yaw_norm = 150/180 ≈ 0.833
    assert tr_rec["a"][2] > 0.7

    dec_lines = (tmp_path / "fw" / "s2_decisions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    dec_rec = json.loads(dec_lines[0])
    assert dec_rec["source_frame_size"] == [2560, 1440]
    assert dec_rec["saved_frame_size"] == [640, 360]
    assert dec_rec["source_window_size"] == [2560, 1440]
    saved_img = cv2.imread(str(tmp_path / "fw" / dec_rec["frame_path"]))
    assert saved_img is not None and saved_img.shape == (360, 640, 3)

    # 4. Offline export_s2_sft_jsonl generates low-graphics augmented copies for >=1600px captures
    sft_out = tmp_path / "out" / "s2_sft.jsonl"
    stats = export_s2_sft_jsonl(
        tmp_path / "fw" / "s2_decisions.jsonl",
        sft_out,
        low_graphics_aug=True,
        high_res_width_threshold=1600,
    )
    assert stats["low_gfx_augmented"] == 2
    assert stats["exported"] == 4
    aug_files = list((tmp_path / "out" / "s2_frames_lowgfx").glob("*.jpg"))
    assert len(aug_files) == 2
    aug_img = cv2.imread(str(aug_files[0]))
    assert aug_img is not None and aug_img.shape == (360, 640, 3)

    # 5. CLI parser accepts new downsampling flags
    args = build_parser().parse_args(
        ["bgi-observe", "--simulate-low-graphics", "--s2-size", "640x360", "--dry-run"]
    )
    assert args.simulate_low_graphics is True
    assert args.s2_size == "640x360"
