"""Unit tests for v3.0 M6: VRAM watchdog, PickupOCR, 4-sector cliff depth, TargetDetector, VisualServo, S1PerceptionThread, and Flywheel Phase 1 tools."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from src.config import FlywheelConfig, load_config
from src.runtime.bus import RuntimeBus
from src.runtime.types import DetectionBox, FramePacket, Subgoal, WorldState
from src.s0.combat_stepper import CombatStepper
from src.s0.capture_thread import make_synthetic_captured_frame
from src.s0.event_recorder import EventFlywheelRecorder
from src.s1.depth import DepthObstacleEstimator, choose_avoidance_side, is_cliff_ahead
from src.s1.detector import TargetDetector
from src.s1.flywheel_tools import export_yolo_dataset, pseudo_label_clip, summarize_clips
from src.s1.grounding import UIGrounder
from src.s1.ocr import PickupOCR, normalize_genshin_text
from src.s1.perception import S1PerceptionThread
from src.s1.visual_servo import VisualServo
from src.s1.vram_guard import VramWatchdog


def test_vram_watchdog_throttles_and_disables_detector() -> None:
    level = {"free": 4.2}
    wd = VramWatchdog(
        min_free_gb=1.5,
        check_interval_sec=0.5,
        probe_fn=lambda: (level["free"], 12.0, "mock"),
    )
    s_ok = wd.check(now_mono=1.0)
    assert s_ok.free_gb == 4.2 and not s_ok.throttle_depth and not s_ok.disable_detector

    level["free"] = 1.2
    s_mid = wd.check(now_mono=2.0)
    assert s_mid.throttle_depth and not s_mid.disable_detector

    level["free"] = 0.7
    s_low = wd.check(now_mono=3.0)
    assert s_low.throttle_depth and s_low.disable_detector


def test_pickup_ocr_fuzzy_normalization_and_matching() -> None:
    assert normalize_genshin_text("  清 心 ") == "清心"
    assert normalize_genshin_text("拾取精致的宝箱") == "精致的宝箱"
    assert normalize_genshin_text("破损的面具x1") == "破损的面具"

    ocr = PickupOCR(enabled=True, ocr_fn=lambda _img: ["清 心", "甜甜花"])
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    items = ocr.read_interact_items(frame)
    assert "清心" in items
    assert ocr.match_target(items, "清心") == "清心"
    assert ocr.match_target(items, "风车菊") is None

    # Graceful no-op degradation when RapidOCR isn't installed
    ocr_deg = PickupOCR(enabled=True)
    assert ocr_deg.read_interact_items(frame) == ()


def test_depth_4_sector_cliff_and_avoidance() -> None:
    assert is_cliff_ahead((0.8, 0.8, 0.8, 0.15))
    assert not is_cliff_ahead((0.8, 0.8, 0.8, 0.65))
    assert choose_avoidance_side((0.9, 0.2, 0.3, 0.7)) == -1.0
    assert choose_avoidance_side((0.2, 0.2, 0.9, 0.7)) == 1.0
    assert choose_avoidance_side((0.5, 0.2, 0.55, 0.7), preferred_bias="left") == -1.0

    # Fallback CV heuristic works cleanly without torch/transformers
    est = DepthObstacleEstimator(enabled=True)
    sectors = est.estimate_sectors(np.full((360, 640, 3), 100, dtype=np.uint8))
    assert len(sectors) == 4
    assert all(0.0 <= v <= 1.0 for v in sectors)


def test_target_detector_splits_confident_and_gray_zone() -> None:
    boxes = [
        DetectionBox("清心", 0.88, 460, 420, 540, 520),
        DetectionBox("glow_drop", 0.40, 300, 500, 360, 560),
        DetectionBox("noise", 0.10, 10, 10, 30, 30),
    ]
    det = TargetDetector(enabled=True, conf_threshold=0.55, low_conf_min=0.25, detector_fn=lambda _f: boxes)
    conf, low = det.detect(np.zeros((180, 320, 3), dtype=np.uint8))
    assert len(conf) == 1 and conf[0].label == "清心"
    assert len(low) == 1 and low[0].label == "glow_drop"

    # Disabled by VRAM watchdog -> returns empty without crashing
    assert det.detect(np.zeros((180, 320, 3), dtype=np.uint8), disabled_by_vram=True) == ((), ())


def test_visual_servo_cliff_brake_and_ocr_gated_pickup() -> None:
    profiles_dir = Path(__file__).resolve().parent.parent / "src" / "combat" / "profiles"
    servo = VisualServo(
        combat_stepper=CombatStepper(profiles_dir),
        ocr=PickupOCR(enabled=True),
        cliff_threshold=0.28,
        obstacle_threshold=0.36,
    )

    # 1. Cliff ahead -> immediate brake (move_y == 0) + STUCK_OR_FALL trigger
    nav_sg = Subgoal(op="NAV", args={"bearing": 0, "sprint": True}, epoch_id=1, created_ts=1.0, ttl_sec=5.0)
    ws_cliff = WorldState(
        ts_mono=1.0,
        epoch_id=1,
        heading_deg=0.0,
        depth_sectors=(0.8, 0.8, 0.2, 0.10),
    )
    intent, trigs = servo.compute_intent(nav_sg, ws_cliff, now_mono=1.0)
    assert intent is not None and intent.move_y == 0.0 and intent.source == "safety"
    assert "STUCK_OR_FALL" in trigs

    # 2. APPROACH without OCR prompt -> approaches target, does NOT blind-press F
    app_sg = Subgoal(op="APPROACH", args={"target": "清心"}, epoch_id=1, created_ts=2.0, ttl_sec=5.0)
    ws_far = WorldState(
        ts_mono=2.0,
        epoch_id=1,
        detections=(DetectionBox("清心", 0.9, 520, 400, 580, 480),),
        interact_items=(),
    )
    intent2, _ = servo.compute_intent(app_sg, ws_far, now_mono=2.0)
    assert intent2 is not None and intent2.move_y > 0.0 and "f" not in intent2.tap_keys

    # 3. APPROACH with OCR target confirmed -> presses F cleanly
    ws_prompt = WorldState(
        ts_mono=2.5,
        epoch_id=1,
        interact_items=("清心",),
    )
    intent3, _ = servo.compute_intent(app_sg, ws_prompt, now_mono=2.5)
    assert intent3 is not None and intent3.tap_keys == ("f",) and intent3.move_y == 0.0

    # 4. Close box without OCR prompt repeated 3x -> emits PICKUP_MISS flywheel trigger
    ws_close_miss = WorldState(
        ts_mono=3.0,
        epoch_id=1,
        detections=(DetectionBox("清心", 0.9, 380, 550, 620, 720),),
        interact_items=(),
    )
    seen_miss = False
    for k in range(3):
        _, t = servo.compute_intent(app_sg, ws_close_miss, now_mono=3.0 + k * 0.1)
        if "PICKUP_MISS" in t:
            seen_miss = True
    assert seen_miss


def test_s1_perception_thread_and_flywheel_export(tmp_path: Path) -> None:
    cfg = load_config()
    bus = RuntimeBus()
    fw_cfg = FlywheelConfig(enabled=True, output_dir="fw", ring_buffer_sec=2.0, clip_cooldown_sec=0.5)
    recorder = EventFlywheelRecorder(fw_cfg, project_root=tmp_path, sample_fps=5)
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    cap = make_synthetic_captured_frame(frame)
    pkt = FramePacket(frame_id=1, ts_mono=1.0, bgr=frame, window_rect=cap.window_rect)
    bus.push_frame(pkt)
    recorder.record_frame(pkt)

    profiles_dir = Path(__file__).resolve().parent.parent / "src" / "combat" / "profiles"
    s1 = S1PerceptionThread(
        bus=bus,
        game_config=cfg.game,
        servo_logic=VisualServo(CombatStepper(profiles_dir), ocr=PickupOCR(enabled=True)),
        ocr=PickupOCR(enabled=True, ocr_fn=lambda _img: ["清心"]),
        depth=DepthObstacleEstimator(estimator_fn=lambda _img: (0.7, 0.7, 0.7, 0.7)),
        detector=TargetDetector(
            conf_threshold=0.55,
            low_conf_min=0.25,
            detector_fn=lambda _img: [DetectionBox("清心", 0.42, 400, 400, 500, 520)],
        ),
        vram_guard=VramWatchdog(probe_fn=lambda: (5.2, 12.0, "mock")),
        flywheel_recorder=recorder,
        hz=10,
    )
    bus.set_subgoal(Subgoal(op="APPROACH", args={"target": "清心"}, epoch_id=1, created_ts=1.0, ttl_sec=5.0))
    ws = s1.step_once(now_mono=1.0)
    assert ws is not None
    assert ws.vram_free_gb == 5.2
    assert "清心" in ws.interact_items
    assert recorder.clips_saved == 1  # LOW_CONF_DET fired

    # Test UI grounder static anchor
    grounder = UIGrounder()
    assert grounder.ground(frame, "冒险之证讨伐标签") == (150, 495)

    # Test Flywheel Phase 1 summary -> pseudo-label -> YOLO dataset export
    clips_dir = tmp_path / "fw"
    summ = summarize_clips(clips_dir)
    assert summ["total_clips"] == 1
    clip_sub = next(clips_dir.iterdir())
    ann = pseudo_label_clip(clip_sub, lambda _img: [DetectionBox("清心", 0.9, 400, 400, 600, 600)])
    assert ann.exists()
    data_yaml = export_yolo_dataset(clips_dir, tmp_path / "yolo_ds", class_names=["清心"])
    assert data_yaml.exists()
    parsed = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert parsed["exported_images"] == 1
    assert parsed["names"][0] == "清心"
    assert any((tmp_path / "yolo_ds" / "labels" / "train").glob("*.txt"))


def test_disparity_to_sectors_sign_and_player_mask() -> None:
    from src.s1.depth import disparity_to_sectors

    # 1. Open sky far ahead (low disparity top/mid), walkable ground at bottom flanks (high disparity)
    h, w = 100, 160
    disp_open = np.zeros((h, w), dtype=np.float32)
    disp_open[int(h * 0.72) :, :] = 0.85  # near ground underfoot
    # Player avatar close silhouette right in center (should be masked out of center!)
    disp_open[int(h * 0.38) : int(h * 0.85), int(w * 0.44) : int(w * 0.56)] = 0.98
    l_o, c_o, r_o, cliff_o = disparity_to_sectors(disp_open)
    assert l_o >= 0.85 and r_o >= 0.85
    assert c_o >= 0.80  # player's own back must NOT crush center openness
    assert cliff_o >= 0.75  # solid walkable ground right underfoot

    # 2. Cliff drop-off: bottom flanks drop to far valley (low disparity) while side wall is near
    disp_cliff = np.full((h, w), 0.10, dtype=np.float32)
    disp_cliff[int(h * 0.28) : int(h * 0.68), : int(w * 0.34)] = 0.95  # close wall on left
    l_c, c_c, r_c, cliff_c = disparity_to_sectors(disp_cliff)
    assert l_c < 0.20 and r_c > 0.80
    assert c_c > 0.80
    assert cliff_c < 0.20  # cliff ahead!


def test_detector_hud_and_self_avatar_filter() -> None:
    from src.s1.detector import TargetDetector, filter_hud_and_self_boxes

    raw = [
        DetectionBox("enemy", 0.90, 60, 80, 140, 180),      # inside minimap -> drop
        DetectionBox("monster", 0.85, 460, 20, 540, 60),    # top HUD strip -> drop
        DetectionBox("enemy", 0.88, 450, 420, 550, 740),    # player own avatar -> drop
        DetectionBox("flower", 0.80, 460, 520, 540, 600),   # flower near feet -> keep!
        DetectionBox("enemy", 0.72, 680, 320, 790, 510),    # real enemy on right -> keep!
    ]
    kept = filter_hud_and_self_boxes(raw)
    assert [(b.label, b.x1_norm) for b in kept] == [("flower", 460), ("enemy", 680)]

    det = TargetDetector(enabled=False, detector_fn=lambda _f: raw, conf_threshold=0.35, low_conf_min=0.20)
    conf, low = det.detect(np.zeros((180, 320, 3), dtype=np.uint8))
    assert len(conf) == 2 and len(low) == 0
    assert det.set_dynamic_classes(["abyss mage", "white flower"])
    assert det.classes == ("abyss mage", "white flower")


def test_parse_grounding_xy_and_vlm_fallback_source() -> None:
    from src.s1.grounding import UIGrounder, parse_grounding_xy

    assert parse_grounding_xy("<point>870 932</point>") == (870, 932)
    assert parse_grounding_xy("Action: click(start_box='(150, 495)')") == (150, 495)
    assert parse_grounding_xy("<think>look at button</think>\n[0.61, 0.88]") == (610, 880)
    assert parse_grounding_xy('{"x": 450, "y": 320}') == (450, 320)
    assert parse_grounding_xy("x=1280, y=360", img_w=1280, img_h=720) == (1000, 500)
    assert parse_grounding_xy("cannot find element") is None

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    g = UIGrounder(
        vlm_ground_fn=lambda _f, desc: (321, 654) if "关闭" in desc else None,
        vlm_source_name="vlm_ollama",
        use_static_anchors=True,
    )
    assert g.ground(frame, "追踪") == (750, 780)
    assert g.last_source == "static_anchor"
    assert g.ground(frame, "右上角关闭按钮") == (321, 654)
    assert g.last_source == "vlm_ollama"
    assert g.ground(frame, "不存在的元素") is None
    assert g.last_source == "none"


def test_detect_camera_cone_heading_all_four_quadrants() -> None:
    from src.nav.minimap import detect_camera_cone_heading, detect_player_heading, shortest_angle_diff

    h, w = 160, 160
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(xx - cx, yy - cy)
    ang = (np.degrees(np.arctan2(xx - cx, -(yy - cy))) + 360.0) % 360.0

    for target in (0.0, 90.0, 180.0, 270.0):
        mm = np.full((h, w, 3), (65, 118, 82), dtype=np.uint8)
        diff = ((ang - target + 180.0) % 360.0) - 180.0
        cone = (np.abs(diff) <= 45.0) & (r >= 10.0) & (r <= 65.0)
        mm[cone] = (145, 175, 155)
        det_cone = detect_camera_cone_heading(mm)
        det_hdg = detect_player_heading(mm)
        assert det_cone is not None
        assert abs(shortest_angle_diff(target, det_cone)) <= 5.0
        assert det_hdg is not None
        assert abs(shortest_angle_diff(target, det_hdg)) <= 5.0

    flat = np.full((h, w, 3), (65, 118, 82), dtype=np.uint8)
    assert detect_camera_cone_heading(flat) is None


def test_fov_washed_and_close_range_monster_badge_detection() -> None:
    import cv2
    from src.nav.minimap import detect_yellow_tracking_marker, shortest_angle_diff

    mm = np.full((160, 160, 3), (120, 155, 130), dtype=np.uint8)
    bx, by = 115, 80
    cv2.circle(mm, (bx, by), 12, (238, 240, 242), -1)
    washed_bgr = cv2.cvtColor(np.uint8([[[115, 65, 140]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    cv2.circle(mm, (bx, by), 9, tuple(int(c) for c in washed_bgr), -1)
    det = detect_yellow_tracking_marker(mm)
    assert det is not None
    assert abs(shortest_angle_diff(90.0, det.angle_deg)) <= 5.0

    real_after = Path("logs/agent_20261225_223231/after.jpg")
    if real_after.exists():
        img = cv2.imread(str(real_after))
        ih, iw = img.shape[:2]
        rmm = img[int(0.004 * ih) : int(0.226 * ih), int(0.025 * iw) : int(0.150 * iw)]
        rdet = detect_yellow_tracking_marker(rmm)
        assert rdet is not None
        assert abs(shortest_angle_diff(101.0, rdet.angle_deg)) <= 5.0
        assert 0.35 <= rdet.norm_dist <= 0.48

    real_close = Path("logs/agent_20261225_223925/after.jpg")
    if real_close.exists():
        cimg = cv2.imread(str(real_close))
        ch, cw = cimg.shape[:2]
        cmm = cimg[int(0.004 * ch) : int(0.226 * ch), int(0.025 * cw) : int(0.150 * cw)]
        cdet = detect_yellow_tracking_marker(cmm)
        assert cdet is not None
        assert abs(shortest_angle_diff(112.7, cdet.angle_deg)) <= 5.0
        assert 0.14 <= cdet.norm_dist <= 0.28


def test_nav_yaw_convergence_turn_before_sprint_and_heading_cache() -> None:
    profiles_dir = Path(__file__).resolve().parent.parent / "src" / "combat" / "profiles"
    servo = VisualServo(combat_stepper=CombatStepper(profiles_dir), ocr=PickupOCR(enabled=False))

    sg_nav = Subgoal(op="NAV", args={"bearing": 70.0, "sprint": True}, epoch_id=1, created_ts=0.0, ttl_sec=5.0)
    ws_far = WorldState(ts_mono=2.0, epoch_id=1, heading_deg=230.0, marker_angle_deg=70.0, depth_sectors=None)
    intent_turn, _ = servo.compute_intent(sg_nav, ws_far, now_mono=2.0)
    assert intent_turn is not None
    assert abs(intent_turn.yaw_rate_dps) >= 140.0
    assert intent_turn.yaw_rate_dps < 0.0
    assert intent_turn.move_y == 0.30
    assert intent_turn.sprint is False

    # Brief heading dropout reuses cached heading within 0.6s
    ws_drop = WorldState(ts_mono=2.3, epoch_id=1, heading_deg=None, marker_angle_deg=70.0, depth_sectors=None)
    intent_cached, _ = servo.compute_intent(sg_nav, ws_drop, now_mono=2.3)
    assert intent_cached is not None and intent_cached.yaw_rate_dps < -100.0

    # Aligned heading -> full sprint
    ws_aligned = WorldState(ts_mono=2.5, epoch_id=1, heading_deg=50.0, marker_angle_deg=70.0, depth_sectors=None)
    intent_go, _ = servo.compute_intent(sg_nav, ws_aligned, now_mono=2.5)
    assert intent_go is not None and intent_go.move_y == 1.0 and intent_go.sprint is True


def test_s1_combat_lockon_and_loot_pickup_filter() -> None:
    from src.capture.screen import WindowRect

    cfg = load_config("config.yaml")
    stepper = CombatStepper(profiles_dir=cfg.combat_profiles_path, profile_name="default")
    servo = VisualServo(combat_stepper=stepper, ocr=PickupOCR(enabled=False))

    sg_combat = Subgoal(op="COMBAT", args={"mode": "engage"}, epoch_id=1, created_ts=0.0, ttl_sec=10.0)
    ws_right = WorldState(ts_mono=1.0, epoch_id=1, enemy_hp_present=True, enemy_hp_x_norm=800)
    intent_r, _ = servo.compute_intent(sg_combat, ws_right, now_mono=1.0)
    assert intent_r is not None and intent_r.yaw_rate_dps > 40.0

    # YOLO-World enemy box lock-on when red HP bar is hidden behind shield
    ws_det = WorldState(
        ts_mono=1.1,
        epoch_id=1,
        enemy_hp_present=False,
        enemy_hp_x_norm=None,
        detections=(DetectionBox("enemy", 0.85, 700, 320, 860, 560),),
    )
    intent_det, _ = servo.compute_intent(sg_combat, ws_det, now_mono=1.1)
    assert intent_det is not None and intent_det.yaw_rate_dps > 40.0

    # LOOT op taps F immediately when valid drop is present, otherwise sweeps
    sg_loot = Subgoal(op="LOOT", args={}, epoch_id=1, created_ts=0.0, ttl_sec=5.0)
    ws_drop = WorldState(ts_mono=2.0, epoch_id=1, interact_items=("地脉的旧枝",))
    intent_drop, _ = servo.compute_intent(sg_loot, ws_drop, now_mono=2.0)
    assert intent_drop is not None and "f" in intent_drop.tap_keys

    ws_empty = WorldState(ts_mono=2.2, epoch_id=1, interact_items=())
    intent_sweep, _ = servo.compute_intent(sg_loot, ws_empty, now_mono=2.2)
    assert intent_sweep is not None and intent_sweep.move_y > 0.0 and intent_sweep.yaw_rate_dps > 0.0

    # OCR noise filtering in S1PerceptionThread
    bus = RuntimeBus()
    rect = WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)
    img = np.full((720, 1280, 3), (55, 65, 55), dtype=np.uint8)
    img[672:684, 540:740] = (50, 220, 120)
    for y1r, y2r in ((0.270, 0.282), (0.358, 0.370), (0.445, 0.457)):
        img[int(720 * y1r) : int(720 * y2r), int(1280 * 0.876) : int(1280 * 0.912)] = (60, 210, 110)
    bus.push_frame(FramePacket(frame_id=1, ts_mono=1.0, bgr=img, window_rect=rect))

    s1 = S1PerceptionThread(
        bus=bus,
        game_config=cfg.game,
        servo_logic=VisualServo(stepper, ocr=PickupOCR(enabled=True)),
        ocr=PickupOCR(enabled=True, ocr_fn=lambda _c: ["丨", "店", "123"]),
    )
    s1.step_once(now_mono=1.0)
    assert bus.pickup_count == 0
    s1.ocr = PickupOCR(enabled=True, ocr_fn=lambda _c: ["地脉的旧枝"])
    s1._tick_idx = 10
    s1.step_once(now_mono=2.0)
    assert bus.pickup_count == 1


def test_domain_door_excluded_from_world_map_waypoints() -> None:
    import cv2
    from src.nav.screen_state import find_world_map_waypoints

    img = np.full((720, 1280, 3), (95, 130, 95), dtype=np.uint8)
    cv2.circle(img, (480, 360), 11, (245, 245, 245), -1)
    cv2.circle(img, (480, 360), 5, (235, 185, 35), -1)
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
        for dx, dy in ((782, 256), (589, 228), (489, 206)):
            assert all(abs(wx - dx) > 15 or abs(wy - dy) > 15 for wx, wy in rwps)
        assert len(rwps) >= 6

