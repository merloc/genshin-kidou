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
