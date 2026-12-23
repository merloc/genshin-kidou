"""Unit tests for Milestone 4: HUD overlay & RTX 4070 Ti / multi-backend benchmark."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from src.brain.benchmark import (
    GpuStatus,
    OllamaStatus,
    build_synthetic_benchmark_frame,
    parse_nvidia_smi_csv,
    probe_ollama,
    run_backend_benchmark,
)
from src.brain.client import BrainDecision
from src.brain.tools import ParsedToolCall
from src.capture.screen import WindowRect
from src.config import HudConfig, load_config
from src.ui.hud import HudEventBridge, HudOverlay, norm_to_screen_point


def test_hud_config_loaded_from_yaml() -> None:
    cfg = load_config("config.yaml")
    assert isinstance(cfg.hud, HudConfig)
    assert cfg.hud.enabled_by_default is False
    assert 0.35 <= cfg.hud.alpha <= 1.0
    assert cfg.hud.width == 380
    assert cfg.hud.position == "top_right"
    assert cfg.hud.click_reticle is True
    assert cfg.hud.oculus_beep is True


def test_norm_to_screen_point_mapping() -> None:
    rect = WindowRect(hwnd=1, title="原神", left=100, top=200, width=1001, height=501)
    assert norm_to_screen_point(0, 0, rect) == (100, 200)
    assert norm_to_screen_point(500, 500, rect) == (600, 450)
    assert norm_to_screen_point(1000, 1000, rect) == (1100, 700)
    # Out-of-range inputs are clamped cleanly
    assert norm_to_screen_point(-50, 1500, rect) == (100, 700)


def test_hud_headless_state_updates_and_event_bridge() -> None:
    hud = HudOverlay(
        hud_config=HudConfig(oculus_beep=False),
        task_title="测试任务",
        backend_label="volcengine",
        headless=True,
    )
    collected: list[str] = []
    bridge = HudEventBridge(hud=hud, console_cb=collected.append)

    with hud:
        bridge.handle_event("[航点 1/3] 追踪黄色讨伐标前进中")
        assert hud.snapshot().mode_badge == "NAV"

        bridge.handle_event("触发自动战斗: default")
        assert hud.snapshot().mode_badge == "COMBAT"

        bridge.handle_event("[R1 S1] click_ui(500, 620) -> ok (0.65s, ¥0.0015)")
        snap = hud.snapshot()
        assert snap.mode_badge == "VLM"
        assert snap.progress == "R1 S1"
        assert snap.vlm_calls == 1
        assert abs(snap.cost_cny - 0.0015) < 1e-6
        assert snap.click_marker is not None
        assert snap.click_marker[:2] == (500, 620)

        bridge.handle_event("[R1 S2] press_key(f) -> ok (0.50s, ¥0.0010)")
        bridge.handle_event("✨ 顺路发现疑似神瞳白星！(方位 30°, 距离比 0.65)")
        snap2 = hud.snapshot()
        assert snap2.mode_badge == "ALERT"
        assert "神瞳" in snap2.alert_text
        assert snap2.vlm_calls == 2
        assert abs(snap2.cost_cny - 0.0025) < 1e-6
        # History is capped at 4 latest entries
        assert len(snap2.history) == 4
        assert len(collected) == 5


def test_parse_nvidia_smi_output_and_4070ti_budget() -> None:
    gpu_ok = parse_nvidia_smi_csv("NVIDIA GeForce RTX 4070 Ti, 12282, 1874, 10123\n")
    assert gpu_ok is not None
    assert gpu_ok.name == "NVIDIA GeForce RTX 4070 Ti"
    assert gpu_ok.total_mib == 12282
    assert gpu_ok.free_mib == 10123
    ok, msg = gpu_ok.assess_qwen3_vl_4b()
    assert ok is True
    assert "qwen3-vl:4b" in msg

    gpu_tight = GpuStatus(name="NVIDIA GeForce RTX 4070 Ti", total_mib=12282, used_mib=9000, free_mib=3282)
    ok_tight, msg_tight = gpu_tight.assess_qwen3_vl_4b()
    assert ok_tight is False
    assert "空闲仅" in msg_tight


class _FakeHttpResp(io.BytesIO):
    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def test_probe_ollama_status_mocked() -> None:
    # 1. Service running with target model
    payload_ready = json.dumps({"models": [{"name": "qwen3-vl:4b"}]}).encode("utf-8")
    with patch("src.brain.benchmark.shutil.which", return_value="ollama"), patch(
        "src.brain.benchmark.urllib.request.urlopen",
        return_value=_FakeHttpResp(payload_ready),
    ):
        st = probe_ollama("http://127.0.0.1:11470/v1", "qwen3-vl:4b")
        assert st.cli_installed is True
        assert st.service_running is True
        assert st.target_model_ready is True

    # 2. Service running without target model
    payload_other = json.dumps({"models": [{"name": "llama3:8b"}]}).encode("utf-8")
    with patch("src.brain.benchmark.shutil.which", return_value="ollama"), patch(
        "src.brain.benchmark.urllib.request.urlopen",
        return_value=_FakeHttpResp(payload_other),
    ):
        st = probe_ollama("http://127.0.0.1:11470/v1", "qwen3-vl:4b")
        assert st.service_running is True
        assert st.target_model_ready is False
        assert "ollama pull qwen3-vl:4b" in st.install_hint

    # 3. Service unreachable & CLI missing
    with patch("src.brain.benchmark.shutil.which", return_value=None), patch(
        "src.brain.benchmark.urllib.request.urlopen",
        side_effect=OSError("connection refused"),
    ):
        st = probe_ollama("http://127.0.0.1:11470/v1", "qwen3-vl:4b")
        assert st.cli_installed is False
        assert st.service_running is False
        assert st.target_model_ready is False
        assert "winget install Ollama.Ollama" in st.install_hint


def test_run_backend_benchmark_mixed_success_and_skip(tmp_path: Path, monkeypatch) -> None:
    cfg = load_config("config.yaml")
    monkeypatch.setenv("VOLCENGINE_API_KEY", "test-volc-key")
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)

    class _FakeClient:
        def __init__(self, bcfg) -> None:
            self.bcfg = bcfg

        def decide_from_frame(self, **kwargs) -> BrainDecision:
            if self.bcfg.name == "volcengine":
                return BrainDecision(
                    backend_name="volcengine",
                    model=self.bcfg.model,
                    content="Click Retry button",
                    tool_calls=[ParsedToolCall(name="click_ui", arguments={"x": 500, "y": 550})],
                    prompt_tokens=1500,
                    completion_tokens=80,
                    latency_sec=0.80,
                    estimated_cost_cny=0.00182,
                    image_bytes=42000,
                    used_json_fallback=False,
                )
            return BrainDecision(
                backend_name="ollama",
                model=self.bcfg.model,
                content="Local qwen3-vl decision",
                tool_calls=[ParsedToolCall(name="click_ui", arguments={"x": 505, "y": 548})],
                prompt_tokens=1400,
                completion_tokens=70,
                latency_sec=1.15,
                estimated_cost_cny=0.0,
                image_bytes=42000,
                used_json_fallback=True,
            )

    frame = build_synthetic_benchmark_frame(1280, 720)
    assert frame.shape == (720, 1280, 3)

    report = run_backend_benchmark(
        cfg=cfg,
        frame_bgr=frame,
        backend_names=["volcengine", "opencode", "ollama"],
        rounds=2,
        image_source="synthetic",
        client_factory=_FakeClient,
        ollama_probe=OllamaStatus(
            cli_installed=True,
            service_running=True,
            available_models=["qwen3-vl:4b"],
            target_model="qwen3-vl:4b",
            target_model_ready=True,
            install_hint="ok",
        ),
        gpu_status=GpuStatus("NVIDIA GeForce RTX 4070 Ti", 12282, 2000, 10282),
        output_dir=tmp_path / "bench",
    )

    by_name = {r.backend_name: r for r in report.rows}
    assert by_name["volcengine"].status == "ok"
    assert by_name["volcengine"].tool_valid_rate == 1.0
    assert by_name["volcengine"].first_tool == "click_ui"
    assert abs(by_name["volcengine"].est_cost_100_calls_cny - 0.182) < 1e-4
    assert abs(by_name["volcengine"].est_cost_per_hour_cny - 0.546) < 1e-4

    assert by_name["opencode"].status == "skipped"
    assert "OPENCODE_API_KEY" in by_name["opencode"].note

    assert by_name["ollama"].status == "ok"
    assert by_name["ollama"].cost_per_call_cny == 0.0
    assert by_name["ollama"].used_json_fallback is True

    assert (report.report_dir / "report.json").exists()
    assert (report.report_dir / "report.md").exists()
    md_text = (report.report_dir / "report.md").read_text(encoding="utf-8")
    assert "volcengine" in md_text
    assert "RTX 4070 Ti" in md_text


def test_auto_select_backend_with_available_key(monkeypatch) -> None:
    monkeypatch.setattr("src.config.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.delenv("KIDOU_BACKEND", raising=False)
    monkeypatch.setenv("VOLCENGINE_API_KEY", "")
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-test-opencode")

    cfg = load_config("config.yaml")
    assert cfg.active_backend == "opencode"

    monkeypatch.setenv("KIDOU_BACKEND", "volcengine")
    cfg_override = load_config("config.yaml")
    assert cfg_override.active_backend == "volcengine"


def test_detect_monster_badge_marker_synthetic() -> None:
    import cv2
    import numpy as np

    from src.nav.minimap import detect_yellow_tracking_marker

    mm = np.full((166, 166, 3), (80, 120, 110), dtype=np.uint8)
    # Bright white diamond teleport waypoint near North (angle ~0 deg)
    diamond = np.array([[83, 18], [91, 28], [83, 38], [75, 28]], dtype=np.int32)
    cv2.fillPoly(mm, [diamond], (250, 250, 250))

    # White-rimmed dark-interior circular monster badge near West (angle ~270 deg)
    cv2.circle(mm, (38, 83), 11, (245, 245, 245), -1)
    cv2.circle(mm, (38, 83), 9, (55, 38, 42), -1)
    cv2.circle(mm, (38, 83), 4, (245, 245, 245), -1)

    det = detect_yellow_tracking_marker(mm)
    assert det is not None
    assert 255.0 <= det.angle_deg <= 285.0


def test_has_enemy_hp_hint_rejects_vertical_glow() -> None:
    import numpy as np

    from src.tasks.domain_detectors import has_enemy_hp_hint

    frame = np.full((720, 1280, 3), (35, 35, 40), dtype=np.uint8)
    # Tall vertical glowing rune/pillar (should NOT trigger HP hint)
    frame[220:390, 620:655] = (10, 20, 245)
    assert has_enemy_hp_hint(frame) is False

    # Horizontal red enemy HP strip (SHOULD trigger HP hint)
    frame2 = np.full((720, 1280, 3), (35, 35, 40), dtype=np.uint8)
    frame2[220:230, 560:640] = (10, 10, 240)
    assert has_enemy_hp_hint(frame2) is True


def test_volcengine_thinking_disabled_config() -> None:
    cfg = load_config("config.yaml")
    assert cfg.backends["volcengine"].thinking == "disabled"
    assert cfg.game.vlm_width == 960
    assert cfg.game.vlm_height == 540


def test_classify_hunt_screen_synthetic() -> None:
    import numpy as np

    from src.nav.screen_state import classify_hunt_screen

    # 1. Teleport popup
    tp = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
    tp[250:615, 970:1245] = (230, 238, 244)  # cream BGR
    tp[650:690, 995:1230] = (95, 88, 78)  # dark slate button
    assert classify_hunt_screen(tp) == "map_teleport_popup"

    # 2. Handbook
    hb = np.full((720, 1280, 3), (30, 35, 40), dtype=np.uint8)
    hb[155:520, 690:1050] = (225, 236, 245)  # cream page
    hb[542:582, 892:1040] = (95, 86, 76)  # dark 追踪 button
    assert classify_hunt_screen(hb) == "handbook"

    # 3. Overworld (green HP bar)
    ow = np.full((720, 1280, 3), (60, 70, 50), dtype=np.uint8)
    ow[672:684, 540:740] = (50, 220, 120)  # bright green HP strip in BGR
    assert classify_hunt_screen(ow) == "overworld"

    # 4. Paimon menu (warm banner on top-left)
    pm = np.full((720, 1280, 3), (50, 50, 60), dtype=np.uint8)
    pm[20:180, 80:480] = (40, 115, 235)  # warm orange-red banner in BGR
    assert classify_hunt_screen(pm) == "paimon_menu"


def test_world_hunt_hybrid_five_camps_fast_path(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    from src.brain.cost import CostTracker
    from src.capture.screen import CapturedFrame, WindowRect
    from src.combat import CombatRunResult
    from src.config import ControlConfig, WorldHuntConfig
    from src.control import ActionPrimitives, SafetyGuard, WinInputDriver
    from src.nav.tracker import TrackingResult
    from src.tasks.world_hunt import WorldHuntTask

    cfg = load_config("config.yaml")
    safety = SafetyGuard(stop_key="f12")
    driver = WinInputDriver(safety=safety, dry_run=True)
    rect = WindowRect(hwnd=1, title="原神", left=0, top=0, width=1280, height=720)
    primitives = ActionPrimitives(
        driver=driver,
        control_config=ControlConfig(click_jitter_px=0, action_delay_ms_min=1, action_delay_ms_max=2),
        window_rect_provider=lambda: rect,
    )

    def _make_ow(with_badge: bool) -> np.ndarray:
        img = np.full((720, 1280, 3), (55, 70, 55), dtype=np.uint8)
        img[672:684, 540:740] = (50, 220, 120)  # green active HP bar
        # Draw 3 alive off-field party mini HP bars so death guard sees a full living party
        for y1r, y2r in ((0.270, 0.282), (0.358, 0.370), (0.445, 0.457)):
            img[int(720 * y1r) : int(720 * y2r), int(1280 * 0.875) : int(1280 * 0.912)] = (
                60,
                210,
                110,
            )
        if with_badge:
            # Draw white-rimmed dark monster badge inside minimap ROI
            cv2.circle(img, (75, 92), 11, (245, 245, 245), -1)
            cv2.circle(img, (75, 92), 9, (50, 38, 40), -1)
            cv2.circle(img, (75, 92), 4, (245, 245, 245), -1)
        return img

    def _make_hb() -> np.ndarray:
        img = np.full((720, 1280, 3), (30, 35, 40), dtype=np.uint8)
        img[155:520, 690:1050] = (225, 236, 245)
        img[542:582, 892:1040] = (95, 86, 76)
        return img

    def _make_map() -> np.ndarray:
        img = np.full((720, 1280, 3), (95, 130, 95), dtype=np.uint8)
        # 3 blue teleport waypoints
        for wx, wy in ((560, 420), (420, 360), (760, 300)):
            cv2.circle(img, (wx, wy), 11, (245, 245, 245), -1)
            cv2.circle(img, (wx, wy), 5, (230, 195, 40), -1)
        # 1 monster badge near (560, 420)
        cv2.circle(img, (600, 405), 16, (245, 245, 245), -1)
        cv2.circle(img, (600, 405), 13, (45, 35, 38), -1)
        cv2.circle(img, (600, 405), 5, (245, 245, 245), -1)
        return img

    def _make_tp() -> np.ndarray:
        img = np.full((720, 1280, 3), (40, 45, 50), dtype=np.uint8)
        img[250:615, 970:1245] = (230, 238, 244)
        img[650:690, 995:1230] = (95, 88, 78)
        return img

    class _SimCapturer:
        def __init__(self) -> None:
            self.seq = [_make_ow(False), _make_hb()]
            for _ in range(5):
                self.seq.extend([_make_map(), _make_tp(), _make_ow(True), _make_ow(False)])
            self.idx = 0

        def capture_game(self, fallback_fullscreen: bool = False) -> CapturedFrame:
            img = self.seq[min(self.idx, len(self.seq) - 1)]
            self.idx += 1
            return CapturedFrame(
                raw_bgr=img, target_bgr=img, window_rect=rect, timestamp=0.0, backend_used="sim"
            )

    class _FakeNav:
        def follow_tracking_marker(self, max_seconds=22.0, sprint=True, stop_on_enemy=True):
            return TrackingResult(
                status="arrived",
                elapsed_sec=0.1,
                steps_taken=2,
                last_marker_dist=0.22,
                oculus_detected=False,
                enemy_detected=True,
                note="arrived",
            )

    class _FakeCombat:
        def run_loop(self, profile_name: str, duration_sec: float = 12.0):
            return CombatRunResult(
                profile_name=profile_name, elapsed_sec=0.1, cycles_completed=1, steps_executed=4
            )

    class _FakeBrain:
        def __init__(self) -> None:
            self.cost_tracker = CostTracker(0.0, 0.0)

        def decide_from_frame(self, **kwargs) -> BrainDecision:
            self.cost_tracker.record(100, 20, 0.2)
            return BrainDecision(
                backend_name="ollama",
                model="qwen3-vl:4b",
                content="click 追踪",
                tool_calls=[ParsedToolCall(name="click_ui", arguments={"x": 750, "y": 780})],
                prompt_tokens=100,
                completion_tokens=20,
                latency_sec=0.2,
                estimated_cost_cny=0.0,
                image_bytes=1000,
            )

    task = WorldHuntTask(
        app_config=cfg,
        hunt_config=WorldHuntConfig(
            target_monster="深渊法师",
            target_camps=5,
            max_steps_per_camp=15,
            max_total_steps=60,
            max_cost_cny=1.0,
            save_debug_frames=False,
        ),
        capturer=_SimCapturer(),
        primitives=primitives,
        combat_runner=_FakeCombat(),
        navigator=_FakeNav(),
        brain_client=_FakeBrain(),
        enable_fast_path=True,
        log_dir=tmp_path / "hunt5",
    )
    report = task.run()
    assert report.camps_cleared == 5
    assert report.vlm_calls == 1
    assert report.combat_runs == 5
    assert report.nav_runs == 5


def test_count_dead_party_members_synthetic() -> None:
    import numpy as np

    from src.nav.screen_state import count_dead_party_members

    def _ow_with_alive(n_off_field: int) -> np.ndarray:
        img = np.full((720, 1280, 3), (55, 65, 55), dtype=np.uint8)
        img[672:684, 540:740] = (50, 220, 120)  # bottom-center active HP bar
        bands = [(0.270, 0.282), (0.358, 0.370), (0.445, 0.457)]
        for i in range(n_off_field):
            y1, y2 = int(720 * bands[i][0]), int(720 * bands[i][1])
            img[y1:y2, int(1280 * 0.875) : int(1280 * 0.912)] = (60, 210, 110)
        return img

    assert count_dead_party_members(_ow_with_alive(3)) == 0
    assert count_dead_party_members(_ow_with_alive(2)) == 1
    assert count_dead_party_members(_ow_with_alive(1)) == 2


def test_ollama_base_url_follows_env_and_default(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert load_config("config.yaml").get_backend("ollama").base_url == "http://127.0.0.1:11470/v1"

    cases = [
        ("127.0.0.1:11470", "http://127.0.0.1:11470/v1"),
        ("http://127.0.0.1:11488/", "http://127.0.0.1:11488/v1"),
        ("0.0.0.0:11470", "http://127.0.0.1:11470/v1"),
        (":11470", "http://127.0.0.1:11470/v1"),
        ("http://127.0.0.1:11470/v1", "http://127.0.0.1:11470/v1"),
    ]
    for raw_host, expected in cases:
        monkeypatch.setenv("OLLAMA_HOST", raw_host)
        assert load_config("config.yaml").get_backend("ollama").base_url == expected
