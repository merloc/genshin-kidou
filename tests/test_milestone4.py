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
