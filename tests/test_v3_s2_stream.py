"""Unit tests for v3.0 M7: CompactDSL, WorkingMemory, MaterialKnowledgeBase, QuasiStreamBrain, BetterGI bridge, and HUD Barge-in."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np

from src.config import BackendConfig, HudConfig, S2Config
from src.runtime.bus import RuntimeBus
from src.runtime.types import ExecutionFeedback, FramePacket, WorldState
from src.s0.capture_thread import make_synthetic_captured_frame
from src.s2.knowledge import MaterialKnowledgeBase
from src.s2.memory import WorkingMemory
from src.s2.protocol import parse_compact_dsl
from src.s2.quasi_stream import QuasiStreamBrain
from src.bridge.bgi_http_server import BgiBridgeServer
from src.ui.hud import HudOverlay


def test_compact_dsl_strips_think_and_supports_json_fallback() -> None:
    raw = '<think>let me check the cliff and player heading</think>\nNAV bearing=120 sprint=1 bias=left ttl=3.0'
    cmd = parse_compact_dsl(raw, epoch_id=3, base_frame_ts=12.5)
    assert cmd.op == "NAV"
    assert cmd.args["bearing"] == 120
    assert cmd.args["sprint"] is True
    assert cmd.args["bias"] == "left"
    assert cmd.args["ttl"] == 3.0
    assert cmd.epoch_id == 3

    click_lbl = parse_compact_dsl('```dsl\nUI_CLICK "冒险之证讨伐标签"\n```')
    assert click_lbl.op == "UI_CLICK" and click_lbl.args["target"] == "冒险之证讨伐标签"

    click_xy = parse_compact_dsl("UI_CLICK 150 495")
    assert click_xy.op == "UI_CLICK" and click_xy.args["x"] == 150 and click_xy.args["y"] == 495

    jcmd = parse_compact_dsl('{"op":"APPROACH","args":{"target":"清心","ttl":5}}')
    assert jcmd.op == "APPROACH" and jcmd.args["target"] == "清心"

    # Malformed garbage safely defaults to NOOP
    bad = parse_compact_dsl("sorry I cannot help with that right now")
    assert bad.op == "NOOP"


def test_working_memory_compaction_and_knowledge_base(tmp_path: Path) -> None:
    mem = WorkingMemory(max_history_frames=2, compact_every_steps=4)
    for i in range(5):
        mem.add_event(f"dsl:NAV bearing={i*10}")
    assert len(mem.summaries) >= 1
    mem.add_feedback(ExecutionFeedback(epoch_id=2, ts_mono=1.0, pickup_confirmed=["清心"]))
    ctx = mem.render_prompt_context()
    assert "Memory:" in ctx
    assert mem.pickups == 1

    # Knowledge base built-ins + external BetterGI JSON import
    route_file = tmp_path / "custom_flower.json"
    route_file.write_text(
        json.dumps({"material": "琉璃百合", "teleport_hint": "璃月港锚点"}, ensure_ascii=False),
        encoding="utf-8",
    )
    kb = MaterialKnowledgeBase(tmp_path)
    assert "庆云顶锚点" in kb.format_hint("收集 10 朵清心")
    assert "璃月港锚点" in kb.format_hint("采集琉璃百合")


def test_quasi_stream_local_qwen_stale_drop_and_barge_in() -> None:
    bus = RuntimeBus()
    ollama_cfg = BackendConfig(
        name="ollama",
        base_url="http://127.0.0.1:11470/v1",
        model="qwen3-vl:4b",
        api_key_env="",
        default_api_key="ollama",
    )
    s2_cfg = S2Config(
        local_frame_size=(640, 360),
        min_interval_sec=0.5,
        max_idle_sec=2.0,
        motion_gate_threshold=2.0,
    )

    frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
    cap = make_synthetic_captured_frame(frame)
    bus.push_frame(FramePacket(frame_id=1, ts_mono=1.0, bgr=frame, window_rect=cap.window_rect, motion_score=5.0))
    bus.set_world_state(WorldState(ts_mono=1.0, epoch_id=1, heading_deg=15.0))

    seen_shapes = []

    def _fake_infer(imgs, prompt):
        seen_shapes.append([im.shape[:2] for im in imgs])
        assert "Goal: 收集 10 朵清心" in prompt
        return ('<think>heading north</think>\nNAV bearing=45 sprint=1 ttl=4.0', 100, 12, 0.4)

    brain = QuasiStreamBrain(
        bus=bus,
        s2_config=s2_cfg,
        goal_text="收集 10 朵清心",
        backend_config=ollama_cfg,
        infer_fn=_fake_infer,
    )
    # 1. Local Qwen uses single 640x360 frame (360, 640)
    cmd = brain.step_once(now_mono=1.0)
    assert cmd is not None and cmd.op == "NAV"
    assert seen_shapes[0] == [(360, 640)]
    assert bus.get_subgoal() is not None and bus.get_subgoal().op == "NAV"

    # 2. Motion gate skips static frame inside idle window
    bus.push_frame(FramePacket(frame_id=2, ts_mono=1.8, bgr=frame, window_rect=cap.window_rect, motion_score=0.1))
    assert brain.step_once(now_mono=1.8) is None

    # 3. Stale in-flight HTTP response MUST be dropped when epoch bumps mid-call
    def _stale_infer(_imgs, _prompt):
        bus.bump_epoch("human_override:mid_flight")
        return ("NAV bearing=180 sprint=1 ttl=4.0", 50, 8, 0.9)

    brain._infer_fn = _stale_infer
    assert brain.step_once(now_mono=5.0) is None
    assert bus.dropped_stale_count >= 1

    # 4. Barge-in wakes immediately even within min_interval
    def _barge_infer(_imgs, prompt):
        assert "往左边绕" in prompt
        return ("NAV bearing=90 bias=left sprint=1 ttl=4.0", 60, 10, 0.3)

    brain._infer_fn = _barge_infer
    bus.post_user_message("往左边绕")
    cmd2 = brain.step_once(now_mono=5.1)
    assert cmd2 is not None and cmd2.args.get("bias") == "left"


def test_bgi_bridge_http_queue_and_mutex() -> None:
    locks = []
    srv = BgiBridgeServer(
        host="127.0.0.1",
        port=0,
        on_lock_change=lambda locked, note: locks.append((locked, note)),
    )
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
            enq = json.loads(r.read().decode("utf-8"))
        tid = enq["task"]["id"]

        with urllib.request.urlopen(f"{base}/poll", timeout=3) as r:
            polled = json.loads(r.read().decode("utf-8"))
        assert polled["task"]["id"] == tid
        assert srv.is_locked

        # While locked, second poll returns None
        with urllib.request.urlopen(f"{base}/poll", timeout=3) as r:
            assert json.loads(r.read().decode("utf-8"))["task"] is None

        done_req = urllib.request.Request(
            f"{base}/complete",
            data=json.dumps({"id": tid, "ok": True, "note": "ok"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(done_req, timeout=3) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True
        assert not srv.is_locked
        assert locks[0][0] is True and locks[-1][0] is False
    finally:
        srv.stop()


def test_hud_v3_snapshot_and_barge_in() -> None:
    bus = RuntimeBus()
    hud = HudOverlay(
        hud_config=HudConfig(),
        task_title="v3 test",
        headless=True,
        enable_barge_in=True,
        on_user_message=bus.post_user_message,
    )
    hud.update(epoch_id=4, s1_fps=12.5, pickup_count=3, vram_free_gb=4.8)
    assert hud.submit_user_message("左转避开悬崖")
    snap = hud.snapshot()
    assert snap.epoch_id == 4
    assert snap.s1_fps == 12.5
    assert snap.pickup_count == 3
    assert snap.vram_free_gb == 4.8
    assert snap.preempted is True
    assert snap.mode_badge == "PREEMPTED"
    assert bus.epoch_id == 2
    assert bus.drain_user_messages() == ["左转避开悬崖"]


def test_ollama_native_no_think_chat_and_clean_protocol_ops() -> None:
    import io
    from unittest.mock import patch
    from src.s2.protocol import VALID_OPS
    from src.s2.quasi_stream import _ollama_native_chat_url

    # Business state machine ops MUST stay removed from S2 CompactDSL
    assert "TRACK" not in VALID_OPS
    assert "TELEPORT" not in VALID_OPS
    assert "REVIVE" not in VALID_OPS
    assert "LOOT" in VALID_OPS
    assert parse_compact_dsl("LOOT ttl=5.0").op == "LOOT"

    assert _ollama_native_chat_url("http://127.0.0.1:11470/v1") == "http://127.0.0.1:11470/api/chat"
    assert _ollama_native_chat_url("http://127.0.0.1:11470") == "http://127.0.0.1:11470/api/chat"

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            self.close()

    bus = RuntimeBus()
    bcfg = BackendConfig(
        name="ollama",
        base_url="http://127.0.0.1:11470/v1",
        model="qwen3-vl:4b",
        api_key_env="",
        default_api_key="ollama",
    )
    brain = QuasiStreamBrain(bus=bus, s2_config=S2Config(), goal_text="刷深渊法师", backend_config=bcfg)
    assert not hasattr(brain, "fast_policy")
    assert not hasattr(brain, "on_skill")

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
        return _FakeResp(json.dumps(resp).encode("utf-8"))

    with patch("src.s2.quasi_stream.urllib.request.urlopen", side_effect=_fake_urlopen):
        text, p_tok, c_tok, lat = brain._call_ollama_native([frm], "test prompt")

    assert captured["url"] == "http://127.0.0.1:11470/api/chat"
    assert captured["body"]["think"] is False
    assert captured["body"]["options"]["num_predict"] == 48
    assert captured["body"]["messages"][-1] == {"role": "assistant", "content": "<think>\n\n</think>\n"}
    assert text == "NAV bearing=240 sprint=1 ttl=5.0"
    assert p_tok == 320 and c_tok == 12 and lat >= 0.0

