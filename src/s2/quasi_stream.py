"""Track A quasi-streaming S2 planner: local Qwen3-VL-4B plain-text DSL first, cloud multi-frame ready."""

from __future__ import annotations

import base64
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable
from urllib.parse import urlparse

import cv2
import numpy as np

from src.brain.client import resize_for_vlm
from src.brain.cost import CostTracker
from src.brain.prompts import STREAM_S2_DSL_PROMPT
from src.capture.screen import encode_jpeg_base64
from src.config import BackendConfig, S2Config
from src.runtime.bus import RuntimeBus
from src.runtime.types import ExecutionFeedback, FramePacket, Subgoal, WorldState
from src.s2.base import CompactCommand
from src.s2.knowledge import MaterialKnowledgeBase
from src.s2.memory import WorkingMemory
from src.s2.protocol import parse_compact_dsl


def _ollama_native_chat_url(base_url: str) -> str:
    """Convert OpenAI-compatible Ollama base URL (e.g., http://127.0.0.1:11470/v1) to native /api/chat."""
    parsed = urlparse((base_url or "http://127.0.0.1:11470").strip())
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc or parsed.path.split("/")[0]
    return f"{scheme}://{netloc}/api/chat"


def format_world_state_summary(state: WorldState | None) -> str:
    if state is None:
        return "WorldState: unavailable"
    dets = ", ".join(f"{b.label}({b.conf:.2f}@{b.center_norm[0]},{b.center_norm[1]})" for b in state.detections[:4]) or "none"
    items = ", ".join(state.interact_items) if state.interact_items else "none"
    depth = (
        f"L={state.depth_sectors[0]:.2f} C={state.depth_sectors[1]:.2f} "
        f"R={state.depth_sectors[2]:.2f} cliff={state.depth_sectors[3]:.2f}"
        if state.depth_sectors is not None
        else "n/a"
    )
    return (
        f"epoch={state.epoch_id} screen={state.screen_state} loading={state.in_loading} "
        f"revive_modal={state.revive_modal_open} heading={state.heading_deg} "
        f"marker_ang={state.marker_angle_deg} marker_dist={state.marker_norm_dist} "
        f"enemy_hp={state.enemy_hp_present} enemy_x={state.enemy_hp_x_norm} "
        f"dead={state.party_dead_count} stuck={state.stuck_score:.2f} "
        f"depth=({depth}) dets=[{dets}] F_items=[{items}]"
    )


class QuasiStreamBrain:
    """Async REST quasi-streaming brain with motion gating, memory compaction, and 100% stale-epoch drop."""

    def __init__(
        self,
        bus: RuntimeBus,
        s2_config: S2Config,
        goal_text: str,
        backend_config: BackendConfig | None = None,
        brain_client: Any | None = None,
        cost_tracker: CostTracker | None = None,
        knowledge: MaterialKnowledgeBase | None = None,
        max_cost_cny: float = 2.0,
        max_steps: int = 80,
        infer_fn: Callable[[list[np.ndarray], str], tuple[str, int, int, float]] | None = None,
        on_command: Callable[[CompactCommand], None] | None = None,
        on_bgi_request: Callable[[str], bool] | None = None,
        on_skill: Callable[[CompactCommand], tuple[bool, str]] | None = None,
        extra_state_provider: Callable[[], str] | None = None,
        fast_policy: Callable[[WorldState], CompactCommand | None] | None = None,
    ) -> None:
        self.bus = bus
        self.s2_config = s2_config
        self.goal_text = goal_text
        self.backend_config = backend_config
        self.brain_client = brain_client
        self.cost_tracker = cost_tracker or CostTracker(
            price_per_1m_input_cny=backend_config.price_per_1m_input_cny if backend_config else 0.0,
            price_per_1m_output_cny=backend_config.price_per_1m_output_cny if backend_config else 0.0,
        )
        self.knowledge = knowledge or MaterialKnowledgeBase()
        self.memory = WorkingMemory(
            max_history_frames=0 if self.is_local_ollama else s2_config.history_frames,
            compact_every_steps=s2_config.compact_every_steps,
        )
        self.max_cost_cny = float(max_cost_cny)
        self.max_steps = max(1, int(max_steps))
        self._infer_fn = infer_fn
        self.on_command = on_command
        self.on_bgi_request = on_bgi_request
        self.on_skill = on_skill
        self.extra_state_provider = extra_state_provider
        self.fast_policy = fast_policy
        self.last_latency_sec: float = 0.0

        self._cmd_q: queue.Queue[CompactCommand] = queue.Queue()
        self._last_call_ts: float = -1e9
        self._steps_done: int = 0
        self._wait_until: float = 0.0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_local_ollama(self) -> bool:
        return self.backend_config is not None and self.backend_config.name.lower() == "ollama"

    def push_frame(self, frame: FramePacket, state: WorldState) -> None:
        self.bus.push_frame(frame)
        self.bus.set_world_state(state)

    def push_user_message(self, text: str, epoch_id: int) -> None:
        self.memory.add_event(f"user@{epoch_id}:{text}")
        self.bus.user_messages.put(text)
        self.bus.wakeup_event.set()

    def push_feedback(self, fb: ExecutionFeedback) -> None:
        self.memory.add_feedback(fb)
        self.bus.push_feedback(fb)

    def poll_command(self) -> CompactCommand | None:
        try:
            return self._cmd_q.get_nowait()
        except queue.Empty:
            return None

    def _call_ollama_native(
        self,
        frames_bgr: list[np.ndarray],
        user_prompt: str,
    ) -> tuple[str, int, int, float]:
        """Fast ~0.15s native Ollama /api/chat call bypassing qwen3-vl:4b thinking chain via empty-think prefill."""
        assert self.backend_config is not None
        url = _ollama_native_chat_url(self.backend_config.base_url)
        b64_images: list[str] = []
        for frm in frames_bgr:
            ok, buf = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                b64_images.append(base64.b64encode(buf.tobytes()).decode("ascii"))
        payload = {
            "model": self.backend_config.model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.1, "num_predict": 48},
            "messages": [
                {"role": "system", "content": STREAM_S2_DSL_PROMPT},
                {"role": "user", "content": user_prompt, "images": b64_images},
                {"role": "assistant", "content": "<think>\n\n</think>\n"},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        timeout = max(5.0, float(self.backend_config.timeout_sec or 30.0))
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latency = time.perf_counter() - t0
        msg = data.get("message") or {}
        text = str(msg.get("content") or "").strip()
        p_tok = int(data.get("prompt_eval_count") or 0)
        c_tok = int(data.get("eval_count") or 0)
        return (text, p_tok, c_tok, latency)

    def _call_model_default(
        self,
        frames_bgr: list[np.ndarray],
        user_prompt: str,
    ) -> tuple[str, int, int, float]:
        """Plain-text CompactDSL call: native no-think /api/chat for local Ollama, OpenAI-compat for cloud."""
        if self.is_local_ollama and self.backend_config is not None:
            try:
                text, p_tok, c_tok, lat = self._call_ollama_native(frames_bgr, user_prompt)
                if text:
                    return (text, p_tok, c_tok, lat)
            except (urllib.error.URLError, OSError, ValueError, KeyError):
                pass
        if self.brain_client is None:
            return ("NOOP", 0, 0, 0.0)
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for idx, frm in enumerate(frames_bgr):
            qual = 72 if idx < len(frames_bgr) - 1 else 78
            b64, _ = encode_jpeg_base64(frm, quality=qual)
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": STREAM_S2_DSL_PROMPT},
            {"role": "user", "content": content},
        ]
        max_tok = 1536 if self.is_local_ollama else 64
        kwargs: dict[str, Any] = {
            "model": self.brain_client.model,
            "messages": messages,
            "max_tokens": max_tok,
            "temperature": 0.1,
        }
        if self.backend_config is not None and self.backend_config.thinking:
            kwargs["extra_body"] = {"thinking": {"type": self.backend_config.thinking}}

        t0 = time.perf_counter()
        try:
            resp = self.brain_client.client.chat.completions.create(**kwargs)
        except Exception as exc:
            if "extra_body" in kwargs and any(k in str(exc).lower() for k in ("thinking", "extra_body")):
                clean = {k: v for k, v in kwargs.items() if k != "extra_body"}
                resp = self.brain_client.client.chat.completions.create(**clean)
            else:
                raise
        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        text = (msg.content or "").strip() if isinstance(msg.content, str) else ""
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        return (text, p_tok, c_tok, latency)

    def _should_trigger(
        self,
        now: float,
        frame: FramePacket,
        force_wake: bool,
    ) -> bool:
        if now < self._wait_until and not force_wake:
            return False
        elapsed = now - self._last_call_ts
        if force_wake:
            return True
        if elapsed < self.s2_config.min_interval_sec:
            return False
        if frame.motion_score >= self.s2_config.motion_gate_threshold:
            return True
        if elapsed >= self.s2_config.max_idle_sec:
            return True
        return False

    def step_once(self, now_mono: float | None = None, force: bool = False) -> CompactCommand | None:
        now = time.monotonic() if now_mono is None else now_mono
        if self.bus.bgi_locked or self.bus.done_reason:
            return None
        if self._steps_done >= self.max_steps:
            self.bus.done_reason = f"max_steps_reached({self.max_steps})"
            return None
        if self.max_cost_cny > 0 and self.cost_tracker.total_cost_cny >= self.max_cost_cny:
            self.bus.done_reason = f"budget_exceeded(¥{self.cost_tracker.total_cost_cny:.4f})"
            return None

        user_msgs = self.bus.drain_user_messages()
        for m in user_msgs:
            self.memory.add_event(f"user_barge_in:{m}")
        fbs = self.bus.drain_feedback()
        has_preempt = any(fb.preempted_by_human for fb in fbs)
        for fb in fbs:
            self.memory.add_feedback(fb)

        frame = self.bus.get_latest_frame()
        if frame is None:
            return None
        force_wake = force or bool(user_msgs) or has_preempt
        if not self._should_trigger(now, frame, force_wake=force_wake):
            return None

        state = self.bus.get_world_state()
        if state is not None and state.in_loading and not force_wake:
            return None

        req_epoch = self.bus.epoch_id
        self._last_call_ts = now

        # Build input image sequence: compact 640x360 single frame for local Qwen 4B,
        # or 2 history thumbnails + 960x540 current frame for cloud backends.
        if self.is_local_ollama:
            cur_img = resize_for_vlm(frame.bgr, self.s2_config.local_frame_size)
            imgs = [cur_img]
        else:
            hist = self.memory.get_history_frames()
            cur_img = resize_for_vlm(frame.bgr, self.s2_config.current_size)
            imgs = [*hist, cur_img]
            thumb = resize_for_vlm(frame.bgr, self.s2_config.history_size)
            self.memory.push_thumbnail(thumb)

        hint = self.knowledge.format_hint(self.goal_text)
        mem_ctx = self.memory.render_prompt_context()
        extra_state = ""
        if self.extra_state_provider is not None:
            try:
                extra_state = str(self.extra_state_provider() or "").strip()
            except Exception:
                extra_state = ""
        user_prompt = "\n".join(
            p
            for p in [
                f"Goal: {self.goal_text}",
                hint,
                format_world_state_summary(state),
                extra_state,
                mem_ctx,
                f"User interrupt: {user_msgs[-1]}" if user_msgs else "",
                "Reply with exactly 1 CompactDSL line.",
            ]
            if p
        )

        if self.fast_policy is not None and self._infer_fn is None and state is not None and not user_msgs and not has_preempt:
            fast_cmd = self.fast_policy(state)
            if fast_cmd is not None:
                self.last_latency_sec = 0.0
                self._steps_done += 1
                self.memory.add_event(f"fast:{fast_cmd.raw or fast_cmd.op}")
                self._cmd_q.put(fast_cmd)
                if self.on_command is not None:
                    self.on_command(fast_cmd)
                self._dispatch_command(fast_cmd, req_epoch)
                return fast_cmd

        if self._infer_fn is not None:
            raw_text, p_tok, c_tok, lat = self._infer_fn(imgs, user_prompt)
        else:
            raw_text, p_tok, c_tok, lat = self._call_model_default(imgs, user_prompt)

        self.last_latency_sec = lat
        self.cost_tracker.record(p_tok, c_tok, lat)
        self._steps_done += 1

        # 100% stale-response drop if epoch bumped while HTTP inference was in flight.
        if self.bus.epoch_id != req_epoch:
            self.bus.dropped_stale_count += 1
            self.memory.add_event(f"dropped_stale_epoch_{req_epoch}")
            return None

        cmd = parse_compact_dsl(raw_text, epoch_id=req_epoch, base_frame_ts=frame.ts_mono)
        # Guard against zero-think 4B models looping on APPROACH with nothing visible.
        if cmd.op == "APPROACH" and state is not None and not state.interact_items and not state.detections:
            cmd = CompactCommand(
                op="STEER",
                args={"dx": 65, "dy": 0, "dur": 0.5},
                raw="STEER dx=65 dur=0.5 (guarded from blind APPROACH)",
                epoch_id=req_epoch,
                base_frame_ts=frame.ts_mono,
            )
        self.memory.add_event(f"dsl:{cmd.raw or cmd.op}")
        self._cmd_q.put(cmd)
        if self.on_command is not None:
            self.on_command(cmd)
        self._dispatch_command(cmd, req_epoch)
        return cmd

    def _dispatch_command(self, cmd: CompactCommand, req_epoch: int) -> None:
        if cmd.op == "WAIT":
            self._wait_until = time.monotonic() + max(0.2, float(cmd.args.get("seconds", 1.0)))
        elif cmd.op == "DONE":
            self.bus.done_reason = str(cmd.args.get("reason", "done"))
        elif cmd.op == "ASK_BGI":
            path = str(cmd.args.get("path", "")).strip()
            self.bus.set_bgi_locked(True, f"path={path}")
            if self.on_bgi_request is not None and path:
                self.on_bgi_request(path)
        elif cmd.op in ("REVIVE", "TRACK", "TELEPORT") and self.on_skill is not None:
            ok, note = self.on_skill(cmd)
            self.memory.add_feedback(
                ExecutionFeedback(
                    epoch_id=self.bus.epoch_id,
                    ts_mono=time.monotonic(),
                    last_command=cmd.raw,
                    note=f"skill_{cmd.op.lower()}:ok={ok}:{note}",
                )
            )
            self.bus.wakeup_event.set()
        elif cmd.op not in ("NOOP",):
            ttl = float(cmd.args.get("ttl", 4.0))
            self.bus.set_subgoal(
                Subgoal(
                    op=cmd.op,
                    args=dict(cmd.args),
                    epoch_id=req_epoch,
                    created_ts=time.monotonic(),
                    ttl_sec=max(0.5, ttl),
                    raw=cmd.raw,
                )
            )

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="kidou-s2", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.bus.wakeup_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def _run(self) -> None:
        while not self._stop_event.is_set() and not self.bus.done_reason:
            try:
                self.step_once()
            except Exception as exc:
                self.memory.add_event(f"s2_err:{str(exc)[:60]}")
            self.bus.wakeup_event.wait(timeout=0.15)
            self.bus.wakeup_event.clear()
