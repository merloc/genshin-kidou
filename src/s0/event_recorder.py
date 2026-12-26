"""Event-driven ring-buffer recorder capturing high-value S1/DAgger flywheel clips."""

from __future__ import annotations

import datetime as dt
import json
import queue
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import FlywheelConfig
from src.runtime.types import FramePacket, MotionIntent, WorldState

VALID_TRIGGERS = ("HUMAN_OVERRIDE", "STUCK_OR_FALL", "PICKUP_MISS", "LOW_CONF_DET")


def _safe_imwrite_jpg(path: Path, bgr: np.ndarray, quality: int = 85) -> bool:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def downsample_for_s2(
    frame_bgr: np.ndarray,
    target_size: tuple[int, int] = (640, 360),
    simulate_low_graphics: bool = False,
    render_scale: float = 0.72,
) -> np.ndarray:
    """Downsample high-res frames to canonical S2 size, optionally simulating Genshin low graphics."""
    tw, th = max(16, int(target_size[0])), max(16, int(target_size[1]))
    h, w = frame_bgr.shape[:2]
    if w != tw or h != th:
        out = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
    else:
        out = frame_bgr.copy()

    if simulate_low_graphics:
        scale = max(0.55, min(0.90, float(render_scale)))
        rw = max(16, int(round(tw * scale)))
        rh = max(16, int(round(th * scale)))
        soft = cv2.resize(out, (rw, rh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(soft, (tw, th), interpolation=cv2.INTER_LINEAR)
        # Mild saturation/contrast damping approximating lower shadow/post-processing quality
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 0.90, 0.0, 255.0)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        out = cv2.convertScaleAbs(out, alpha=0.96, beta=3)
    return out


class EventFlywheelRecorder:
    """Buffers recent frames/states in RAM and writes disk clips only on flywheel events."""

    def __init__(
        self,
        config: FlywheelConfig,
        project_root: Path,
        sample_fps: int = 6,
    ) -> None:
        self.config = config
        self.output_dir = project_root / config.output_dir
        self.max_items = max(6, int(round(config.ring_buffer_sec * max(1, sample_fps))))
        self._sample_interval = 1.0 / max(1, sample_fps)

        self._lock = threading.Lock()
        self._frames: deque[tuple[int, float, np.ndarray]] = deque(maxlen=self.max_items)
        self._actions: deque[dict[str, Any]] = deque(maxlen=self.max_items * 6)
        self._last_sample_ts: float = -1e9
        self._last_trigger_ts: dict[str, float] = {}
        self._write_q: queue.Queue[tuple[str, dict[str, Any], list[tuple[int, float, np.ndarray]], list[dict[str, Any]]]] = queue.Queue(maxsize=16)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.clips_saved: int = 0

    def start(self) -> None:
        if not self.config.enabled:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._writer_loop, name="kidou-flywheel-io", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def record_frame(self, pkt: FramePacket) -> None:
        if not self.config.enabled:
            return
        with self._lock:
            if (pkt.ts_mono - self._last_sample_ts) < self._sample_interval:
                return
            self._last_sample_ts = pkt.ts_mono
            h, w = pkt.bgr.shape[:2]
            if w > 1280 or h > 720:
                buf_bgr = cv2.resize(pkt.bgr, (1280, 720), interpolation=cv2.INTER_AREA)
            else:
                buf_bgr = pkt.bgr.copy()
            self._frames.append((pkt.frame_id, pkt.ts_mono, buf_bgr))

    def record_state(self, state: WorldState) -> None:
        if not self.config.enabled:
            return
        rec = {
            "type": "state",
            "ts_mono": state.ts_mono,
            "epoch_id": state.epoch_id,
            "heading_deg": state.heading_deg,
            "depth_sectors": state.depth_sectors,
            "interact_items": list(state.interact_items),
            "enemy_hp_present": state.enemy_hp_present,
            "party_dead_count": state.party_dead_count,
            "revive_modal_open": state.revive_modal_open,
            "stuck_score": state.stuck_score,
            "gliding": state.gliding,
            "low_conf": [asdict(b) for b in state.low_conf_detections],
            "detections": [asdict(b) for b in state.detections],
        }
        with self._lock:
            self._actions.append(rec)

    def record_intent(self, intent: MotionIntent, extra: dict[str, Any] | None = None) -> None:
        if not self.config.enabled:
            return
        rec: dict[str, Any] = {
            "type": "intent",
            "ts_mono": time.monotonic(),
            "epoch_id": intent.epoch_id,
            "source": intent.source,
            "move_x": intent.move_x,
            "move_y": intent.move_y,
            "sprint": intent.sprint,
            "jump": intent.jump,
            "yaw_rate_dps": intent.yaw_rate_dps,
            "tap_keys": list(intent.tap_keys),
            "click_norm_xy": intent.click_norm_xy,
        }
        if extra:
            rec.update(extra)
        with self._lock:
            self._actions.append(rec)

    def record_s2_decision(
        self,
        frame_bgr: np.ndarray | None,
        state_summary: str,
        dsl_raw: str,
        dsl_op: str,
        world_state: WorldState | None = None,
        source: str = "s2_teacher",
        meta: dict[str, Any] | None = None,
        save_frame: bool = True,
    ) -> dict[str, Any] | None:
        """Append an S2 decision or BetterGI-aligned SFT sample to s2_decisions.jsonl."""
        if not self.config.enabled:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        frame_rel = ""
        src_size: list[int] | None = None
        saved_size: list[int] | None = None
        if frame_bgr is not None and frame_bgr.size > 0:
            fh, fw = frame_bgr.shape[:2]
            src_size = [int(fw), int(fh)]
        if save_frame and frame_bgr is not None and frame_bgr.size > 0:
            frames_dir = self.output_dir / "s2_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            fname = f"s2_{dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
            ds_bgr = downsample_for_s2(
                frame_bgr,
                target_size=self.config.s2_frame_size,
                simulate_low_graphics=self.config.simulate_low_graphics,
                render_scale=self.config.low_graphics_render_scale,
            )
            if _safe_imwrite_jpg(frames_dir / fname, ds_bgr, quality=self.config.s2_jpeg_quality):
                frame_rel = f"s2_frames/{fname}"
                sh, sw = ds_bgr.shape[:2]
                saved_size = [int(sw), int(sh)]
        rec: dict[str, Any] = {
            "ts_mono": time.monotonic(),
            "saved_at": dt.datetime.now().isoformat(timespec="seconds"),
            "source": str(source),
            "frame_path": frame_rel,
            "source_frame_size": src_size,
            "saved_frame_size": saved_size,
            "state_summary": str(state_summary),
            "dsl_raw": str(dsl_raw).strip(),
            "dsl_op": str(dsl_op).strip().upper(),
            "screen_state": world_state.screen_state if world_state is not None else "unknown",
            "in_loading": bool(world_state.in_loading) if world_state is not None else False,
            "enemy_hp_present": bool(world_state.enemy_hp_present) if world_state is not None else False,
            "interact_items": list(world_state.interact_items) if world_state is not None else [],
            "det_labels": [b.label for b in world_state.detections] if world_state is not None else [],
            "marker_elev": world_state.marker_elev if world_state is not None else "unknown",
            "stamina_low": bool(world_state.stamina_low) if world_state is not None else False,
            "post_outcome_2s": "unknown",
        }
        if meta:
            rec.update(meta)
        out_path = self.output_dir / "s2_decisions.jsonl"
        with self._lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def record_transition(
        self,
        state_vec: np.ndarray | list[float],
        action_vec: np.ndarray | list[float],
        next_state_vec: np.ndarray | list[float],
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Append a 10Hz physics transition (s_t, a_t, s_{t+1}) to wm_transitions.jsonl."""
        if not self.config.enabled:
            return None
        self.output_dir.mkdir(parents=True, exist_ok=True)
        rec: dict[str, Any] = {
            "ts_mono": time.monotonic(),
            "s": [round(float(x), 5) for x in state_vec],
            "a": [round(float(x), 5) for x in action_vec],
            "s_next": [round(float(x), 5) for x in next_state_vec],
        }
        if meta:
            rec.update(meta)
        out_path = self.output_dir / "wm_transitions.jsonl"
        with self._lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def trigger(self, trigger_type: str, metadata: dict[str, Any] | None = None, now_mono: float | None = None) -> bool:
        """Snapshot the ring buffer and enqueue clip persistence if outside cooldown."""
        if not self.config.enabled:
            return False
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            last_ts = self._last_trigger_ts.get(trigger_type, -1e9)
            if (now - last_ts) < self.config.clip_cooldown_sec:
                return False
            self._last_trigger_ts[trigger_type] = now
            frames_snap = list(self._frames)
            actions_snap = list(self._actions)

        meta = dict(metadata or {})
        meta.setdefault("trigger", trigger_type)
        meta.setdefault("saved_at", dt.datetime.now().isoformat(timespec="seconds"))
        meta["frame_count"] = len(frames_snap)

        if self._thread is not None and self._thread.is_alive():
            try:
                self._write_q.put_nowait((trigger_type, meta, frames_snap, actions_snap))
                return True
            except queue.Full:
                return False
        # Synchronous fallback when writer thread isn't started (e.g., unit tests).
        self._flush_clip(trigger_type, meta, frames_snap, actions_snap)
        return True

    def _writer_loop(self) -> None:
        while not self._stop_event.is_set() or not self._write_q.empty():
            try:
                trigger_type, meta, frames, actions = self._write_q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._flush_clip(trigger_type, meta, frames, actions)
            except Exception:
                pass

    def _flush_clip(
        self,
        trigger_type: str,
        meta: dict[str, Any],
        frames: list[tuple[int, float, np.ndarray]],
        actions: list[dict[str, Any]],
    ) -> Path:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_trig = "".join(c if c.isalnum() or c == "_" else "_" for c in trigger_type.lower())
        clip_dir = self.output_dir / f"{safe_trig}_{stamp}"
        clip_dir.mkdir(parents=True, exist_ok=True)
        for idx, (fid, ts_m, bgr) in enumerate(frames):
            _safe_imwrite_jpg(clip_dir / f"frame_{idx:03d}_{fid}.jpg", bgr, quality=84)
        with (clip_dir / "metadata.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        with (clip_dir / "actions.jsonl").open("w", encoding="utf-8") as f:
            for item in actions:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        with self._lock:
            self.clips_saved += 1
        return clip_dir
