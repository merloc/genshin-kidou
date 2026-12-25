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
            self._frames.append((pkt.frame_id, pkt.ts_mono, pkt.bgr.copy()))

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
