"""Thread-safe RuntimeBus with monotonic epoch_id preemption and bounded frame ring buffer."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque

from src.runtime.types import ExecutionFeedback, FramePacket, MotionIntent, Subgoal, WorldState


class RuntimeBus:
    """Lock-protected communication hub across S0, S1, S2, HUD, and Flywheel."""

    def __init__(self, frame_buf_size: int = 8) -> None:
        self._lock = threading.Lock()
        self._epoch_id: int = 1
        self._frames: deque[FramePacket] = deque(maxlen=max(1, int(frame_buf_size)))
        self._world_state: WorldState | None = None
        self._latest_intent: MotionIntent | None = None
        self._active_subgoal: Subgoal | None = None
        self._feedback: deque[ExecutionFeedback] = deque(maxlen=64)
        self.user_messages: queue.Queue[str] = queue.Queue()
        self.dropped_stale_count: int = 0
        self.preempt_count: int = 0
        self.pickup_count: int = 0
        self.s1_fps: float = 0.0
        self.bgi_locked: bool = False
        self.done_reason: str = ""
        self.wakeup_event = threading.Event()

    @property
    def epoch_id(self) -> int:
        with self._lock:
            return self._epoch_id

    def bump_epoch(self, reason: str = "") -> int:
        """Atomically increment epoch_id and wipe any in-flight motion intent & subgoal."""
        with self._lock:
            self._epoch_id += 1
            new_epoch = self._epoch_id
            self._latest_intent = None
            self._active_subgoal = None
            is_human = "human" in reason.lower() or "barge" in reason.lower()
            if is_human:
                self.preempt_count += 1
            self._feedback.append(
                ExecutionFeedback(
                    epoch_id=new_epoch,
                    ts_mono=time.monotonic(),
                    preempted_by_human=is_human,
                    dropped_stale_count=self.dropped_stale_count,
                    note=reason,
                )
            )
        self.wakeup_event.set()
        return new_epoch

    def push_frame(self, packet: FramePacket) -> None:
        with self._lock:
            self._frames.append(packet)

    def get_latest_frame(self) -> FramePacket | None:
        with self._lock:
            return self._frames[-1] if self._frames else None

    def get_recent_frames(self, count: int = 3) -> list[FramePacket]:
        with self._lock:
            if count <= 0:
                return []
            return list(self._frames)[-count:]

    def set_world_state(self, state: WorldState) -> None:
        with self._lock:
            self._world_state = state

    def get_world_state(self) -> WorldState | None:
        with self._lock:
            return self._world_state

    def wait_fresh_world_state(
        self,
        min_epoch_id: int,
        min_ts_mono: float = 0.0,
        timeout_sec: float = 1.5,
        poll_sec: float = 0.025,
    ) -> WorldState | None:
        """Wait until S1 publishes a WorldState at or after (min_epoch_id, min_ts_mono)."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        ws = self.get_world_state()
        while time.monotonic() < deadline:
            if ws is not None and ws.epoch_id >= min_epoch_id and ws.ts_mono >= min_ts_mono:
                return ws
            time.sleep(max(0.005, float(poll_sec)))
            ws = self.get_world_state()
        return ws

    def set_subgoal(self, subgoal: Subgoal) -> bool:
        with self._lock:
            if subgoal.epoch_id != self._epoch_id:
                self.dropped_stale_count += 1
                return False
            self._active_subgoal = subgoal
            return True

    def get_subgoal(self, now_mono: float | None = None) -> Subgoal | None:
        now = time.monotonic() if now_mono is None else now_mono
        with self._lock:
            sg = self._active_subgoal
            if sg is None:
                return None
            if sg.epoch_id != self._epoch_id:
                return None
            if sg.ttl_sec > 0 and (now - sg.created_ts) > sg.ttl_sec:
                return None
            return sg

    def publish_intent(self, intent: MotionIntent) -> bool:
        """Accept only intents matching the current epoch_id; drop stale in-flight commands."""
        with self._lock:
            if intent.epoch_id != self._epoch_id:
                self.dropped_stale_count += 1
                return False
            self._latest_intent = intent
            return True

    def consume_active_intent(self, now_mono: float) -> MotionIntent | None:
        with self._lock:
            it = self._latest_intent
            if it is None:
                return None
            if it.epoch_id != self._epoch_id:
                self._latest_intent = None
                return None
            if (now_mono - it.base_frame_ts) > it.ttl_sec:
                self._latest_intent = None
                return None
            return it

    def clear_intent(self) -> None:
        with self._lock:
            self._latest_intent = None

    def push_feedback(self, fb: ExecutionFeedback) -> None:
        with self._lock:
            self._feedback.append(fb)
            if fb.pickup_confirmed:
                self.pickup_count += len(fb.pickup_confirmed)

    def drain_feedback(self) -> list[ExecutionFeedback]:
        with self._lock:
            items = list(self._feedback)
            self._feedback.clear()
            return items

    def post_user_message(self, text: str) -> int:
        """Enqueue a Barge-in message from HUD/CLI and bump epoch immediately."""
        msg = text.strip()
        if not msg:
            return self.epoch_id
        self.user_messages.put(msg)
        return self.bump_epoch(f"barge_in:{msg[:40]}")

    def drain_user_messages(self) -> list[str]:
        out: list[str] = []
        while True:
            try:
                out.append(self.user_messages.get_nowait())
            except queue.Empty:
                break
        return out

    def set_bgi_locked(self, locked: bool, reason: str = "") -> None:
        with self._lock:
            self.bgi_locked = bool(locked)
            if locked:
                self._latest_intent = None
                self._active_subgoal = None
            self._feedback.append(
                ExecutionFeedback(
                    epoch_id=self._epoch_id,
                    ts_mono=time.monotonic(),
                    note=f"bgi_locked={locked} {reason}".strip(),
                )
            )
        self.wakeup_event.set()
