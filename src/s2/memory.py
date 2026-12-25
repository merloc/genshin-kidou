"""Rolling keyframe buffer + periodic text compaction keeping S2 context lean."""

from __future__ import annotations

from collections import deque

import numpy as np

from src.runtime.types import ExecutionFeedback


class WorkingMemory:
    """Stores recent history thumbnails and compacts step logs into short summaries."""

    def __init__(self, max_history_frames: int = 2, compact_every_steps: int = 12) -> None:
        self.max_history_frames = max(0, int(max_history_frames))
        self.compact_every_steps = max(2, int(compact_every_steps))
        self._frames: deque[np.ndarray] = deque(maxlen=max(1, self.max_history_frames)) if self.max_history_frames > 0 else deque(maxlen=1)
        self._events: list[str] = []
        self.summaries: list[str] = []
        self.steps_recorded: int = 0
        self.pickups: int = 0
        self.preemptions: int = 0
        self.stuck_events: int = 0

    def push_thumbnail(self, bgr_thumb: np.ndarray) -> None:
        if self.max_history_frames <= 0:
            return
        self._frames.append(bgr_thumb.copy())

    def get_history_frames(self) -> list[np.ndarray]:
        if self.max_history_frames <= 0:
            return []
        return list(self._frames)

    def add_event(self, text: str) -> None:
        line = str(text).strip()
        if not line:
            return
        self._events.append(line[:100])
        self.steps_recorded += 1
        if "stuck" in line.lower() or "cliff" in line.lower():
            self.stuck_events += 1
        if len(self._events) >= self.compact_every_steps:
            self.compact()

    def add_feedback(self, fb: ExecutionFeedback) -> None:
        if fb.pickup_confirmed:
            self.pickups += len(fb.pickup_confirmed)
            self.add_event(f"pickup:{','.join(fb.pickup_confirmed)}")
        if fb.preempted_by_human:
            self.preemptions += 1
            self.add_event(f"human_preempt:{fb.note}")
        elif fb.note:
            self.add_event(fb.note)

    def compact(self) -> str:
        """Condense recent events into a compact 1-line summary and prune old entries."""
        recent_tail = "; ".join(self._events[-3:]) if self._events else "none"
        summary = (
            f"[step={self.steps_recorded}] pickups={self.pickups} "
            f"preempts={self.preemptions} stuck={self.stuck_events} recent=({recent_tail})"
        )
        self.summaries.append(summary)
        if len(self.summaries) > 6:
            self.summaries = self.summaries[-6:]
        self._events = self._events[-2:]
        return summary

    def render_prompt_context(self) -> str:
        parts: list[str] = []
        if self.summaries:
            parts.append("Memory: " + " | ".join(self.summaries[-2:]))
        if self._events:
            parts.append("Recent: " + " ; ".join(self._events[-4:]))
        return "\n".join(parts)
