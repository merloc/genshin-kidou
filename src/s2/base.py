"""Abstract streaming brain contract enabling zero-change upgrade from Track A to Track B."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from src.runtime.types import ExecutionFeedback, FramePacket, WorldState


@dataclass(frozen=True)
class CompactCommand:
    op: str  # NOOP | UI_CLICK | KEY | NAV | APPROACH | STEER | COMBAT | WAIT | DONE | ASK_BGI
    args: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    epoch_id: int = 1
    base_frame_ts: float = 0.0


class BaseBrainStream(Protocol):
    def start(self) -> None: ...
    def push_frame(self, frame: FramePacket, state: WorldState) -> None: ...
    def push_user_message(self, text: str, epoch_id: int) -> None: ...
    def push_feedback(self, fb: ExecutionFeedback) -> None: ...
    def poll_command(self) -> CompactCommand | None: ...
    def stop(self) -> None: ...
