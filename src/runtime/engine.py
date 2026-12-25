"""AgentRuntime orchestrating S0 capture/servo/preemption/flywheel, optional S1, and optional S2."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.runtime.bus import RuntimeBus


@dataclass(frozen=True)
class RuntimeSummary:
    elapsed_sec: float
    final_epoch: int
    dropped_stale_count: int
    preempt_count: int
    pickup_count: int
    flywheel_clips_saved: int
    stop_reason: str


class AgentRuntime:
    """Lifecycle coordinator starting and cleanly tearing down all async v3.0 worker threads."""

    def __init__(
        self,
        bus: RuntimeBus,
        capture_thread: Any | None = None,
        servo_controller: Any | None = None,
        preemption_hook: Any | None = None,
        flywheel_recorder: Any | None = None,
        s1_thread: Any | None = None,
        s2_stream: Any | None = None,
        hud: Any | None = None,
    ) -> None:
        self.bus = bus
        self.capture_thread = capture_thread
        self.servo_controller = servo_controller
        self.preemption_hook = preemption_hook
        self.flywheel_recorder = flywheel_recorder
        self.s1_thread = s1_thread
        self.s2_stream = s2_stream
        self.hud = hud
        self._started_at: float = 0.0
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._started_at = time.monotonic()
        self._running = True
        if self.flywheel_recorder is not None:
            self.flywheel_recorder.start()
        if self.capture_thread is not None:
            self.capture_thread.start()
        if self.preemption_hook is not None:
            self.preemption_hook.start()
        if self.servo_controller is not None:
            self.servo_controller.start()
        if self.s1_thread is not None:
            self.s1_thread.start()
        if self.s2_stream is not None:
            self.s2_stream.start()

    def run_until_done(
        self,
        max_duration_sec: float = 300.0,
        poll_sec: float = 0.1,
        stop_check: Any | None = None,
    ) -> RuntimeSummary:
        self.start()
        stop_reason = "completed"
        deadline = time.monotonic() + max(0.1, float(max_duration_sec))
        try:
            while time.monotonic() < deadline:
                if self.bus.done_reason:
                    stop_reason = self.bus.done_reason
                    break
                if stop_check is not None and stop_check():
                    stop_reason = "stop_check"
                    break
                if self.hud is not None:
                    ws = self.bus.get_world_state()
                    self.hud.update(
                        epoch_id=self.bus.epoch_id,
                        s1_fps=self.bus.s1_fps,
                        pickup_count=self.bus.pickup_count,
                        preempted=self.bus.preempt_count > 0,
                        vram_free_gb=ws.vram_free_gb if ws is not None else None,
                    )
                time.sleep(max(0.01, poll_sec))
            else:
                stop_reason = "max_duration_reached"
        finally:
            self.stop()

        clips = (
            int(getattr(self.flywheel_recorder, "clips_saved", 0))
            if self.flywheel_recorder is not None
            else 0
        )
        return RuntimeSummary(
            elapsed_sec=max(0.0, time.monotonic() - self._started_at),
            final_epoch=self.bus.epoch_id,
            dropped_stale_count=self.bus.dropped_stale_count,
            preempt_count=self.bus.preempt_count,
            pickup_count=self.bus.pickup_count,
            flywheel_clips_saved=clips,
            stop_reason=stop_reason,
        )

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        # Stop highest-level producers first, then actuators, then capture/recorder.
        for comp in (
            self.s2_stream,
            self.s1_thread,
            self.preemption_hook,
            self.servo_controller,
            self.capture_thread,
            self.flywheel_recorder,
        ):
            if comp is not None:
                try:
                    comp.stop()
                except Exception:
                    pass
