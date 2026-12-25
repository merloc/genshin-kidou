"""Dedicated CaptureThread ensuring dxcam COM affinity and continuous motion scoring."""

from __future__ import annotations

import threading
import time
from typing import Callable

import cv2
import numpy as np

from src.capture.screen import CapturedFrame, ScreenCapturer, WindowRect
from src.config import GameConfig
from src.runtime.bus import RuntimeBus
from src.runtime.types import FramePacket


def compute_motion_score(prev_gray_small: np.ndarray | None, frame_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute fast 64x36 grayscale mean absolute difference between consecutive frames."""
    small = cv2.cvtColor(
        cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    if prev_gray_small is None:
        return 0.0, small
    diff = cv2.absdiff(small, prev_gray_small)
    return float(diff.mean()), small


class CaptureThread:
    """Single-thread frame producer pushing FramePackets to RuntimeBus (dxcam COM safe)."""

    def __init__(
        self,
        bus: RuntimeBus,
        game_config: GameConfig,
        fps: int = 30,
        fallback_fullscreen: bool = False,
        frame_provider: Callable[[], CapturedFrame] | None = None,
        on_frame: Callable[[FramePacket], None] | None = None,
    ) -> None:
        self.bus = bus
        self.game_config = game_config
        self.fps = max(1, int(fps))
        self.fallback_fullscreen = fallback_fullscreen
        self.frame_provider = frame_provider
        self.on_frame = on_frame

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_id = 0
        self.actual_fps: float = 0.0
        self.last_error: str = ""

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="kidou-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def _run(self) -> None:
        capturer: ScreenCapturer | None = None
        if self.frame_provider is None:
            # Strictly created inside this thread for dxcam COM affinity.
            capturer = ScreenCapturer(self.game_config, prefer_dxcam=True)

        interval = 1.0 / self.fps
        prev_gray: np.ndarray | None = None
        fps_t0 = time.monotonic()
        fps_count = 0

        while not self._stop_event.is_set():
            t_start = time.monotonic()
            try:
                if self.frame_provider is not None:
                    cap = self.frame_provider()
                else:
                    assert capturer is not None
                    cap = capturer.capture_game(fallback_fullscreen=self.fallback_fullscreen)
                motion, prev_gray = compute_motion_score(prev_gray, cap.target_bgr)
                self._frame_id += 1
                pkt = FramePacket(
                    frame_id=self._frame_id,
                    ts_mono=t_start,
                    bgr=cap.target_bgr,
                    window_rect=cap.window_rect,
                    motion_score=motion,
                    capture_backend=cap.backend_used,
                )
                self.bus.push_frame(pkt)
                if self.on_frame is not None:
                    try:
                        self.on_frame(pkt)
                    except Exception:
                        pass
                fps_count += 1
                elapsed_fps = time.monotonic() - fps_t0
                if elapsed_fps >= 1.0:
                    self.actual_fps = fps_count / elapsed_fps
                    fps_count = 0
                    fps_t0 = time.monotonic()
            except Exception as exc:
                self.last_error = str(exc)

            spent = time.monotonic() - t_start
            rem = interval - spent
            if rem > 0:
                self._stop_event.wait(timeout=rem)


def make_synthetic_captured_frame(bgr: np.ndarray, title: str = "Synthetic") -> CapturedFrame:
    """Helper for tests and dry-runs wrapping a BGR array as CapturedFrame."""
    h, w = bgr.shape[:2]
    return CapturedFrame(
        raw_bgr=bgr,
        target_bgr=bgr,
        window_rect=WindowRect(hwnd=0, title=title, left=0, top=0, width=w, height=h),
        timestamp=time.time(),
        backend_used="synthetic",
    )
