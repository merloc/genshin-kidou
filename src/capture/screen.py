"""Windows Genshin Impact window discovery, fast DXGI/MSS capture, and grid annotation."""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes as wintypes
import time
from dataclasses import dataclass
from typing import Sequence

import cv2
try:
    import mss  # type: ignore
except ImportError:  # pragma: no cover - optional in minimal test envs
    mss = None  # type: ignore[assignment]
import numpy as np

from src.config import GameConfig

try:
    import dxcam  # type: ignore
except Exception:  # pragma: no cover - optional fallback if dxcam unavailable
    dxcam = None


def enable_dpi_awareness() -> None:
    """Ensure Win32 window rects return physical pixels matching DXGI/MSS capture."""
    if not hasattr(ctypes, "windll"):
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


@dataclass(frozen=True)
class WindowRect:
    """Physical pixel bounding box of the target window client area."""

    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def norm_to_screen(self, x_norm: float, y_norm: float) -> tuple[int, int]:
        """Map 0..1000 normalized coordinates to physical screen pixel (x, y)."""
        cx = max(0.0, min(1000.0, float(x_norm)))
        cy = max(0.0, min(1000.0, float(y_norm)))
        px = int(round(self.left + (cx / 1000.0) * max(1, self.width - 1)))
        py = int(round(self.top + (cy / 1000.0) * max(1, self.height - 1)))
        return px, py


@dataclass
class CapturedFrame:
    """Captured game frame with both raw and resized (target) BGR images."""

    raw_bgr: np.ndarray
    target_bgr: np.ndarray
    window_rect: WindowRect
    timestamp: float
    backend_used: str


def find_game_window(window_titles: Sequence[str]) -> WindowRect | None:
    """Locate visible Genshin Impact client area via Win32 API (no pywin32 needed)."""
    if not hasattr(ctypes, "windll"):
        return None

    enable_dpi_awareness()
    user32 = ctypes.windll.user32

    matches: list[tuple[int, int, str]] = []  # (priority, hwnd, title)
    targets = [t.strip() for t in window_titles if t.strip()]

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True

        for target in targets:
            if title == target:
                matches.append((0, hwnd, title))
                return True
            if target.lower() in title.lower():
                matches.append((1, hwnd, title))
                return True
        return True

    user32.EnumWindows(WNDENUMPROC(_callback), 0)
    if not matches:
        return None

    matches.sort(key=lambda item: item[0])
    _, hwnd, title = matches[0]

    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0:
        return None

    pt = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None

    return WindowRect(
        hwnd=int(hwnd),
        title=title,
        left=int(pt.x),
        top=int(pt.y),
        width=int(width),
        height=int(height),
    )


def focus_game_window(window_titles: Sequence[str]) -> bool:
    """Restore and bring the Genshin Impact window to the foreground (best-effort)."""
    if not hasattr(ctypes, "windll"):
        return False
    win = find_game_window(window_titles)
    if win is None or not win.hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        hwnd = wintypes.HWND(win.hwnd)
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


def get_primary_monitor_rect() -> WindowRect:
    """Return primary monitor bounds as a fallback WindowRect."""
    if mss is None:
        raise RuntimeError("mss package is required for MSS screen capture")
    with mss.mss() as sct:
        mon = sct.monitors[1]
        return WindowRect(
            hwnd=0,
            title="PrimaryMonitor",
            left=int(mon["left"]),
            top=int(mon["top"]),
            width=int(mon["width"]),
            height=int(mon["height"]),
        )


def crop_minimap(
    frame_bgr: np.ndarray,
    minimap_roi: tuple[float, float, float, float],
) -> np.ndarray:
    """Crop the top-left minimap area using normalized [x1, y1, x2, y2] ratios."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(minimap_roi[0] * w))))
    y1 = max(0, min(h - 1, int(round(minimap_roi[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(minimap_roi[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(minimap_roi[3] * h))))
    return frame_bgr[y1:y2, x1:x2].copy()


def draw_coord_grid(
    frame_bgr: np.ndarray,
    minimap_roi: tuple[float, float, float, float] | None = None,
    step: int = 100,
) -> np.ndarray:
    """Draw a 0..1000 normalized coordinate grid and optional minimap ROI box."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    for val in range(step, 1000, step):
        x = int(round((val / 1000.0) * w))
        y = int(round((val / 1000.0) * h))
        cv2.line(canvas, (x, 0), (x, h), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.line(canvas, (0, y), (w, y), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(val),
            (x + 3, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            str(val),
            (4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if minimap_roi is not None:
        mx1 = int(round(minimap_roi[0] * w))
        my1 = int(round(minimap_roi[1] * h))
        mx2 = int(round(minimap_roi[2] * w))
        my2 = int(round(minimap_roi[3] * h))
        cv2.rectangle(canvas, (mx1, my1), (mx2, my2), (0, 255, 0), 2)
        cv2.putText(
            canvas,
            "MINIMAP ROI",
            (mx1, max(16, my1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    return canvas


def encode_jpeg_base64(frame_bgr: np.ndarray, quality: int = 82) -> tuple[str, int]:
    """Encode a BGR frame as JPEG base64 string and return (b64_str, jpeg_bytes)."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG.")
    raw_bytes = buf.tobytes()
    return base64.b64encode(raw_bytes).decode("ascii"), len(raw_bytes)


class ScreenCapturer:
    """High-speed Windows capturer preferring DXGI (dxcam) with MSS fallback."""

    def __init__(self, game_config: GameConfig, prefer_dxcam: bool = True) -> None:
        self.game_config = game_config
        self._camera = None
        if prefer_dxcam and dxcam is not None:
            try:
                self._camera = dxcam.create(output_color="BGR")
            except Exception:
                self._camera = None

    def find_window(self) -> WindowRect | None:
        return find_game_window(self.game_config.window_titles)

    def _grab_raw_bgr(self, rect: WindowRect) -> tuple[np.ndarray, str]:
        # Try DXGI first if region lies within non-negative primary monitor coordinates
        if self._camera is not None and rect.left >= 0 and rect.top >= 0:
            try:
                region = (rect.left, rect.top, rect.right, rect.bottom)
                frame = self._camera.grab(region=region)
                if frame is not None and frame.size > 0:
                    return frame, "dxcam"
            except Exception:
                pass

        # Reliable fallback via MSS (handles static frames & multi-monitor negatives)
        if mss is None:
            raise RuntimeError("mss package is required for MSS screen capture")
        with mss.mss() as sct:
            mon = {
                "left": rect.left,
                "top": rect.top,
                "width": rect.width,
                "height": rect.height,
            }
            shot = sct.grab(mon)
            arr = np.asarray(shot, dtype=np.uint8)
            bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            return bgr, "mss"

    def capture_rect(self, rect: WindowRect) -> CapturedFrame:
        raw_bgr, backend = self._grab_raw_bgr(rect)
        tw, th = self.game_config.target_width, self.game_config.target_height
        if raw_bgr.shape[1] != tw or raw_bgr.shape[0] != th:
            target_bgr = cv2.resize(raw_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            target_bgr = raw_bgr.copy()
        return CapturedFrame(
            raw_bgr=raw_bgr,
            target_bgr=target_bgr,
            window_rect=rect,
            timestamp=time.time(),
            backend_used=backend,
        )

    def capture_game(self, fallback_fullscreen: bool = False) -> CapturedFrame:
        rect = self.find_window()
        if rect is None:
            if not fallback_fullscreen:
                raise RuntimeError(
                    f"未找到原神窗口（匹配标题: {self.game_config.window_titles}）。"
                    "请先启动游戏并设为窗口化（建议 1280x720），或传入 --fullscreen 先测试桌面截屏。"
                )
            rect = get_primary_monitor_rect()
        return self.capture_rect(rect)
