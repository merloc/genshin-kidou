"""4-sector traversability depth estimator: (left, center, right, bottom_cliff)."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np


def is_cliff_ahead(
    sectors: tuple[float, float, float, float] | None,
    cliff_threshold: float = 0.28,
) -> bool:
    """Return True when the bottom-center ground sector drops sharply (potential cliff)."""
    if sectors is None or len(sectors) < 4:
        return False
    return float(sectors[3]) < cliff_threshold


def choose_avoidance_side(
    sectors: tuple[float, float, float, float] | None,
    preferred_bias: str = "",
) -> float:
    """Return yaw bias direction (-1.0 left, +1.0 right) favoring more open traversable side."""
    if sectors is None or len(sectors) < 3:
        if preferred_bias == "left":
            return -1.0
        if preferred_bias == "right":
            return 1.0
        return -1.0
    left, _center, right = float(sectors[0]), float(sectors[1]), float(sectors[2])
    if preferred_bias == "left" and left >= right - 0.12:
        return -1.0
    if preferred_bias == "right" and right >= left - 0.12:
        return 1.0
    return -1.0 if left >= right else 1.0


def _heuristic_depth_sectors(frame_bgr: np.ndarray) -> tuple[float, float, float, float]:
    """Fast zero-GPU fallback estimating obstacle clutter & sky/drop-off ratio per sector."""
    small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)

    def _openness(patch_edges: np.ndarray) -> float:
        density = float(np.mean(patch_edges > 0))
        return max(0.0, min(1.0, 1.0 - density * 3.5))

    mid_y1, mid_y2 = 28, 68
    left = _openness(edges[mid_y1:mid_y2, 0:54])
    center = _openness(edges[mid_y1:mid_y2, 54:106])
    right = _openness(edges[mid_y1:mid_y2, 106:160])

    # Bottom-center ground continuity check (smooth/flat textured ground vs dark void/sky drop)
    bot_patch = small[66:90, 50:110]
    bot_hsv = cv2.cvtColor(bot_patch, cv2.COLOR_BGR2HSV)
    sky_or_haze = float(np.mean((bot_hsv[:, :, 1] < 45) & (bot_hsv[:, :, 2] > 170)))
    ground_var = min(1.0, float(np.std(gray[66:90, 50:110])) / 35.0)
    bottom_cliff = max(0.0, min(1.0, ground_var * (1.0 - sky_or_haze * 0.9)))
    return (round(left, 3), round(center, 3), round(right, 3), round(bottom_cliff, 3))


class DepthObstacleEstimator:
    """Lazy Depth Anything V2 Small (FP16) wrapper with OpenCV 4-sector heuristic fallback."""

    def __init__(
        self,
        enabled: bool = False,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        estimator_fn: Callable[[np.ndarray], tuple[float, float, float, float]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._estimator_fn = estimator_fn
        self.model_id = model_id
        self._pipe = None
        self._load_attempted = False

    @property
    def backend_name(self) -> str:
        if self._estimator_fn is not None:
            return "injected"
        if self._pipe is not None:
            return "depth_anything_v2"
        return "cv_heuristic"

    def _ensure_model(self) -> None:
        if not self.enabled or self._estimator_fn is not None or self._load_attempted:
            return
        self._load_attempted = True
        try:
            import torch  # type: ignore
            from transformers import pipeline  # type: ignore

            device = 0 if torch.cuda.is_available() else -1
            self._pipe = pipeline(
                task="depth-estimation",
                model=self.model_id,
                device=device,
            )
        except Exception:
            self._pipe = None

    def estimate_sectors(
        self,
        frame_bgr: np.ndarray,
        throttled: bool = False,
    ) -> tuple[float, float, float, float]:
        if frame_bgr is None or frame_bgr.size == 0:
            return (0.5, 0.5, 0.5, 0.5)
        if self._estimator_fn is not None:
            return self._estimator_fn(frame_bgr)
        if throttled or not self.enabled:
            return _heuristic_depth_sectors(frame_bgr)
        self._ensure_model()
        if self._pipe is None:
            return _heuristic_depth_sectors(frame_bgr)
        try:
            from PIL import Image

            rgb = cv2.cvtColor(cv2.resize(frame_bgr, (384, 216)), cv2.COLOR_BGR2RGB)
            depth = np.asarray(self._pipe(Image.fromarray(rgb))["depth"], dtype=np.float32)
            d_min, d_max = float(depth.min()), float(depth.max())
            norm = (depth - d_min) / max(1e-6, d_max - d_min)
            h, w = norm.shape[:2]
            left = float(norm[int(h * 0.30) : int(h * 0.72), : int(w * 0.34)].mean())
            center = float(norm[int(h * 0.30) : int(h * 0.72), int(w * 0.34) : int(w * 0.66)].mean())
            right = float(norm[int(h * 0.30) : int(h * 0.72), int(w * 0.66) :].mean())
            # Lower near-ground relative depth -> cliff drop-off warning
            bottom = float(1.0 - norm[int(h * 0.72) :, int(w * 0.32) : int(w * 0.68)].mean())
            return (round(left, 3), round(center, 3), round(right, 3), round(bottom, 3))
        except Exception:
            return _heuristic_depth_sectors(frame_bgr)
