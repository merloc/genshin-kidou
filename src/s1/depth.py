"""4-sector traversability depth estimator: (left, center, right, bottom_cliff).

Uses FP16 Depth Anything V2 Small on CUDA when enabled and available, with
proper disparity-to-traversability semantics and a 3rd-person player mask.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


def _ensure_hf_cache_env() -> None:
    """Default HF_HOME to E:\\ai_cache\\huggingface (NVMe) if present, else repo .cache."""
    if not os.environ.get("HF_HOME"):
        nvme_root = Path("E:/ai_cache")
        if nvme_root.exists():
            cache_dir = nvme_root / "huggingface"
        else:
            repo_root = Path(__file__).resolve().parents[2]
            cache_dir = repo_root / ".cache" / "huggingface"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache_dir)


def is_cliff_ahead(
    sectors: tuple[float, float, float, float] | None,
    cliff_threshold: float = 0.28,
) -> bool:
    """Return True when the bottom ground sector drops sharply (potential cliff)."""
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


def disparity_to_sectors(depth_map: np.ndarray) -> tuple[float, float, float, float]:
    """Convert raw relative disparity (higher=closer, lower=farther) into 4-sector traversability.

    Returns (left, center, right, bottom_cliff) all in [0, 1], where HIGHER = safer/more open
    and LOWER = closer obstacle (L/C/R) or steeper drop-off/void (bottom_cliff).
    The 3rd-person player silhouette in the center lower column is masked out of `center`
    and `bottom_cliff` so the avatar's own back/cape never triggers false obstacles.
    """
    arr = np.asarray(depth_map, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return (0.5, 0.5, 0.5, 0.5)

    p2 = float(np.percentile(arr, 2.0))
    p98 = float(np.percentile(arr, 98.0))
    disp = np.clip((arr - p2) / max(1e-6, p98 - p2), 0.0, 1.0)

    h, w = disp.shape[:2]
    y_mid1, y_mid2 = int(h * 0.28), int(h * 0.68)
    x_l = max(1, int(w * 0.34))
    x_r = min(w - 1, int(w * 0.66))

    left = float(1.0 - disp[y_mid1:y_mid2, :x_l].mean())
    right = float(1.0 - disp[y_mid1:y_mid2, x_r:].mean())

    # Center forward corridor excluding the player avatar silhouette (x in 43%..57%, y >= 38%).
    cy1, cy2 = int(h * 0.26), int(h * 0.62)
    c_patch = disp[cy1:cy2, x_l:x_r]
    mask = np.ones(c_patch.shape, dtype=bool)
    px1 = max(0, int(w * 0.43) - x_l)
    px2 = min(c_patch.shape[1], int(w * 0.57) - x_l)
    py1 = max(0, int(h * 0.38) - cy1)
    if px2 > px1 and py1 < c_patch.shape[0]:
        mask[py1:, px1:px2] = False
    center_vals = c_patch[mask]
    center = float(1.0 - (center_vals.mean() if center_vals.size else c_patch.mean()))

    # Bottom ground flanking the player's feet: walkable ground is CLOSE (high disparity),
    # whereas a cliff drop-off into valley/sky is FAR (low disparity).
    by1, by2 = int(h * 0.78), max(int(h * 0.78) + 1, int(h * 0.96))
    flank_l = disp[by1:by2, int(w * 0.18) : int(w * 0.40)]
    flank_r = disp[by1:by2, int(w * 0.60) : int(w * 0.82)]
    flanks = np.concatenate([flank_l.ravel(), flank_r.ravel()])
    bottom_cliff = float(flanks.mean()) if flanks.size else float(disp[by1:by2, :].mean())

    return (
        round(max(0.0, min(1.0, left)), 3),
        round(max(0.0, min(1.0, center)), 3),
        round(max(0.0, min(1.0, right)), 3),
        round(max(0.0, min(1.0, bottom_cliff)), 3),
    )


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
    """Lazy FP16 Depth Anything V2 Small wrapper with OpenCV 4-sector heuristic fallback."""

    def __init__(
        self,
        enabled: bool = False,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        input_size: tuple[int, int] = (384, 216),
        throttle_stride: int = 3,
        estimator_fn: Callable[[np.ndarray], tuple[float, float, float, float]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._estimator_fn = estimator_fn
        self.model_id = model_id
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.throttle_stride = max(1, int(throttle_stride))
        self._processor = None
        self._model = None
        self._torch = None
        self._device: str = "cpu"
        self._dtype = None
        self._load_attempted = False
        self._last_sectors: tuple[float, float, float, float] | None = None
        self._call_count = 0

    @property
    def backend_name(self) -> str:
        if self._estimator_fn is not None:
            return "injected"
        if self._model is not None:
            return "depth_anything_v2"
        return "cv_heuristic"

    def _ensure_model(self) -> None:
        if not self.enabled or self._estimator_fn is not None or self._load_attempted:
            return
        self._load_attempted = True
        _ensure_hf_cache_env()
        try:
            import torch  # type: ignore
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # type: ignore

            use_cuda = bool(torch.cuda.is_available())
            device = "cuda" if use_cuda else "cpu"
            dtype = torch.float16 if use_cuda else torch.float32
            processor = AutoImageProcessor.from_pretrained(self.model_id)
            try:
                model = AutoModelForDepthEstimation.from_pretrained(
                    self.model_id,
                    dtype=dtype,
                )
            except TypeError:
                model = AutoModelForDepthEstimation.from_pretrained(
                    self.model_id,
                    torch_dtype=dtype,
                )
            model.to(device)
            model.eval()
            self._torch = torch
            self._device = device
            self._dtype = dtype
            self._processor = processor
            self._model = model
        except Exception:
            self._processor = None
            self._model = None

    def _infer_neural(self, frame_bgr: np.ndarray) -> tuple[float, float, float, float]:
        from PIL import Image

        torch = self._torch
        assert torch is not None and self._processor is not None and self._model is not None
        rgb = cv2.cvtColor(
            cv2.resize(frame_bgr, self.input_size, interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        )
        inputs = self._processor(images=Image.fromarray(rgb), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self._device, dtype=self._dtype)
        with torch.inference_mode():
            outputs = self._model(pixel_values=pixel_values)
            predicted_depth = outputs.predicted_depth
            if predicted_depth.ndim == 3:
                pred = predicted_depth[0].float().cpu().numpy()
            elif predicted_depth.ndim == 4:
                pred = predicted_depth[0, 0].float().cpu().numpy()
            else:
                pred = predicted_depth.float().cpu().numpy()
        return disparity_to_sectors(pred)

    def estimate_sectors(
        self,
        frame_bgr: np.ndarray,
        throttled: bool = False,
    ) -> tuple[float, float, float, float]:
        if frame_bgr is None or frame_bgr.size == 0:
            return (0.5, 0.5, 0.5, 0.5)
        if self._estimator_fn is not None:
            return self._estimator_fn(frame_bgr)
        if not self.enabled:
            return _heuristic_depth_sectors(frame_bgr)

        self._ensure_model()
        if self._model is None:
            return _heuristic_depth_sectors(frame_bgr)

        self._call_count += 1
        if throttled and self._last_sectors is not None and (self._call_count % self.throttle_stride != 1):
            return self._last_sectors

        try:
            sectors = self._infer_neural(frame_bgr)
            self._last_sectors = sectors
            return sectors
        except Exception:
            if self._last_sectors is not None:
                return self._last_sectors
            return _heuristic_depth_sectors(frame_bgr)
