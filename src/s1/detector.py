"""Unified FP16 YOLO-World / YOLO11n detector with self-avatar/HUD filter and Flywheel reporting."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from src.runtime.types import DetectionBox

DEFAULT_GENSHIN_CLASSES: tuple[str, ...] = (
    "monster",
    "enemy",
    "treasure chest",
    "glowing item",
    "flower",
    "crystal",
    "statue",
)

_AVATAR_LABELS: frozenset[str] = frozenset({"enemy", "monster", "person", "character", "player"})


def _ensure_yolo_cache_env() -> Path | None:
    """Default YOLO/CLIP caches to E:\\ai_cache (NVMe) if present, else repo .cache."""
    nvme_root = Path("E:/ai_cache")
    if nvme_root.exists():
        cfg_dir = nvme_root / "ultralytics"
        cache_root = nvme_root
    else:
        repo_root = Path(__file__).resolve().parents[2]
        cache_root = repo_root / ".cache"
        cfg_dir = cache_root / "ultralytics"
    if not os.environ.get("YOLO_CONFIG_DIR"):
        cfg_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(cfg_dir)
    if not os.environ.get("XDG_CACHE_HOME"):
        os.environ["XDG_CACHE_HOME"] = str(cache_root)
    if not os.environ.get("TORCH_HOME"):
        torch_dir = cache_root / "torch"
        torch_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_HOME"] = str(torch_dir)
    return cache_root if nvme_root.exists() else None


def filter_hud_and_self_boxes(boxes: Sequence[DetectionBox]) -> list[DetectionBox]:
    """Drop detections centered inside top-left minimap, top HUD bar, or the player's own avatar."""
    kept: list[DetectionBox] = []
    for box in boxes:
        cx, cy = box.center_norm
        # Top-left minimap
        if cx < 170 and cy < 240:
            continue
        # Top HUD status strip
        if cy < 70:
            continue
        # Player's own centered 3rd-person avatar column
        if (
            box.label.strip().lower() in _AVATAR_LABELS
            and 435 <= cx <= 565
            and 400 <= cy <= 780
        ):
            continue
        # Right-side party member portraits (prevents "person" false hits on HUD)
        if (
            box.label.strip().lower() in _AVATAR_LABELS
            and cx > 890
            and 220 <= cy <= 560
        ):
            continue
        kept.append(box)
    return kept


def _fallback_color_detectors(frame_bgr: np.ndarray) -> list[DetectionBox]:
    """Minimal zero-dependency fallback spotting golden chest/drop glows when YOLO is absent."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    y1, y2 = int(h * 0.25), int(h * 0.85)
    x1, x2 = int(w * 0.12), int(w * 0.88)
    roi = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gold_mask = cv2.inRange(hsv, np.array([18, 170, 210]), np.array([34, 255, 255]))
    contours, _ = cv2.findContours(gold_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: list[DetectionBox] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 90.0 or area > 4500.0:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        nx1 = int(round(((x1 + bx) / w) * 1000.0))
        ny1 = int(round(((y1 + by) / h) * 1000.0))
        nx2 = int(round(((x1 + bx + bw) / w) * 1000.0))
        ny2 = int(round(((y1 + by + bh) / h) * 1000.0))
        out.append(DetectionBox(label="glow_drop", conf=0.40, x1_norm=nx1, y1_norm=ny1, x2_norm=nx2, y2_norm=ny2))
    out.sort(key=lambda b: b.area_norm, reverse=True)
    return out[:4]


class TargetDetector:
    """Lazy Ultralytics YOLO-World / YOLO11n wrapper separating confident hits from gray-zone samples."""

    def __init__(
        self,
        enabled: bool = False,
        weights_path: str | Path | None = None,
        classes: Sequence[str] | None = None,
        conf_threshold: float = 0.35,
        low_conf_min: float = 0.20,
        imgsz: int = 640,
        detector_fn: Callable[[np.ndarray], list[DetectionBox]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.weights_path = Path(weights_path) if weights_path else None
        self.classes: tuple[str, ...] = tuple(classes) if classes else DEFAULT_GENSHIN_CLASSES
        self.conf_threshold = float(conf_threshold)
        self.low_conf_min = float(low_conf_min)
        self.imgsz = max(320, int(imgsz))
        self._detector_fn = detector_fn
        self._model = None
        self._is_world: bool = False
        self._device: str = "cpu"
        self._use_half: bool = False
        self._load_attempted = False

    @property
    def backend_name(self) -> str:
        if self._detector_fn is not None:
            return "injected"
        if self._model is not None:
            return "yolo_world" if self._is_world else "yolo"
        return "fallback_glow"

    def set_dynamic_classes(self, classes: list[str]) -> bool:
        """Update open-vocabulary target prompts on a loaded YOLO-World model."""
        cleaned = tuple(c.strip() for c in classes if c and c.strip())
        if not cleaned:
            return False
        self.classes = cleaned
        if self._model is not None and self._is_world:
            try:
                self._model.set_classes(list(self.classes))
                return True
            except Exception:
                return False
        return True

    def _ensure_model(self) -> None:
        if not self.enabled or self._detector_fn is not None or self._load_attempted:
            return
        self._load_attempted = True
        if self.weights_path is None:
            return
        cache_root = _ensure_yolo_cache_env()
        try:
            import torch  # type: ignore
            from ultralytics import YOLO  # type: ignore

            if cache_root is not None:
                try:
                    from ultralytics.utils import SETTINGS  # type: ignore

                    SETTINGS.update(
                        {
                            "weights_dir": str(cache_root / "weights"),
                            "runs_dir": str(cache_root / "runs"),
                            "datasets_dir": str(cache_root / "datasets"),
                        }
                    )
                except Exception:
                    pass

            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            is_world = "world" in self.weights_path.name.lower()
            if not self.weights_path.exists():
                return
            if is_world:
                try:
                    from ultralytics import YOLOWorld  # type: ignore

                    model = YOLOWorld(str(self.weights_path))
                except Exception:
                    model = YOLO(str(self.weights_path))
                model.set_classes(list(self.classes))
            else:
                model = YOLO(str(self.weights_path))

            use_cuda = bool(torch.cuda.is_available())
            self._device = "cuda:0" if use_cuda else "cpu"
            self._use_half = use_cuda
            self._is_world = is_world
            self._model = model
        except Exception:
            self._model = None
            self._is_world = False

    def detect(
        self,
        frame_bgr: np.ndarray,
        disabled_by_vram: bool = False,
    ) -> tuple[tuple[DetectionBox, ...], tuple[DetectionBox, ...]]:
        """Return (confident_detections, low_conf_detections)."""
        if disabled_by_vram or frame_bgr is None or frame_bgr.size == 0:
            return (), ()

        raw_boxes: list[DetectionBox] = []
        if self._detector_fn is not None:
            raw_boxes = list(self._detector_fn(frame_bgr))
        elif self.enabled:
            self._ensure_model()
            if self._model is not None:
                h, w = frame_bgr.shape[:2]
                try:
                    results = self._model.predict(
                        frame_bgr,
                        conf=self.low_conf_min,
                        imgsz=self.imgsz,
                        device=self._device,
                        half=self._use_half,
                        verbose=False,
                    )
                    for r in results:
                        names = getattr(r, "names", {})
                        for box in getattr(r, "boxes", []):
                            conf = float(box.conf[0])
                            cls_id = int(box.cls[0])
                            label = str(names.get(cls_id, cls_id))
                            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                            raw_boxes.append(
                                DetectionBox(
                                    label=label,
                                    conf=round(conf, 3),
                                    x1_norm=max(0, min(1000, int(round((x1 / w) * 1000.0)))),
                                    y1_norm=max(0, min(1000, int(round((y1 / h) * 1000.0)))),
                                    x2_norm=max(0, min(1000, int(round((x2 / w) * 1000.0)))),
                                    y2_norm=max(0, min(1000, int(round((y2 / h) * 1000.0)))),
                                )
                            )
                except Exception:
                    raw_boxes = []
            else:
                raw_boxes = _fallback_color_detectors(frame_bgr)
        else:
            raw_boxes = _fallback_color_detectors(frame_bgr)

        filtered = filter_hud_and_self_boxes(raw_boxes)
        confident = tuple(b for b in filtered if b.conf >= self.conf_threshold)
        low_conf = tuple(b for b in filtered if self.low_conf_min <= b.conf < self.conf_threshold)
        return confident, low_conf
