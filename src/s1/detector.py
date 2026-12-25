"""Unified YOLO11n / YOLO-World detector with gray-zone LOW_CONF_DET flywheel reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src.runtime.types import DetectionBox


def _fallback_color_detectors(frame_bgr: np.ndarray) -> list[DetectionBox]:
    """Minimal zero-dependency fallback spotting golden chest/drop glows when YOLO is absent."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    # Search central lower viewport for bright white-petal specialty / golden drop beacons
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
        # Emit at medium-low confidence (0.40) so it naturally feeds Flywheel LOW_CONF_DET curation
        nx1 = int(round(((x1 + bx) / w) * 1000.0))
        ny1 = int(round(((y1 + by) / h) * 1000.0))
        nx2 = int(round(((x1 + bx + bw) / w) * 1000.0))
        ny2 = int(round(((y1 + by + bh) / h) * 1000.0))
        out.append(DetectionBox(label="glow_drop", conf=0.40, x1_norm=nx1, y1_norm=ny1, x2_norm=nx2, y2_norm=ny2))
    out.sort(key=lambda b: b.area_norm, reverse=True)
    return out[:4]


class TargetDetector:
    """Lazy Ultralytics YOLO11n wrapper separating confident hits from gray-zone flywheel samples."""

    def __init__(
        self,
        enabled: bool = False,
        weights_path: str | Path | None = None,
        conf_threshold: float = 0.55,
        low_conf_min: float = 0.25,
        detector_fn: Callable[[np.ndarray], list[DetectionBox]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.weights_path = Path(weights_path) if weights_path else None
        self.conf_threshold = float(conf_threshold)
        self.low_conf_min = float(low_conf_min)
        self._detector_fn = detector_fn
        self._model = None
        self._load_attempted = False

    @property
    def backend_name(self) -> str:
        if self._detector_fn is not None:
            return "injected"
        if self._model is not None:
            return "yolo"
        return "fallback_glow"

    def _ensure_model(self) -> None:
        if not self.enabled or self._detector_fn is not None or self._load_attempted:
            return
        self._load_attempted = True
        if self.weights_path is None or not self.weights_path.exists():
            return
        try:
            from ultralytics import YOLO  # type: ignore

            self._model = YOLO(str(self.weights_path))
        except Exception:
            self._model = None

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
                        frame_bgr, conf=self.low_conf_min, verbose=False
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

        confident = tuple(b for b in raw_boxes if b.conf >= self.conf_threshold)
        low_conf = tuple(b for b in raw_boxes if self.low_conf_min <= b.conf < self.conf_threshold)
        return confident, low_conf
