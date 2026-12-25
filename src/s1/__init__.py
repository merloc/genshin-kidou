"""v3.0 S1 local perception, OCR pickup gating, 4-sector cliff depth, visual servo, and Flywheel Phase 1."""

from src.s1.depth import DepthObstacleEstimator, choose_avoidance_side, is_cliff_ahead
from src.s1.detector import TargetDetector
from src.s1.flywheel_tools import export_yolo_dataset, pseudo_label_clip, summarize_clips
from src.s1.grounding import UIGrounder
from src.s1.ocr import PickupOCR, normalize_genshin_text
from src.s1.perception import S1PerceptionThread
from src.s1.visual_servo import VisualServo
from src.s1.vram_guard import VramStatus, VramWatchdog

__all__ = [
    "DepthObstacleEstimator",
    "PickupOCR",
    "S1PerceptionThread",
    "TargetDetector",
    "UIGrounder",
    "VisualServo",
    "VramStatus",
    "VramWatchdog",
    "choose_avoidance_side",
    "export_yolo_dataset",
    "is_cliff_ahead",
    "normalize_genshin_text",
    "pseudo_label_clip",
    "summarize_clips",
]
