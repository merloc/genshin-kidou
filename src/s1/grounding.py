"""UI semantic grounding preferring deterministic anchors/templates before optional VLM."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from src.nav.screen_state import find_nearest_teleport_to_monster, match_handbook_monster_template

# Known 16:9 UI anchor positions (0..1000 normalized coords) avoiding blind 4B coordinate guesses.
STATIC_UI_ANCHORS: dict[str, tuple[int, int]] = {
    "冒险之证讨伐标签": (150, 495),
    "讨伐": (150, 495),
    "追踪": (750, 780),
    "停止追踪": (750, 780),
    "传送": (870, 930),
    "确认": (610, 670),
    "取消": (390, 670),
    "再次挑战": (610, 880),
    "退出秘境": (390, 880),
    "使用原粹树脂": (610, 610),
    "使用浓缩树脂": (390, 610),
}


def _safe_imread(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None


class UIGrounder:
    """Resolves semantic UI labels to (x_norm, y_norm) without forcing local 4B to guess pixels."""

    def __init__(
        self,
        templates_dir: Path | None = None,
        vlm_ground_fn: Callable[[np.ndarray, str], tuple[int, int] | None] | None = None,
    ) -> None:
        self.templates_dir = templates_dir
        self.vlm_ground_fn = vlm_ground_fn

    def ground(self, frame_bgr: np.ndarray, target_desc: str) -> tuple[int, int] | None:
        desc = target_desc.strip()
        if not desc:
            return None

        # 1. Static known anchor dictionary (exact or substring match)
        if desc in STATIC_UI_ANCHORS:
            return STATIC_UI_ANCHORS[desc]
        for key, pt in STATIC_UI_ANCHORS.items():
            if key in desc:
                return pt

        # 2. World Map nearest teleport heuristic
        if "锚点" in desc or "传送点" in desc:
            wp = find_nearest_teleport_to_monster(frame_bgr)
            if wp is not None:
                return wp

        # 3. Cached monster portrait template match (Windows UTF-8 safe)
        if self.templates_dir is not None and self.templates_dir.exists():
            for tmpl_path in self.templates_dir.glob("*.png"):
                if tmpl_path.stem in desc:
                    tmpl = _safe_imread(tmpl_path)
                    if tmpl is not None:
                        hit = match_handbook_monster_template(frame_bgr, tmpl)
                        if hit is not None:
                            return hit

        # 4. Optional external UI-TARS / cloud grounding callback
        if self.vlm_ground_fn is not None:
            return self.vlm_ground_fn(frame_bgr, desc)
        return None
