"""UI semantic grounding supporting UI-TARS, Ollama no-think Qwen3-VL, OpenCode, anchors & templates."""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import cv2
import numpy as np

from src.nav.screen_state import find_nearest_teleport_to_monster, match_handbook_monster_template

# Known 16:9 UI anchor positions (0..1000 normalized coords) avoiding unnecessary VLM latency on fixed menus.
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

_GROUNDING_SYSTEM_PROMPT = (
    "You are a UI visual grounding model. Locate the center of the requested UI element or object "
    "in the screenshot using a 0..1000 normalized coordinate system where top-left is (0, 0) and "
    "bottom-right is (1000, 1000). Reply ONLY with `<point>x y</point>` (integers). No explanation."
)

_NUM_PAIR = r"(-?\d+(?:\.\d+)?)"
_POINT_TAG_RE = re.compile(rf"<point>\s*{_NUM_PAIR}[\s,]+{_NUM_PAIR}\s*</point>", re.IGNORECASE)
_START_BOX_RE = re.compile(
    rf"(?:start_box|click)\s*[=(]\s*['\"]?\s*[\(\[]?\s*{_NUM_PAIR}[\s,]+{_NUM_PAIR}",
    re.IGNORECASE,
)
_KV_RE = re.compile(rf"x\s*[:=]\s*{_NUM_PAIR}\s*[,;\s]+\s*y\s*[:=]\s*{_NUM_PAIR}", re.IGNORECASE)
_BRACKET_PAIR_RE = re.compile(rf"[\(\[]\s*{_NUM_PAIR}\s*,\s*{_NUM_PAIR}\s*[\)\]]")


def _normalize_pair(
    x: float,
    y: float,
    img_w: int = 1000,
    img_h: int = 1000,
) -> tuple[int, int] | None:
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    if x < 0 or y < 0:
        return None
    # Normalized 0..1 floats (e.g. 0.45, 0.72)
    if x <= 1.0 and y <= 1.0 and (isinstance(x, float) or isinstance(y, float)) and (x > 0.0 or y > 0.0):
        nx, ny = x * 1000.0, y * 1000.0
    # Raw pixel coordinates larger than 1000
    elif (x > 1000.0 or y > 1000.0) and img_w > 0 and img_h > 0:
        nx, ny = (x / img_w) * 1000.0, (y / img_h) * 1000.0
    else:
        nx, ny = x, y
    return (
        max(0, min(1000, int(round(nx)))),
        max(0, min(1000, int(round(ny)))),
    )


def parse_grounding_xy(
    raw_text: str,
    img_w: int = 1000,
    img_h: int = 1000,
) -> tuple[int, int] | None:
    """Parse UI-TARS / Qwen-VL grounding coordinates into (x_norm, y_norm) in 0..1000."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    # Strip <think>...</think> if emitted by reasoning models.
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()

    # JSON object fallback: {"x": 123, "y": 456} or {"point": [123, 456]}
    if "{" in txt and "}" in txt:
        start = txt.find("{")
        end = txt.rfind("}") + 1
        try:
            obj = json.loads(txt[start:end])
            if isinstance(obj, dict):
                if "x" in obj and "y" in obj:
                    return _normalize_pair(float(obj["x"]), float(obj["y"]), img_w, img_h)
                pt = obj.get("point") or obj.get("xy") or obj.get("coords")
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    return _normalize_pair(float(pt[0]), float(pt[1]), img_w, img_h)
        except Exception:
            pass

    for rx in (_POINT_TAG_RE, _START_BOX_RE, _KV_RE, _BRACKET_PAIR_RE):
        m = rx.search(txt)
        if m:
            raw_x, raw_y = m.group(1), m.group(2)
            fx: float = float(raw_x)
            fy: float = float(raw_y)
            # Treat "0.45, 0.72" as 0..1 float, whereas integer "0, 0" stays 0..1000.
            is_float_norm = ("." in raw_x or "." in raw_y) and fx <= 1.0 and fy <= 1.0
            if is_float_norm:
                return (
                    max(0, min(1000, int(round(fx * 1000.0)))),
                    max(0, min(1000, int(round(fy * 1000.0)))),
                )
            return _normalize_pair(fx, fy, img_w, img_h)
    return None


def _safe_imread(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None


def _ollama_chat_url(base_url: str) -> str:
    parsed = urlparse((base_url or "http://127.0.0.1:11470").strip())
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc or parsed.path.split("/")[0]
    return f"{scheme}://{netloc}/api/chat"


def _make_ollama_ground_fn(base_url: str, model: str, timeout_sec: float = 30.0) -> Callable[[np.ndarray, str], tuple[int, int] | None]:
    url = _ollama_chat_url(base_url)

    def _ground(frame_bgr: np.ndarray, desc: str) -> tuple[int, int] | None:
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload = {
            "model": model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 32},
            "messages": [
                {"role": "system", "content": _GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Locate: {desc}",
                    "images": [b64],
                },
                {"role": "assistant", "content": "<think>\n\n</think>\n"},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=max(5.0, timeout_sec)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        text = str((data.get("message") or {}).get("content") or "")
        return parse_grounding_xy(text, img_w=w, img_h=h)

    return _ground


def _make_openai_compat_ground_fn(
    base_url: str,
    api_key: str,
    model: str,
    timeout_sec: float = 25.0,
) -> Callable[[np.ndarray, str], tuple[int, int] | None]:
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def _ground(frame_bgr: np.ndarray, desc: str) -> tuple[int, int] | None:
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (960, 540), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 48,
            "messages": [
                {"role": "system", "content": _GROUNDING_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Locate: {desc}"},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=max(5.0, timeout_sec)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return None
        msg = choices[0].get("message") or {}
        text = str(msg.get("content") or "")
        return parse_grounding_xy(text, img_w=w, img_h=h)

    return _ground


def _wrap_with_fallback(
    primary_fn: Callable[[np.ndarray, str], tuple[int, int] | None],
    fallback_fn: Callable[[np.ndarray, str], tuple[int, int] | None] | None,
) -> Callable[[np.ndarray, str], tuple[int, int] | None]:
    """Call primary cloud grounder, disabling it on HTTP/network failure and falling back to local Ollama."""
    state = {"primary_alive": True}

    def _run(frame_bgr: np.ndarray, desc: str) -> tuple[int, int] | None:
        if state["primary_alive"]:
            try:
                pt = primary_fn(frame_bgr, desc)
                if pt is not None:
                    return pt
            except (urllib.error.URLError, OSError, ValueError):
                state["primary_alive"] = False
        if fallback_fn is not None:
            return fallback_fn(frame_bgr, desc)
        return None

    return _run


def build_vlm_grounder(
    app_config: Any,
) -> tuple[Callable[[np.ndarray, str], tuple[int, int] | None] | None, str]:
    """Build the configured VLM grounding callable and return (fn, source_tag)."""
    pref = str(getattr(app_config.s1, "grounding_backend", "ollama") or "auto").strip().lower()
    model_override = str(getattr(app_config.s1, "grounding_model", "") or "").strip()
    backends = getattr(app_config, "backends", {}) or {}

    volc = backends.get("volcengine")
    volc_key = volc.resolve_api_key() if volc is not None else os.getenv("VOLCENGINE_API_KEY", "").strip()
    opencode = backends.get("opencode")
    opencode_key = opencode.resolve_api_key() if opencode is not None else os.getenv("OPENCODE_API_KEY", "").strip()
    ollama = backends.get("ollama")
    ollama_fn = (
        _make_ollama_ground_fn(ollama.base_url, ollama.resolve_model(), float(ollama.timeout_sec))
        if ollama is not None
        else None
    )

    if pref in ("volcengine_ui_tars", "volcengine", "ui_tars") and volc is not None and volc_key:
        model = model_override or "doubao-1-5-ui-tars-250328"
        primary = _make_openai_compat_ground_fn(volc.base_url, volc_key, model, float(volc.timeout_sec))
        if ollama_fn is not None:
            return (_wrap_with_fallback(primary, ollama_fn), "vlm_ui_tars->ollama")
        return (_wrap_with_fallback(primary, None), "vlm_ui_tars")

    if pref == "opencode" and opencode is not None and opencode_key:
        primary = _make_openai_compat_ground_fn(
            opencode.base_url, opencode_key, opencode.resolve_model(), float(opencode.timeout_sec)
        )
        return (_wrap_with_fallback(primary, ollama_fn), "vlm_opencode->ollama" if ollama_fn else "vlm_opencode")

    if ollama_fn is not None:
        return (ollama_fn, "vlm_ollama")

    if opencode is not None and opencode_key:
        primary = _make_openai_compat_ground_fn(
            opencode.base_url, opencode_key, opencode.resolve_model(), float(opencode.timeout_sec)
        )
        return (_wrap_with_fallback(primary, None), "vlm_opencode")

    return (None, "none")


class UIGrounder:
    """Resolves semantic UI labels to (x_norm, y_norm) with real UI-TARS / VLM grounding."""

    def __init__(
        self,
        templates_dir: Path | None = None,
        vlm_ground_fn: Callable[[np.ndarray, str], tuple[int, int] | None] | None = None,
        vlm_source_name: str = "vlm",
        use_static_anchors: bool = True,
    ) -> None:
        self.templates_dir = templates_dir
        self.vlm_ground_fn = vlm_ground_fn
        self.vlm_source_name = vlm_source_name
        self.use_static_anchors = bool(use_static_anchors)
        self.last_source: str = "none"

    def ground(self, frame_bgr: np.ndarray, target_desc: str) -> tuple[int, int] | None:
        desc = target_desc.strip()
        if not desc:
            self.last_source = "none"
            return None

        # 1. Static known anchor dictionary (exact or substring match)
        if self.use_static_anchors:
            if desc in STATIC_UI_ANCHORS:
                self.last_source = "static_anchor"
                return STATIC_UI_ANCHORS[desc]
            for key, pt in STATIC_UI_ANCHORS.items():
                if key in desc:
                    self.last_source = "static_anchor"
                    return pt

        # 2. Cached monster portrait template match (Windows UTF-8 safe)
        if self.templates_dir is not None and self.templates_dir.exists():
            for tmpl_path in self.templates_dir.glob("*.png"):
                if tmpl_path.stem in desc:
                    tmpl = _safe_imread(tmpl_path)
                    if tmpl is not None:
                        hit = match_handbook_monster_template(frame_bgr, tmpl)
                        if hit is not None:
                            self.last_source = "template"
                            return hit

        # 3. Real UI-TARS / VLM semantic grounding callback
        if self.vlm_ground_fn is not None:
            pt = self.vlm_ground_fn(frame_bgr, desc)
            if pt is not None:
                self.last_source = self.vlm_source_name
                return pt

        # 4. Legacy map waypoint heuristic ONLY when VLM grounding is unavailable
        if self.vlm_ground_fn is None and ("锚点" in desc or "传送点" in desc):
            wp = find_nearest_teleport_to_monster(frame_bgr)
            if wp is not None:
                self.last_source = "cv_map_heuristic"
                return wp

        self.last_source = "none"
        return None
