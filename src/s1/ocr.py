"""CPU RapidOCR wrapper for right-side F interact items and left-side pickup toasts."""

from __future__ import annotations

import difflib
import threading
import time
from typing import Callable, Iterable

import numpy as np

# Common Genshin material/entity vocabulary used to normalize minor OCR typos (Flywheel Phase 2).
DEFAULT_GENSHIN_LEXICON: tuple[str, ...] = (
    "清心",
    "风车菊",
    "塞西莉亚花",
    "蒲公英籽",
    "落落莓",
    "嘟嘟莲",
    "小灯草",
    "慕风蘑菇",
    "琉璃百合",
    "琉璃袋",
    "霓裳花",
    "绝云椒椒",
    "石珀",
    "夜泊石",
    "鸣草",
    "晶化骨髓",
    "甜甜花",
    "日落果",
    "树莓",
    "蘑菇",
    "松果",
    "精致的宝箱",
    "普通的宝箱",
    "珍贵的宝箱",
    "华丽的宝箱",
    "奇馈宝箱",
    "调查",
    "深渊法师",
    "地脉衍出",
    "破损的面具",
    "污秽的面具",
    "不祥的面具",
    "地脉的旧枝",
    "地脉的枯叶",
    "地脉的新芽",
    "混沌装置",
    "传送",
    "追踪",
    "停止追踪",
    "七天神像",
)


def normalize_genshin_text(
    raw: str,
    lexicon: Iterable[str] = DEFAULT_GENSHIN_LEXICON,
    cutoff: float = 0.68,
) -> str:
    """Clean OCR whitespace and fuzzy-snap close matches to known Genshin material terms."""
    cleaned = "".join(str(raw).split()).strip()
    if not cleaned:
        return ""
    lex_list = list(lexicon)
    if cleaned in lex_list:
        return cleaned
    for term in lex_list:
        if term in cleaned and len(term) >= 2:
            return term
    if len(cleaned) >= 2:
        hits = difflib.get_close_matches(cleaned, lex_list, n=1, cutoff=cutoff)
        if hits:
            return hits[0]
    return cleaned


class PickupOCR:
    """Lazy-loaded CPU RapidOCR reader with graceful no-op fallback if uninstalled."""

    def __init__(
        self,
        enabled: bool = True,
        ocr_fn: Callable[[np.ndarray], list[str]] | None = None,
        lexicon: Iterable[str] = DEFAULT_GENSHIN_LEXICON,
    ) -> None:
        self.enabled = bool(enabled)
        self._ocr_fn = ocr_fn
        self.lexicon = tuple(lexicon)
        self._engine = None
        self._load_attempted = False

    @property
    def backend_name(self) -> str:
        if self._ocr_fn is not None:
            return "injected"
        if self._engine is not None:
            return "rapidocr"
        return "disabled"

    def _ensure_engine(self) -> None:
        if self._ocr_fn is not None or self._load_attempted or not self.enabled:
            return
        self._load_attempted = True
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            try:
                self._engine = RapidOCR(use_cls=False)
            except TypeError:
                self._engine = RapidOCR()
        except Exception:
            self._engine = None

    def read_lines(self, crop_bgr: np.ndarray) -> list[str]:
        if not self.enabled or crop_bgr is None or crop_bgr.size == 0:
            return []
        if self._ocr_fn is not None:
            raw_lines = self._ocr_fn(crop_bgr)
        else:
            self._ensure_engine()
            if self._engine is None:
                return []
            try:
                res, _ = self._engine(crop_bgr)
            except Exception:
                return []
            raw_lines = []
            if res:
                for item in res:
                    if len(item) >= 2 and isinstance(item[1], str):
                        raw_lines.append(item[1])
        out: list[str] = []
        for line in raw_lines:
            norm = normalize_genshin_text(line, lexicon=self.lexicon)
            if norm and norm not in out:
                out.append(norm)
        return out

    def read_interact_items(self, frame_bgr: np.ndarray) -> tuple[str, ...]:
        """Crop the right-side 'F' interaction prompt stack on 16:9 Genshin HUD."""
        if frame_bgr is None or frame_bgr.size == 0:
            return ()
        h, w = frame_bgr.shape[:2]
        roi = frame_bgr[int(h * 0.42) : int(h * 0.72), int(w * 0.56) : int(w * 0.78)]
        return tuple(self.read_lines(roi))

    def read_pickup_toasts(self, frame_bgr: np.ndarray) -> tuple[str, ...]:
        """Crop the left-side obtained-item toast region on 16:9 Genshin HUD."""
        if frame_bgr is None or frame_bgr.size == 0:
            return ()
        h, w = frame_bgr.shape[:2]
        roi = frame_bgr[int(h * 0.46) : int(h * 0.78), int(w * 0.04) : int(w * 0.28)]
        return tuple(self.read_lines(roi))

    def match_target(self, items: Iterable[str], target: str) -> str | None:
        t = target.strip()
        if not t:
            return None
        for item in items:
            if t in item or item in t:
                return item
            if len(item) >= 2 and difflib.SequenceMatcher(None, item, t).ratio() >= 0.72:
                return item
        return None


class AsyncOCRWorker:
    """Single-slot latest-frame async OCR worker keeping S1PerceptionThread non-blocking."""

    def __init__(self, ocr: PickupOCR) -> None:
        self.ocr = ocr
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: tuple[np.ndarray, float] | None = None
        self._latest_interact: tuple[str, ...] = ()
        self._latest_toasts: tuple[str, ...] = ()
        self._latest_ts: float = -1e9
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="kidou-ocr-async", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def submit(self, frame_bgr: np.ndarray, ts_mono: float | None = None) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return
        ts = time.monotonic() if ts_mono is None else ts_mono
        with self._cond:
            self._pending = (frame_bgr.copy(), ts)
            self._cond.notify()

    def latest(self) -> tuple[tuple[str, ...], tuple[str, ...], float]:
        with self._lock:
            return self._latest_interact, self._latest_toasts, self._latest_ts

    def _run(self) -> None:
        while not self._stop_event.is_set():
            item: tuple[np.ndarray, float] | None = None
            with self._cond:
                while self._pending is None and not self._stop_event.is_set():
                    self._cond.wait(timeout=0.2)
                if self._stop_event.is_set():
                    break
                item = self._pending
                self._pending = None
            if item is None:
                continue
            frame_bgr, ts = item
            try:
                interact = self.ocr.read_interact_items(frame_bgr)
                toasts = self.ocr.read_pickup_toasts(frame_bgr)
                with self._lock:
                    self._latest_interact = interact
                    self._latest_toasts = toasts
                    self._latest_ts = ts
            except Exception:
                continue
