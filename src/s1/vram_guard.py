"""RTX 4070 Ti (12GB) VRAM watchdog throttling S1 GPU models before Genshin OOMs."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class VramStatus:
    free_gb: float | None
    total_gb: float | None
    throttle_depth: bool
    disable_detector: bool
    source: str = "unavailable"


def _probe_vram_default() -> tuple[float, float, str] | None:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return (free_b / (1024**3), total_b / (1024**3), "torch")
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if out:
            first = out.splitlines()[0]
            free_mib, total_mib = [float(x.strip()) for x in first.split(",")[:2]]
            return (free_mib / 1024.0, total_mib / 1024.0, "nvidia-smi")
    except Exception:
        pass
    return None


class VramWatchdog:
    """Polls free GPU memory at low frequency and recommends S1 degradation levels."""

    def __init__(
        self,
        min_free_gb: float = 1.5,
        check_interval_sec: float = 2.0,
        probe_fn: Callable[[], tuple[float, float, str] | None] | None = None,
    ) -> None:
        self.min_free_gb = max(0.3, float(min_free_gb))
        self.check_interval_sec = max(0.2, float(check_interval_sec))
        self._probe_fn = probe_fn or _probe_vram_default
        self._last_check_ts: float = -1e9
        self._last_status = VramStatus(
            free_gb=None, total_gb=None, throttle_depth=False, disable_detector=False
        )

    def check(self, now_mono: float | None = None, force: bool = False) -> VramStatus:
        now = time.monotonic() if now_mono is None else now_mono
        if not force and (now - self._last_check_ts) < self.check_interval_sec:
            return self._last_status
        self._last_check_ts = now
        res = self._probe_fn()
        if res is None:
            self._last_status = VramStatus(
                free_gb=None, total_gb=None, throttle_depth=False, disable_detector=False
            )
            return self._last_status
        free_gb, total_gb, src = res
        throttle_depth = free_gb < self.min_free_gb
        disable_detector = free_gb < (self.min_free_gb * 0.65)
        self._last_status = VramStatus(
            free_gb=round(free_gb, 3),
            total_gb=round(total_gb, 3),
            throttle_depth=throttle_depth,
            disable_detector=disable_detector,
            source=src,
        )
        return self._last_status
