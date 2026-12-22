"""High-level Genshin action primitives invoked by the VLM brain or local navigator."""

from __future__ import annotations

import random
import time
from typing import Callable

from src.capture.screen import WindowRect
from src.config import ControlConfig
from src.control.win_input import WinInputDriver


class ActionPrimitives:
    """Translates high-level tool calls into human-like, emergency-stoppable inputs."""

    def __init__(
        self,
        driver: WinInputDriver,
        control_config: ControlConfig,
        window_rect_provider: Callable[[], WindowRect | None],
    ) -> None:
        self.driver = driver
        self.cfg = control_config
        self._get_rect = window_rect_provider

    def _human_delay(self) -> float:
        lo = min(self.cfg.action_delay_ms_min, self.cfg.action_delay_ms_max) / 1000.0
        hi = max(self.cfg.action_delay_ms_min, self.cfg.action_delay_ms_max) / 1000.0
        return random.uniform(lo, hi)

    def click_ui(self, x_norm: int, y_norm: int, button: str = "left") -> str:
        rect = self._get_rect()
        if rect is None:
            raise RuntimeError("Cannot click_ui: game window rect is unavailable.")
        px, py = rect.norm_to_screen(x_norm, y_norm)
        jitter = max(0, self.cfg.click_jitter_px)
        if jitter > 0:
            px += random.randint(-jitter, jitter)
            py += random.randint(-jitter, jitter)
        self.driver.click_abs(px, py, button=button)
        self.driver.safety.sleep(self._human_delay())
        return f"clicked ({x_norm}, {y_norm}) -> screen ({px}, {py}) [{button}]"

    def press_key(self, key: str, count: int = 1) -> str:
        n = max(1, min(20, int(count)))
        for i in range(n):
            self.driver.press_key(key, hold_sec=random.uniform(0.045, 0.085))
            if i < n - 1:
                self.driver.safety.sleep(self._human_delay())
        return f"pressed '{key}' x{n}"

    def move_forward(
        self,
        seconds: float,
        sprint: bool = False,
        spam_f: bool = False,
    ) -> str:
        dur = max(0.1, min(30.0, float(seconds)))
        self.driver.key_down("w")
        try:
            if sprint:
                self.driver.safety.sleep(0.06)
                self.driver.press_key("shift", hold_sec=0.06)
            deadline = time.perf_counter() + dur
            next_f = time.perf_counter() + 0.15
            while True:
                self.driver.safety.check_or_raise()
                now = time.perf_counter()
                if now >= deadline:
                    break
                if spam_f and now >= next_f:
                    self.driver.press_key("f", hold_sec=0.04)
                    next_f = time.perf_counter() + 0.22
                self.driver.safety.sleep(min(0.03, max(0.0, deadline - time.perf_counter())))
        finally:
            self.driver.key_up("w", bypass_stop_check=True)
        return f"moved forward {dur:.2f}s (sprint={sprint}, spam_f={spam_f})"

    def turn_camera(self, dx_deg: float, dy_deg: float = 0.0) -> str:
        scale = self.cfg.mouse_sensitivity_scale
        dx_px = int(round(float(dx_deg) * scale))
        dy_px = int(round(float(dy_deg) * scale))
        self.driver.move_mouse_rel(dx_px, dy_px)
        self.driver.safety.sleep(self._human_delay())
        return f"turned camera dx={dx_deg:.1f}deg ({dx_px}px), dy={dy_deg:.1f}deg ({dy_px}px)"

    def wait_and_observe(self, seconds: float = 2.0) -> str:
        dur = max(0.1, min(20.0, float(seconds)))
        self.driver.safety.sleep(dur)
        return f"waited {dur:.2f}s"

    def scan_and_collect_nearby(self, seconds: float = 4.0) -> str:
        """Sweep camera slowly while spamming F and taking tiny steps to collect nearby drops/flowers/chests."""
        dur = max(0.3, min(15.0, float(seconds)))
        deadline = time.perf_counter() + dur
        next_sweep = time.perf_counter() + 0.55
        f_presses = 0
        sweeps = 0
        try:
            while True:
                self.driver.safety.check_or_raise()
                now = time.perf_counter()
                if now >= deadline:
                    break
                self.driver.press_key("f", hold_sec=0.04)
                f_presses += 1
                if now >= next_sweep:
                    self.turn_camera(35.0, 0.0)
                    self.driver.key_down("w")
                    try:
                        self.driver.safety.sleep(min(0.12, max(0.0, deadline - time.perf_counter())))
                    finally:
                        self.driver.key_up("w", bypass_stop_check=True)
                    sweeps += 1
                    next_sweep = time.perf_counter() + 0.55
                self.driver.safety.sleep(min(0.14, max(0.0, deadline - time.perf_counter())))
        finally:
            self.driver.key_up("w", bypass_stop_check=True)
        return f"scanned and collected for {dur:.2f}s (f_presses={f_presses}, sweeps={sweeps})"
