"""60Hz non-blocking ServoController with EMA yaw smoothing, TTL expiry, and click/yaw mutex."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from src.config import S0Config
from src.control.safety import EmergencyStopTriggered
from src.control.win_input import WinInputDriver
from src.runtime.bus import RuntimeBus
from src.runtime.types import MotionIntent


class ServoController:
    """Translates latest MotionIntent into smooth, cancellable 60Hz WinInput actions."""

    def __init__(
        self,
        bus: RuntimeBus,
        driver: WinInputDriver,
        s0_config: S0Config,
        hz: int = 60,
        preemption_hook: Any | None = None,
        on_action: Callable[[MotionIntent, dict[str, Any]], None] | None = None,
    ) -> None:
        self.bus = bus
        self.driver = driver
        self.s0_config = s0_config
        self.hz = max(10, int(hz))
        self.preemption_hook = preemption_hook
        self.on_action = on_action

        self._held_move_keys: set[str] = set()
        self._smooth_yaw_dps: float = 0.0
        self._smooth_pitch_dps: float = 0.0
        self._yaw_px_accum: float = 0.0
        self._pitch_px_accum: float = 0.0
        self._last_tick_mono: float | None = None
        self._yaw_suspend_ticks: int = 0
        self._last_clicked_token: tuple[int, float, tuple[int, int]] | None = None
        self._last_tapped_token: tuple[int, float, tuple[str, ...]] | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _sync_move_keys(self, target_keys: set[str]) -> None:
        for key in list(self._held_move_keys - target_keys):
            self.driver.key_up(key, bypass_stop_check=True)
            self._held_move_keys.discard(key)
        for key in sorted(target_keys - self._held_move_keys):
            self.driver.key_down(key)
            self._held_move_keys.add(key)

    def release_all_held(self) -> None:
        for key in list(self._held_move_keys):
            try:
                self.driver.key_up(key, bypass_stop_check=True)
            except Exception:
                pass
        self._held_move_keys.clear()
        self._smooth_yaw_dps = 0.0
        self._smooth_pitch_dps = 0.0
        self._yaw_px_accum = 0.0
        self._pitch_px_accum = 0.0

    def tick(self, now_mono: float | None = None) -> bool:
        """Execute a single deterministic servo tick. Returns True if an active intent ran."""
        now = time.monotonic() if now_mono is None else now_mono
        if self._last_tick_mono is None:
            dt = 1.0 / self.hz
        else:
            dt = max(1e-3, min(0.1, now - self._last_tick_mono))
        self._last_tick_mono = now

        if self.bus.bgi_locked or self.driver.safety.stop_event.is_set():
            self.release_all_held()
            return False

        if self.preemption_hook is not None and self.preemption_hook.is_in_cooldown(now):
            self.release_all_held()
            return False

        intent = self.bus.consume_active_intent(now)
        if intent is None:
            self.release_all_held()
            return False

        # Compute desired movement keys
        desired: set[str] = set()
        if intent.move_y > 0.2:
            desired.add("w")
        elif intent.move_y < -0.2:
            desired.add("s")
        if intent.move_x > 0.2:
            desired.add("d")
        elif intent.move_x < -0.2:
            desired.add("a")
        if intent.sprint and desired:
            desired.add("shift")
        self._sync_move_keys(desired)

        # Jump pulse if requested
        if intent.jump:
            self.driver.press_key("space", hold_sec=0.03)

        # One-shot key taps per intent token
        if intent.tap_keys:
            tap_token = (intent.epoch_id, intent.base_frame_ts, intent.tap_keys)
            if tap_token != self._last_tapped_token:
                self._last_tapped_token = tap_token
                for k in intent.tap_keys:
                    self.driver.press_key(k, hold_sec=0.04)

        # Mouse click: combat attacks click in-place without jerking 3D camera or suspending yaw;
        # UI clicks use absolute positioning and suspend relative 3D yaw for >=2 ticks.
        if intent.click_norm_xy is not None:
            click_token = (intent.epoch_id, intent.base_frame_ts, intent.click_norm_xy)
            if click_token != self._last_clicked_token:
                self._last_clicked_token = click_token
                if intent.source == "combat":
                    self.driver.mouse_down(intent.click_button)
                    try:
                        self.driver.safety.sleep(0.03)
                    finally:
                        self.driver.mouse_up(intent.click_button, bypass_stop_check=True)
                else:
                    self._yaw_suspend_ticks = 2
                    self._smooth_yaw_dps = 0.0
                    self._smooth_pitch_dps = 0.0
                    frame = self.bus.get_latest_frame()
                    if frame is not None:
                        sx, sy = frame.window_rect.norm_to_screen(
                            intent.click_norm_xy[0], intent.click_norm_xy[1]
                        )
                        self.driver.click_abs(sx, sy, button=intent.click_button, hold_sec=0.03)
                    if self.on_action is not None:
                        self.on_action(intent, {"clicked": intent.click_norm_xy})
                    return True

        # 3D relative camera yaw/pitch smoothing + clamping
        dx_px = 0
        dy_px = 0
        if self._yaw_suspend_ticks > 0:
            self._yaw_suspend_ticks -= 1
            self._smooth_yaw_dps = 0.0
            self._smooth_pitch_dps = 0.0
        else:
            max_rate = float(self.s0_config.max_yaw_rate_dps)
            alpha = max(0.05, min(1.0, float(self.s0_config.yaw_smoothing_alpha)))
            target_yaw = max(-max_rate, min(max_rate, float(intent.yaw_rate_dps)))
            target_pitch = max(-max_rate, min(max_rate, float(intent.pitch_rate_dps)))
            self._smooth_yaw_dps += alpha * (target_yaw - self._smooth_yaw_dps)
            self._smooth_pitch_dps += alpha * (target_pitch - self._smooth_pitch_dps)

            gain = float(self.s0_config.yaw_gain_px_per_deg)
            self._yaw_px_accum += self._smooth_yaw_dps * dt * gain
            self._pitch_px_accum += self._smooth_pitch_dps * dt * gain
            dx_px = int(self._yaw_px_accum)
            dy_px = int(self._pitch_px_accum)
            self._yaw_px_accum -= dx_px
            self._pitch_px_accum -= dy_px
            if dx_px != 0 or dy_px != 0:
                self.driver.move_mouse_rel(dx_px, dy_px, steps=1, step_delay=0.0)

        if self.on_action is not None:
            self.on_action(
                intent,
                {"held": sorted(desired), "dx_px": dx_px, "dy_px": dy_px},
            )
        return True

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="kidou-servo", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self.release_all_held()

    def _run(self) -> None:
        interval = 1.0 / self.hz
        while not self._stop_event.is_set():
            t0 = time.monotonic()
            try:
                self.tick(t0)
            except EmergencyStopTriggered:
                self.release_all_held()
                break
            except Exception:
                self.release_all_held()
            rem = interval - (time.monotonic() - t0)
            if rem > 0:
                self._stop_event.wait(timeout=rem)
