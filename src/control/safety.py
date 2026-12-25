"""Administrator privilege checks, global F12 emergency stop, and held-key tracking."""

from __future__ import annotations

import ctypes
import threading
import time
from typing import Callable

try:
    from pynput import keyboard as pynput_keyboard  # type: ignore
except Exception:  # pragma: no cover
    pynput_keyboard = None


class EmergencyStopTriggered(RuntimeError):
    """Raised immediately whenever the user triggers the global emergency stop."""


def is_admin() -> bool:
    """Return True if the current process is elevated on Windows."""
    if not hasattr(ctypes, "windll"):
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


class SafetyGuard:
    """Global emergency stop controller with tracked key/button release guarantees."""

    def __init__(self, stop_key: str = "f12") -> None:
        self.stop_key = stop_key.lower()
        self.stop_event = threading.Event()
        self.stop_reason: str = ""

        self._lock = threading.Lock()
        self._held_keys: set[str] = set()
        self._held_mouse: set[str] = set()
        self._release_callbacks: list[Callable[[], None]] = []
        self._preempt_callbacks: list[Callable[[str], None]] = []
        self._listener = None

    def register_release_callback(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._release_callbacks.append(callback)

    def register_preempt_callback(self, callback: Callable[[str], None]) -> None:
        """Register a listener invoked when human preemption interrupts active automation."""
        with self._lock:
            self._preempt_callbacks.append(callback)

    def notify_preempt(self, reason: str = "human_override") -> None:
        """Release all held inputs and notify preemption listeners without latching stop_event."""
        self.release_all()
        with self._lock:
            callbacks = list(self._preempt_callbacks)
        for cb in callbacks:
            try:
                cb(reason)
            except Exception:
                pass

    def mark_key_down(self, key: str) -> None:
        with self._lock:
            self._held_keys.add(key.lower())

    def mark_key_up(self, key: str) -> None:
        with self._lock:
            self._held_keys.discard(key.lower())

    def mark_mouse_down(self, button: str) -> None:
        with self._lock:
            self._held_mouse.add(button.lower())

    def mark_mouse_up(self, button: str) -> None:
        with self._lock:
            self._held_mouse.discard(button.lower())

    def get_held_state(self) -> tuple[set[str], set[str]]:
        with self._lock:
            return set(self._held_keys), set(self._held_mouse)

    def start_hotkey_listener(self) -> bool:
        """Start background global hotkey watcher (e.g. F12)."""
        if pynput_keyboard is None or self._listener is not None:
            return False

        target_key = getattr(pynput_keyboard.Key, self.stop_key, None)

        def _on_press(key) -> None:
            matched = False
            if target_key is not None and key == target_key:
                matched = True
            elif hasattr(key, "char") and key.char and key.char.lower() == self.stop_key:
                matched = True
            if matched:
                self.trigger(f"用户按下全局急停键 [{self.stop_key.upper()}]")

        self._listener = pynput_keyboard.Listener(on_press=_on_press)
        self._listener.daemon = True
        self._listener.start()
        return True

    def stop_hotkey_listener(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

    def trigger(self, reason: str = "Emergency stop triggered") -> None:
        """Immediately halt all actions and release every held key/mouse button."""
        already_stopped = self.stop_event.is_set()
        self.stop_reason = reason
        self.stop_event.set()
        if not already_stopped:
            self.release_all()

    def release_all(self) -> None:
        with self._lock:
            callbacks = list(self._release_callbacks)
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass

    def reset(self) -> None:
        self.stop_event.clear()
        self.stop_reason = ""

    def check_or_raise(self) -> None:
        if self.stop_event.is_set():
            raise EmergencyStopTriggered(self.stop_reason or "Emergency stop triggered")

    def sleep(self, seconds: float, slice_sec: float = 0.02) -> None:
        """Interruptible sleep that aborts within ~20ms if emergency stop is triggered."""
        deadline = time.perf_counter() + max(0.0, float(seconds))
        while True:
            self.check_or_raise()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return
            time.sleep(min(slice_sec, remaining))
