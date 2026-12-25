"""HumanOverrideHook distinguishing real physical input from KIDOU_INJECT_MAGIC events."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import math
import queue
import threading
import time
from typing import Callable

from src.control.safety import SafetyGuard
from src.control.win_input import KIDOU_INJECT_MAGIC
from src.runtime.bus import RuntimeBus

_WH_KEYBOARD_LL = 13
_WH_MOUSE_LL = 14
_WM_KEYDOWN = 0x0100
_WM_SYSKEYDOWN = 0x0104
_WM_MOUSEMOVE = 0x0200
_WM_LBUTTONDOWN = 0x0201
_WM_RBUTTONDOWN = 0x0204
_WM_QUIT = 0x0012
_VK_F12 = 0x7B


class _POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", _POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HumanOverrideHook:
    """Low-latency preemption monitor filtering synthetic dwExtraInfo == KIDOU_INJECT_MAGIC."""

    def __init__(
        self,
        bus: RuntimeBus,
        safety: SafetyGuard,
        mouse_preempt_px: int = 18,
        cooldown_sec: float = 2.0,
        enabled: bool = True,
        on_override: Callable[[str, dict], None] | None = None,
    ) -> None:
        self.bus = bus
        self.safety = safety
        self.mouse_preempt_px = max(4, int(mouse_preempt_px))
        self.cooldown_sec = max(0.2, float(cooldown_sec))
        self.enabled = bool(enabled)
        self.on_override = on_override

        self.cooldown_until: float = 0.0
        self._event_q: queue.Queue[tuple[str, int, int, int, str, float]] = queue.Queue(maxsize=256)
        self._stop_event = threading.Event()
        self._hook_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._hook_thread_id: int = 0
        self._last_pt: tuple[int, int] | None = None
        self.hook_active: bool = False

    def is_in_cooldown(self, now_mono: float | None = None) -> bool:
        now = time.monotonic() if now_mono is None else now_mono
        return now < self.cooldown_until

    def process_raw_event(
        self,
        kind: str,
        extra_info: int,
        dx: int = 0,
        dy: int = 0,
        key_name: str = "",
        now_mono: float | None = None,
    ) -> bool:
        """Pure-Python event filter returning True iff a real human override was triggered."""
        if not self.enabled:
            return False
        if int(extra_info) == KIDOU_INJECT_MAGIC:
            return False

        now = time.monotonic() if now_mono is None else now_mono
        k_low = key_name.strip().lower()
        if kind == "key" and k_low == self.safety.stop_key:
            return False

        triggered = False
        reason = ""
        if kind == "mouse_move":
            if math.hypot(dx, dy) >= self.mouse_preempt_px:
                triggered = True
                reason = f"human_override:mouse_move({dx},{dy})"
        elif kind == "mouse_click":
            triggered = True
            reason = "human_override:mouse_click"
        elif kind == "key":
            triggered = True
            reason = f"human_override:key({k_low or 'unknown'})"

        if not triggered:
            return False

        self.cooldown_until = now + self.cooldown_sec
        self.bus.bump_epoch(reason)
        self.safety.notify_preempt(reason)
        if self.on_override is not None:
            try:
                self.on_override(
                    "HUMAN_OVERRIDE",
                    {"kind": kind, "dx": dx, "dy": dy, "key": k_low, "reason": reason},
                )
            except Exception:
                pass
        return True

    def start(self) -> None:
        if not self.enabled:
            return
        self._stop_event.clear()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(
                target=self._drain_loop, name="kidou-preempt-worker", daemon=True
            )
            self._worker_thread.start()
        if hasattr(ctypes, "windll") and (
            self._hook_thread is None or not self._hook_thread.is_alive()
        ):
            self._hook_thread = threading.Thread(
                target=self._win32_hook_loop, name="kidou-ll-hook", daemon=True
            )
            self._hook_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if hasattr(ctypes, "windll") and self._hook_thread_id:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._hook_thread_id, _WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._hook_thread is not None and self._hook_thread.is_alive():
            self._hook_thread.join(timeout=1.5)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._hook_thread = None
        self._worker_thread = None
        self.hook_active = False

    def _drain_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                kind, extra, dx, dy, key_name, ts = self._event_q.get(timeout=0.05)
            except queue.Empty:
                continue
            self.process_raw_event(kind, extra, dx=dx, dy=dy, key_name=key_name, now_mono=ts)

    def _enqueue_fast(self, item: tuple[str, int, int, int, str, float]) -> None:
        try:
            self._event_q.put_nowait(item)
        except queue.Full:
            pass

    def _win32_hook_loop(self) -> None:  # pragma: no cover - Windows LL hook loop
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._hook_thread_id = int(kernel32.GetCurrentThreadId())

        HOOKPROC = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM
        )

        def _mouse_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0:
                info = ctypes.cast(l_param, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                extra = int(info.dwExtraInfo)
                if extra != KIDOU_INJECT_MAGIC:
                    if w_param == _WM_MOUSEMOVE:
                        pt = (int(info.pt.x), int(info.pt.y))
                        if self._last_pt is not None:
                            dx = pt[0] - self._last_pt[0]
                            dy = pt[1] - self._last_pt[1]
                            if abs(dx) + abs(dy) >= self.mouse_preempt_px:
                                self._enqueue_fast(
                                    ("mouse_move", extra, dx, dy, "", time.monotonic())
                                )
                        self._last_pt = pt
                    elif w_param in (_WM_LBUTTONDOWN, _WM_RBUTTONDOWN):
                        self._enqueue_fast(("mouse_click", extra, 0, 0, "", time.monotonic()))
            return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

        def _kbd_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and w_param in (_WM_KEYDOWN, _WM_SYSKEYDOWN):
                info = ctypes.cast(l_param, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                extra = int(info.dwExtraInfo)
                if extra != KIDOU_INJECT_MAGIC and int(info.vkCode) != _VK_F12:
                    self._enqueue_fast(
                        ("key", extra, 0, 0, f"vk_{int(info.vkCode)}", time.monotonic())
                    )
            return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

        mouse_cb = HOOKPROC(_mouse_proc)
        kbd_cb = HOOKPROC(_kbd_proc)
        h_mod = kernel32.GetModuleHandleW(None)
        m_hook = user32.SetWindowsHookExW(_WH_MOUSE_LL, mouse_cb, h_mod, 0)
        k_hook = user32.SetWindowsHookExW(_WH_KEYBOARD_LL, kbd_cb, h_mod, 0)
        self.hook_active = bool(m_hook or k_hook)
        try:
            msg = wintypes.MSG()
            while not self._stop_event.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            if m_hook:
                user32.UnhookWindowsHookEx(m_hook)
            if k_hook:
                user32.UnhookWindowsHookEx(k_hook)
            self.hook_active = False
            self._hook_thread_id = 0
