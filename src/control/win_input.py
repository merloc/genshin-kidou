"""Win32 SendInput driver with DirectInput hardware scan codes & 3D relative mouse delta."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import math
import time

from src.control.safety import SafetyGuard

# Win32 SendInput constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

# DirectInput / PS2 Set 1 hardware scan codes (required for Genshin Impact)
SCAN_CODES: dict[str, int] = {
    "esc": 0x01,
    "1": 0x02,
    "2": 0x03,
    "3": 0x04,
    "4": 0x05,
    "5": 0x06,
    "6": 0x07,
    "7": 0x08,
    "8": 0x09,
    "9": 0x0A,
    "0": 0x0B,
    "minus": 0x0C,
    "equals": 0x0D,
    "backspace": 0x0E,
    "tab": 0x0F,
    "q": 0x10,
    "w": 0x11,
    "e": 0x12,
    "r": 0x13,
    "t": 0x14,
    "y": 0x15,
    "u": 0x16,
    "i": 0x17,
    "o": 0x18,
    "p": 0x19,
    "enter": 0x1C,
    "ctrl": 0x1D,
    "a": 0x1E,
    "s": 0x1F,
    "d": 0x20,
    "f": 0x21,
    "g": 0x22,
    "h": 0x23,
    "j": 0x24,
    "k": 0x25,
    "l": 0x26,
    "shift": 0x2A,
    "z": 0x2C,
    "x": 0x2D,
    "c": 0x2E,
    "v": 0x2F,
    "b": 0x30,
    "n": 0x31,
    "m": 0x32,
    "alt": 0x38,
    "space": 0x39,
    "f1": 0x3B,
    "f2": 0x3C,
    "f3": 0x3D,
    "f4": 0x3E,
    "f5": 0x3F,
    "f6": 0x40,
    "f7": 0x41,
    "f8": 0x42,
    "f9": 0x43,
    "f10": 0x44,
    "f11": 0x57,
    "f12": 0x58,
    # Extended keys
    "up": 0x48,
    "left": 0x4B,
    "right": 0x4D,
    "down": 0x50,
}

EXTENDED_KEYS: set[str] = {"up", "down", "left", "right"}

# Magic tag stamped into dwExtraInfo for every synthetic SendInput event ("KIDO")
# so HumanOverrideHook can distinguish AI-injected events from real human input.
KIDOU_INJECT_MAGIC = 0x4B49444F

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


class WinInputDriver:
    """Non-intrusive hardware-scancode keyboard & mouse driver for Genshin Impact."""

    def __init__(self, safety: SafetyGuard, dry_run: bool = False) -> None:
        self.safety = safety
        self.dry_run = dry_run
        self.action_log: list[str] = []
        self.safety.register_release_callback(self.release_all)

    def _send_input(self, inp: INPUT) -> None:
        if self.dry_run:
            return
        if not hasattr(ctypes, "windll"):
            return
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def _resolve_scan_code(self, key: str) -> tuple[int, int]:
        k = key.strip().lower()
        if k not in SCAN_CODES:
            raise ValueError(f"Unsupported key '{key}'. Supported: {sorted(SCAN_CODES.keys())}")
        ext = KEYEVENTF_EXTENDEDKEY if k in EXTENDED_KEYS else 0
        return SCAN_CODES[k], ext

    def key_down(self, key: str) -> None:
        self.safety.check_or_raise()
        scan, ext = self._resolve_scan_code(key)
        self.safety.mark_key_down(key)
        self.action_log.append(f"key_down:{key.lower()}")
        inp = INPUT(
            type=INPUT_KEYBOARD,
            ki=KEYBDINPUT(
                wVk=0,
                wScan=scan,
                dwFlags=KEYEVENTF_SCANCODE | ext,
                time=0,
                dwExtraInfo=KIDOU_INJECT_MAGIC,
            ),
        )
        self._send_input(inp)

    def key_up(self, key: str, bypass_stop_check: bool = False) -> None:
        if not bypass_stop_check:
            self.safety.check_or_raise()
        scan, ext = self._resolve_scan_code(key)
        self.safety.mark_key_up(key)
        self.action_log.append(f"key_up:{key.lower()}")
        inp = INPUT(
            type=INPUT_KEYBOARD,
            ki=KEYBDINPUT(
                wVk=0,
                wScan=scan,
                dwFlags=KEYEVENTF_SCANCODE | KEYEVENTF_KEYUP | ext,
                time=0,
                dwExtraInfo=KIDOU_INJECT_MAGIC,
            ),
        )
        self._send_input(inp)

    def press_key(self, key: str, hold_sec: float = 0.06) -> None:
        self.key_down(key)
        try:
            self.safety.sleep(hold_sec)
        finally:
            self.key_up(key, bypass_stop_check=True)

    def hold_key(self, key: str, duration_sec: float) -> None:
        self.key_down(key)
        try:
            self.safety.sleep(duration_sec)
        finally:
            self.key_up(key, bypass_stop_check=True)

    def move_mouse_abs(self, screen_x: int, screen_y: int) -> None:
        self.safety.check_or_raise()
        self.action_log.append(f"move_abs:{screen_x},{screen_y}")
        if self.dry_run or not hasattr(ctypes, "windll"):
            return
        user32 = ctypes.windll.user32
        vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
        vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
        vw = max(1, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
        vh = max(1, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
        norm_x = int(round(((screen_x - vx) * 65535) / max(1, vw - 1)))
        norm_y = int(round(((screen_y - vy) * 65535) / max(1, vh - 1)))
        inp = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=norm_x,
                dy=norm_y,
                mouseData=0,
                dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                time=0,
                dwExtraInfo=KIDOU_INJECT_MAGIC,
            ),
        )
        self._send_input(inp)

    def mouse_down(self, button: str = "left") -> None:
        self.safety.check_or_raise()
        b = button.lower()
        flag_map = {
            "left": MOUSEEVENTF_LEFTDOWN,
            "right": MOUSEEVENTF_RIGHTDOWN,
            "middle": MOUSEEVENTF_MIDDLEDOWN,
        }
        if b not in flag_map:
            raise ValueError(f"Unsupported mouse button: {button}")
        self.safety.mark_mouse_down(b)
        self.action_log.append(f"mouse_down:{b}")
        inp = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=flag_map[b],
                time=0,
                dwExtraInfo=KIDOU_INJECT_MAGIC,
            ),
        )
        self._send_input(inp)

    def mouse_up(self, button: str = "left", bypass_stop_check: bool = False) -> None:
        if not bypass_stop_check:
            self.safety.check_or_raise()
        b = button.lower()
        flag_map = {
            "left": MOUSEEVENTF_LEFTUP,
            "right": MOUSEEVENTF_RIGHTUP,
            "middle": MOUSEEVENTF_MIDDLEUP,
        }
        if b not in flag_map:
            raise ValueError(f"Unsupported mouse button: {button}")
        self.safety.mark_mouse_up(b)
        self.action_log.append(f"mouse_up:{b}")
        inp = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=0,
                dwFlags=flag_map[b],
                time=0,
                dwExtraInfo=KIDOU_INJECT_MAGIC,
            ),
        )
        self._send_input(inp)

    def click_abs(self, screen_x: int, screen_y: int, button: str = "left", hold_sec: float = 0.05) -> None:
        self.move_mouse_abs(screen_x, screen_y)
        self.safety.sleep(0.03)
        self.mouse_down(button)
        try:
            self.safety.sleep(hold_sec)
        finally:
            self.mouse_up(button, bypass_stop_check=True)

    def move_mouse_rel(self, dx: int, dy: int, steps: int | None = None, step_delay: float = 0.008) -> None:
        """Send smooth relative mouse movement for 3D Genshin camera rotation."""
        self.safety.check_or_raise()
        self.action_log.append(f"move_rel:{dx},{dy}")
        total = max(abs(dx), abs(dy))
        if total == 0:
            return
        n_steps = steps if steps is not None else max(1, min(30, int(math.ceil(total / 25.0))))
        acc_x = 0.0
        acc_y = 0.0
        sent_x = 0
        sent_y = 0
        for i in range(1, n_steps + 1):
            self.safety.check_or_raise()
            acc_x = (dx * i) / n_steps
            acc_y = (dy * i) / n_steps
            step_x = int(round(acc_x)) - sent_x
            step_y = int(round(acc_y)) - sent_y
            sent_x += step_x
            sent_y += step_y
            if step_x != 0 or step_y != 0:
                inp = INPUT(
                    type=INPUT_MOUSE,
                    mi=MOUSEINPUT(
                        dx=step_x,
                        dy=step_y,
                        mouseData=0,
                        dwFlags=MOUSEEVENTF_MOVE,
                        time=0,
                        dwExtraInfo=KIDOU_INJECT_MAGIC,
                    ),
                )
                self._send_input(inp)
            if i < n_steps and step_delay > 0:
                self.safety.sleep(step_delay)

    def scroll(self, delta: int) -> None:
        self.safety.check_or_raise()
        self.action_log.append(f"scroll:{delta}")
        inp = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=wintypes.DWORD(delta & 0xFFFFFFFF),
                dwFlags=MOUSEEVENTF_WHEEL,
                time=0,
                dwExtraInfo=KIDOU_INJECT_MAGIC,
            ),
        )
        self._send_input(inp)

    def release_all(self) -> None:
        """Force-release every tracked key and mouse button (safe during emergency stop)."""
        held_keys, held_mouse = self.safety.get_held_state()
        for k in list(held_keys):
            try:
                self.key_up(k, bypass_stop_check=True)
            except Exception:
                pass
        for b in list(held_mouse):
            try:
                self.mouse_up(b, bypass_stop_check=True)
            except Exception:
                pass
        if held_keys or held_mouse:
            time.sleep(0.01)
