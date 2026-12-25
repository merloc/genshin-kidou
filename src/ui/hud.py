"""Skydive-style topmost translucent click-through HUD overlay for genshin-kidou."""

from __future__ import annotations

import ctypes
import queue
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from src.capture.screen import WindowRect, get_primary_monitor_rect
from src.config import HudConfig

try:
    import winsound  # type: ignore
except Exception:  # pragma: no cover - non-Windows fallback
    winsound = None

# Win32 extended window style constants for click-through topmost overlay
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOPMOST = 0x00000008
_WS_EX_NOACTIVATE = 0x08000000

_BADGE_COLORS = {
    "IDLE": "#64748B",
    "RUNNING": "#38BDF8",
    "NAV": "#22C55E",
    "COMBAT": "#F97316",
    "VLM": "#A78BFA",
    "ALERT": "#FACC15",
    "PREEMPTED": "#FB7185",
    "STOPPED": "#EF4444",
}

_STEP_PREFIX_RE = re.compile(r"\[([RC]\d+\s+S\d+)\]\s*(.*)")
_COST_CNY_RE = re.compile(r"¥([0-9]+(?:\.[0-9]+)?)")
_CLICK_UI_RE = re.compile(
    r"click_ui[^\d]*?(?:\(|x\s*=\s*)?(\d{1,4})\s*[,，]\s*(?:y\s*=\s*)?(\d{1,4})"
)
_NORM_XY_RE = re.compile(r"norm\s*=\s*\(\s*(\d{1,4})\s*[,，]\s*(\d{1,4})\s*\)")


def norm_to_screen_point(x_norm: int, y_norm: int, rect: WindowRect) -> tuple[int, int]:
    """Clamp 0..1000 normalized coordinates and map them to physical screen pixels."""
    cx = max(0, min(1000, int(x_norm)))
    cy = max(0, min(1000, int(y_norm)))
    return rect.norm_to_screen(cx, cy)


@dataclass
class HudSnapshot:
    task_title: str = ""
    backend_label: str = ""
    mode_badge: str = "IDLE"
    progress: str = "-"
    last_action: str = "等待启动..."
    last_thought: str = ""
    vlm_calls: int = 0
    cost_cny: float = 0.0
    alert_text: str = ""
    alert_expires_at: float = 0.0
    history: list[str] = field(default_factory=list)
    click_marker: tuple[int, int, str, float] | None = None
    epoch_id: int = 1
    s1_fps: float = 0.0
    pickup_count: int = 0
    preempted: bool = False
    vram_free_gb: float | None = None


def _apply_win32_click_through(hwnd: int) -> bool:
    """Make a Tkinter HWND click-through, topmost, non-activating, and hidden from capture on Windows."""
    if not hasattr(ctypes, "windll") or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        style = int(get_long(hwnd, _GWL_EXSTYLE))
        new_style = style | _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_TOPMOST | _WS_EX_NOACTIVATE
        set_long(hwnd, _GWL_EXSTYLE, new_style)
        try:
            # WDA_EXCLUDEFROMCAPTURE = 0x11: visible on screen, invisible to DXGI/MSS capture
            user32.SetWindowDisplayAffinity(hwnd, 0x00000011)
        except Exception:
            pass
        return True
    except Exception:
        return False


def _play_alert_beep() -> None:
    if winsound is None:
        return
    try:
        winsound.Beep(1180, 120)
    except Exception:
        pass


class HudOverlay:
    """Thread-safe translucent topmost HUD overlay with optional headless mode."""

    def __init__(
        self,
        hud_config: HudConfig,
        task_title: str,
        backend_label: str = "",
        stop_key: str = "F12",
        window_rect_provider: Callable[[], WindowRect] | None = None,
        headless: bool = False,
        enable_barge_in: bool = False,
        on_user_message: Callable[[str], None] | None = None,
    ) -> None:
        self.hud_config = hud_config
        self.stop_key = stop_key.upper()
        self.window_rect_provider = window_rect_provider or get_primary_monitor_rect
        self.headless = headless
        self.enable_barge_in = bool(enable_barge_in)
        self.on_user_message = on_user_message

        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._history: deque[str] = deque(maxlen=4)
        self._state = HudSnapshot(
            task_title=task_title,
            backend_label=backend_label,
            mode_badge="IDLE",
        )
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._gui_error: Exception | None = None

    def _safe_rect(self) -> WindowRect:
        try:
            rect = self.window_rect_provider()
            if rect is not None:
                return rect
        except Exception:
            pass
        return get_primary_monitor_rect()

    def _apply_command(self, cmd: str, payload: dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            if cmd == "update":
                for key in (
                    "task_title",
                    "backend_label",
                    "mode_badge",
                    "progress",
                    "last_action",
                    "last_thought",
                    "vlm_calls",
                    "cost_cny",
                    "epoch_id",
                    "s1_fps",
                    "pickup_count",
                    "preempted",
                    "vram_free_gb",
                ):
                    if key in payload and payload[key] is not None:
                        setattr(self._state, key, payload[key])
                if payload.get("preempted") and self._state.mode_badge not in ("STOPPED", "ALERT"):
                    self._state.mode_badge = "PREEMPTED"
            elif cmd == "log":
                msg = str(payload.get("msg", "")).strip()
                if msg:
                    self._history.append(msg[:88])
                    self._state.history = list(self._history)
            elif cmd == "alert":
                text = str(payload.get("text", "")).strip()
                duration = float(payload.get("duration_sec", 4.5))
                self._state.alert_text = text[:96]
                self._state.alert_expires_at = now + max(0.5, duration)
                self._state.mode_badge = "ALERT"
            elif cmd == "click":
                x_norm = max(0, min(1000, int(payload.get("x_norm", 500))))
                y_norm = max(0, min(1000, int(payload.get("y_norm", 500))))
                label = str(payload.get("label", ""))
                duration = float(payload.get("duration_sec", 0.75))
                self._state.click_marker = (x_norm, y_norm, label, now + max(0.2, duration))

    def _expire_transient_locked(self, now: float) -> bool:
        changed = False
        if self._state.alert_text and now >= self._state.alert_expires_at:
            self._state.alert_text = ""
            self._state.alert_expires_at = 0.0
            changed = True
        if self._state.click_marker is not None and now >= self._state.click_marker[3]:
            self._state.click_marker = None
            changed = True
        return changed

    def update(
        self,
        *,
        task_title: str | None = None,
        backend_label: str | None = None,
        mode_badge: str | None = None,
        progress: str | None = None,
        last_action: str | None = None,
        last_thought: str | None = None,
        vlm_calls: int | None = None,
        cost_cny: float | None = None,
        epoch_id: int | None = None,
        s1_fps: float | None = None,
        pickup_count: int | None = None,
        preempted: bool | None = None,
        vram_free_gb: float | None = None,
    ) -> None:
        payload = {
            "task_title": task_title,
            "backend_label": backend_label,
            "mode_badge": mode_badge,
            "progress": progress,
            "last_action": last_action,
            "last_thought": last_thought,
            "vlm_calls": vlm_calls,
            "cost_cny": cost_cny,
            "epoch_id": epoch_id,
            "s1_fps": s1_fps,
            "pickup_count": pickup_count,
            "preempted": preempted,
            "vram_free_gb": vram_free_gb,
        }
        self._apply_command("update", payload)
        if not self.headless:
            self._queue.put(("update", payload))

    def submit_user_message(self, text: str) -> bool:
        """Forward a Barge-in command from HUD input bar (or tests) into S2/RuntimeBus."""
        msg = str(text).strip()
        if not msg:
            return False
        self.push_log(f"[插话] {msg}")
        self.update(mode_badge="PREEMPTED", preempted=True, last_action=f"插话: {msg[:60]}")
        if self.on_user_message is not None:
            self.on_user_message(msg)
        return True

    def push_log(self, message: str) -> None:
        payload = {"msg": message}
        self._apply_command("log", payload)
        if not self.headless:
            self._queue.put(("log", payload))

    def trigger_alert(self, text: str, beep: bool | None = None, duration_sec: float = 4.5) -> None:
        should_beep = self.hud_config.oculus_beep if beep is None else bool(beep)
        payload = {"text": text, "duration_sec": duration_sec}
        self._apply_command("alert", payload)
        if should_beep and not self.headless:
            threading.Thread(target=_play_alert_beep, daemon=True).start()
        if not self.headless:
            self._queue.put(("alert", payload))

    def show_click_target(
        self,
        x_norm: int,
        y_norm: int,
        label: str = "",
        duration_sec: float = 0.75,
    ) -> None:
        payload = {
            "x_norm": max(0, min(1000, int(x_norm))),
            "y_norm": max(0, min(1000, int(y_norm))),
            "label": label,
            "duration_sec": duration_sec,
        }
        self._apply_command("click", payload)
        if not self.headless:
            self._queue.put(("click", payload))

    def snapshot(self) -> HudSnapshot:
        with self._lock:
            self._expire_transient_locked(time.monotonic())
            return HudSnapshot(
                task_title=self._state.task_title,
                backend_label=self._state.backend_label,
                mode_badge=self._state.mode_badge,
                progress=self._state.progress,
                last_action=self._state.last_action,
                last_thought=self._state.last_thought,
                vlm_calls=self._state.vlm_calls,
                cost_cny=self._state.cost_cny,
                alert_text=self._state.alert_text,
                alert_expires_at=self._state.alert_expires_at,
                history=list(self._state.history),
                click_marker=self._state.click_marker,
                epoch_id=self._state.epoch_id,
                s1_fps=self._state.s1_fps,
                pickup_count=self._state.pickup_count,
                preempted=self._state.preempted,
                vram_free_gb=self._state.vram_free_gb,
            )

    def start(self) -> None:
        if self.headless:
            self._stop_event.clear()
            self._ready_event.set()
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._ready_event.clear()
        self._gui_error = None
        self._thread = threading.Thread(target=self._run_tk_loop, name="kidou-hud", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=3.0)

    def stop(self) -> None:
        self._stop_event.set()
        if not self.headless:
            self._queue.put(("stop", {}))
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=2.0)
        self._thread = None

    def __enter__(self) -> HudOverlay:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def _compute_geometry(self, width: int, height: int) -> str:
        rect = self._safe_rect()
        margin = 18
        pos = (self.hud_config.position or "top_right").lower()
        if pos == "top_left":
            x = rect.left + margin
            y = rect.top + margin
        elif pos == "bottom_right":
            x = rect.left + max(0, rect.width - width - margin)
            y = rect.top + max(0, rect.height - height - margin)
        else:
            x = rect.left + max(0, rect.width - width - margin)
            y = rect.top + margin
        return f"{width}x{height}+{int(x)}+{int(y)}"

    def _run_tk_loop(self) -> None:  # pragma: no cover - GUI loop tested manually on Windows
        try:
            import tkinter as tk
        except Exception as exc:
            self._gui_error = exc
            self._ready_event.set()
            return

        root = None
        reticle_win = None
        reticle_expire_at = 0.0
        try:
            bg = "#0F172A"
            card_bg = "#1E293B"
            fg = "#E2E8F0"
            dim = "#94A3B8"
            accent = "#38BDF8"
            gold = "#FACC15"
            hud_w = max(280, int(self.hud_config.width))
            hud_h = 228

            root = tk.Tk()
            root.title("genshin-kidou HUD")
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.attributes("-alpha", max(0.35, min(1.0, float(self.hud_config.alpha))))
            root.configure(bg=bg)
            root.geometry(self._compute_geometry(hud_w, hud_h))

            root.update_idletasks()
            if not self.enable_barge_in:
                try:
                    hwnd = int(ctypes.windll.user32.GetParent(root.winfo_id())) or int(root.winfo_id())
                    _apply_win32_click_through(hwnd)
                except Exception:
                    pass
            else:
                try:
                    hwnd = int(ctypes.windll.user32.GetParent(root.winfo_id())) or int(root.winfo_id())
                    ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x00000011)
                except Exception:
                    pass

            # Header bar
            header = tk.Frame(root, bg=card_bg, padx=10, pady=6)
            header.pack(fill="x")
            title_lbl = tk.Label(
                header,
                text="",
                bg=card_bg,
                fg=accent,
                font=("Microsoft YaHei UI", 10, "bold"),
                anchor="w",
            )
            title_lbl.pack(side="left", fill="x", expand=True)
            badge_lbl = tk.Label(
                header,
                text="IDLE",
                bg="#64748B",
                fg="#0F172A",
                font=("Consolas", 8, "bold"),
                padx=6,
                pady=1,
            )
            badge_lbl.pack(side="right")

            # Alert banner (hidden when empty)
            alert_lbl = tk.Label(
                root,
                text="",
                bg=gold,
                fg="#0F172A",
                font=("Microsoft YaHei UI", 9, "bold"),
                anchor="w",
                justify="left",
                wraplength=hud_w - 20,
                padx=10,
                pady=4,
            )

            body = tk.Frame(root, bg=bg, padx=10, pady=6)
            body.pack(fill="both", expand=True)

            meta_lbl = tk.Label(
                body,
                text="",
                bg=bg,
                fg=fg,
                font=("Consolas", 9),
                anchor="w",
            )
            meta_lbl.pack(fill="x")

            action_lbl = tk.Label(
                body,
                text="",
                bg=bg,
                fg=fg,
                font=("Microsoft YaHei UI", 9, "bold"),
                anchor="w",
                justify="left",
                wraplength=hud_w - 22,
            )
            action_lbl.pack(fill="x", pady=(4, 2))

            thought_lbl = tk.Label(
                body,
                text="",
                bg=bg,
                fg="#CBD5E1",
                font=("Microsoft YaHei UI", 8),
                anchor="w",
                justify="left",
                wraplength=hud_w - 22,
            )
            thought_lbl.pack(fill="x", pady=(0, 4))

            hist_lbl = tk.Label(
                body,
                text="",
                bg=bg,
                fg=dim,
                font=("Microsoft YaHei UI", 8),
                anchor="nw",
                justify="left",
                wraplength=hud_w - 22,
            )
            hist_lbl.pack(fill="both", expand=True)

            footer_lbl = tk.Label(
                root,
                text=f"急停热键: [{self.stop_key}]  |  纯视觉非侵入",
                bg=card_bg,
                fg=dim,
                font=("Microsoft YaHei UI", 8),
                anchor="e",
                padx=10,
                pady=3,
            )
            footer_lbl.pack(fill="x", side="bottom")

            if self.enable_barge_in:
                entry_var = tk.StringVar()
                entry = tk.Entry(
                    root,
                    textvariable=entry_var,
                    bg="#0B1120",
                    fg=fg,
                    insertbackground=fg,
                    font=("Microsoft YaHei UI", 9),
                    relief="flat",
                )
                entry.pack(fill="x", side="bottom", padx=6, pady=(2, 2))

                def _on_enter(_event: Any) -> None:
                    txt = entry_var.get().strip()
                    if txt:
                        entry_var.set("")
                        self.submit_user_message(txt)

                entry.bind("<Return>", _on_enter)

            def _hide_reticle() -> None:
                nonlocal reticle_win
                if reticle_win is not None:
                    try:
                        reticle_win.destroy()
                    except Exception:
                        pass
                    reticle_win = None

            def _show_reticle(x_norm: int, y_norm: int, duration_sec: float) -> None:
                nonlocal reticle_win, reticle_expire_at
                if not self.hud_config.click_reticle:
                    return
                _hide_reticle()
                rect = self._safe_rect()
                px, py = norm_to_screen_point(x_norm, y_norm, rect)
                size = 52
                key_color = "#010203"
                win = tk.Toplevel(root)
                win.overrideredirect(True)
                win.attributes("-topmost", True)
                try:
                    win.attributes("-transparentcolor", key_color)
                except Exception:
                    win.attributes("-alpha", 0.78)
                win.configure(bg=key_color)
                win.geometry(f"{size}x{size}+{px - size // 2}+{py - size // 2}")
                canvas = tk.Canvas(win, width=size, height=size, bg=key_color, highlightthickness=0)
                canvas.pack()
                canvas.create_oval(6, 6, size - 6, size - 6, outline="#38BDF8", width=3)
                canvas.create_line(size // 2, 2, size // 2, size - 2, fill="#FACC15", width=2)
                canvas.create_line(2, size // 2, size - 2, size // 2, fill="#FACC15", width=2)
                win.update_idletasks()
                try:
                    r_hwnd = int(ctypes.windll.user32.GetParent(win.winfo_id())) or int(win.winfo_id())
                    _apply_win32_click_through(r_hwnd)
                except Exception:
                    pass
                reticle_win = win
                reticle_expire_at = time.monotonic() + max(0.25, duration_sec)

            def _render() -> None:
                snap = self.snapshot()
                backend_suffix = f" · {snap.backend_label}" if snap.backend_label else ""
                title_lbl.config(text=f"{snap.task_title}{backend_suffix}")
                badge_lbl.config(
                    text=snap.mode_badge,
                    bg=_BADGE_COLORS.get(snap.mode_badge, "#38BDF8"),
                )
                vram_txt = f"{snap.vram_free_gb:.1f}G" if snap.vram_free_gb is not None else "-"
                meta_lbl.config(
                    text=(
                        f"进度:{snap.progress} | E{snap.epoch_id} | S1:{snap.s1_fps:.0f}Hz | "
                        f"拾取:{snap.pickup_count} | VRAM:{vram_txt} | ¥{snap.cost_cny:.4f}"
                    )
                )
                action_lbl.config(text=f"动作: {snap.last_action}")
                thought_lbl.config(text=f"思考: {snap.last_thought}" if snap.last_thought else "")
                hist_lbl.config(text="\n".join(snap.history[-4:]))

                if snap.alert_text:
                    alert_lbl.config(text=snap.alert_text)
                    if not alert_lbl.winfo_manager():
                        alert_lbl.pack(fill="x", after=header)
                elif alert_lbl.winfo_manager():
                    alert_lbl.pack_forget()

            def _poll() -> None:
                if self._stop_event.is_set():
                    _hide_reticle()
                    try:
                        root.destroy()
                    except Exception:
                        pass
                    return

                while True:
                    try:
                        cmd, payload = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if cmd == "stop":
                        self._stop_event.set()
                        _hide_reticle()
                        try:
                            root.destroy()
                        except Exception:
                            pass
                        return
                    if cmd == "click":
                        _show_reticle(
                            int(payload.get("x_norm", 500)),
                            int(payload.get("y_norm", 500)),
                            float(payload.get("duration_sec", 0.75)),
                        )

                if reticle_win is not None and time.monotonic() >= reticle_expire_at:
                    _hide_reticle()

                _render()
                root.after(80, _poll)

            _render()
            self._ready_event.set()
            root.after(80, _poll)
            root.mainloop()
        except Exception as exc:
            self._gui_error = exc
            self._ready_event.set()
            if root is not None:
                try:
                    root.destroy()
                except Exception:
                    pass
                root = None


class HudEventBridge:
    """Translates existing task/navigator string events into structured HUD updates."""

    def __init__(
        self,
        hud: HudOverlay | None,
        console_cb: Callable[[str], None] | None = None,
    ) -> None:
        self.hud = hud
        self.console_cb = console_cb
        self._vlm_calls = 0
        self._cost_cny = 0.0

    def handle_event(self, message: str) -> None:
        if self.console_cb is not None:
            self.console_cb(message)
        if self.hud is None:
            return

        msg = str(message).strip()
        if not msg:
            return
        self.hud.push_log(msg)

        # Highlighted opportunistic alerts (P2)
        if "神瞳" in msg:
            self.hud.trigger_alert(msg, beep=True)
            self.hud.update(last_action=msg)
            return
        if "开箱" in msg or "宝箱" in msg:
            self.hud.trigger_alert(msg, beep=False)

        # Extract click coordinates if present
        click_match = _CLICK_UI_RE.search(msg) or _NORM_XY_RE.search(msg)
        if click_match and ("click_ui" in msg or "norm=" in msg):
            self.hud.show_click_target(int(click_match.group(1)), int(click_match.group(2)), "click")

        # Structured VLM step lines: [R1 S2] tool -> result (0.8s, ¥0.0012)
        step_match = _STEP_PREFIX_RE.match(msg)
        if step_match:
            progress = step_match.group(1)
            detail = step_match.group(2).strip()
            self._vlm_calls += 1
            cost_match = _COST_CNY_RE.search(detail)
            if cost_match:
                step_cost = float(cost_match.group(1))
                if "累计费用" in detail:
                    self._cost_cny = max(self._cost_cny, step_cost)
                else:
                    self._cost_cny += step_cost
            thought_part = detail.split("->", 1)[1].strip() if "->" in detail else ""
            action_part = detail.split("->", 1)[0].strip() if "->" in detail else detail
            self.hud.update(
                mode_badge="VLM",
                progress=progress,
                last_action=action_part[:80],
                last_thought=thought_part[:100],
                vlm_calls=self._vlm_calls,
                cost_cny=self._cost_cny,
            )
            return

        # Track cumulative cost updates printed without [R/C S] prefix
        if "累计费用" in msg:
            cost_match = _COST_CNY_RE.search(msg)
            if cost_match:
                self._cost_cny = max(self._cost_cny, float(cost_match.group(1)))
                self.hud.update(cost_cny=self._cost_cny)

        lower = msg.lower()
        if "战斗" in msg or "combat" in lower:
            self.hud.update(mode_badge="COMBAT", last_action=msg[:80])
        elif "导航" in msg or "航点" in msg or "追踪" in msg:
            self.hud.update(mode_badge="NAV", last_action=msg[:80])
        elif "急停" in msg or "熔断" in msg:
            self.hud.update(mode_badge="STOPPED", last_action=msg[:80])
        elif "跳过加载" in msg:
            self.hud.update(mode_badge="RUNNING", last_action=msg[:80])
        else:
            self.hud.update(last_action=msg[:80])
