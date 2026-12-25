"""High-level deterministic v3 skills (REVIVE, TRACK, TELEPORT) bridged cleanly into RuntimeBus."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from src.capture.screen import CapturedFrame
from src.config import AppConfig
from src.nav.minimap import shortest_angle_diff
from src.nav.screen_state import (
    classify_hunt_screen,
    crop_handbook_title,
    detect_handbook_monster_slots,
    find_nearest_teleport_to_monster,
    is_handbook_hunt_tab_active,
    is_handbook_stop_tracking_button,
    match_handbook_monster_template,
)
from src.nav.statue_revive import read_map_popup_header, revive_party_at_statue
from src.runtime.bus import RuntimeBus
from src.runtime.types import WorldState
from src.s1.ocr import PickupOCR
from src.s2.base import CompactCommand
from src.tasks.domain_detectors import is_loading_screen

_ELITE_MONSTERS: tuple[str, ...] = (
    "深渊法师",
    "遗迹守卫",
    "遗迹猎者",
    "遗迹重机",
    "丘丘暴徒",
    "丘丘王",
    "深海龙蜥",
    "幼岩龙蜥",
    "岩龙蜥",
    "黑蛇骑士",
    "兽境猎犬",
    "圣骸兽",
    "愚人众",
)


class _BusCapturer:
    """Lightweight capture adapter reading frames from RuntimeBus without touching DXGI/MSS twice."""

    def __init__(self, bus: RuntimeBus) -> None:
        self.bus = bus
        self._last_frame_id: int = -1

    def capture_game(self, fallback_fullscreen: bool = False) -> CapturedFrame:
        deadline = time.monotonic() + 0.65
        pkt = self.bus.get_latest_frame()
        while (pkt is None or pkt.frame_id <= self._last_frame_id) and time.monotonic() < deadline:
            time.sleep(0.03)
            pkt = self.bus.get_latest_frame()
        if pkt is None:
            raise RuntimeError("RuntimeBus has no frame available for v3 skill")
        self._last_frame_id = pkt.frame_id
        return CapturedFrame(
            raw_bgr=pkt.bgr,
            target_bgr=pkt.bgr,
            window_rect=pkt.window_rect,
            timestamp=pkt.ts_mono,
            backend_used=pkt.capture_backend,
        )


class V3SkillExecutor:
    """Executes multi-step pure-vision UI skills under bgi_locked mutex inside AgentRuntime."""

    def __init__(
        self,
        bus: RuntimeBus,
        driver: Any,
        primitives: Any,
        app_config: AppConfig,
        ocr: PickupOCR | None = None,
        capturer: Any | None = None,
        log_dir: Path | None = None,
        on_event: Callable[[str], None] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.bus = bus
        self.driver = driver
        self.primitives = primitives
        self.app_config = app_config
        self.ocr = ocr if ocr is not None else PickupOCR(enabled=True)
        self._capturer = capturer if capturer is not None else _BusCapturer(bus)
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self._on_event = on_event
        self._sleep_override = sleep_fn

        self.failed_waypoints: list[tuple[int, int]] = []
        self.last_teleport_norm: tuple[int, int] | None = None
        self.teleported_for_track: bool = False
        self.tracked_monster: str = ""
        self.skill_idx: int = 0
        self.last_combat_ts: float = -1e9
        self.camps_cleared: int = 0
        self.loot_started_ts: float = -1e9
        self._loot_done_after_combat: bool = True
        self._saw_enemy_hp: bool = False
        self._camp_start_marker_ang: float | None = None
        self._initial_pickups: int = 0
        self._nav_stuck_since: float | None = None
        self._missing_marker_ticks: int = 0
        self._last_marker_dist: float | None = None

    def _emit(self, msg: str) -> None:
        if self._on_event is not None:
            self._on_event(msg)

    def _sleep(self, seconds: float) -> None:
        if self._sleep_override is not None:
            self._sleep_override(seconds)
            return
        if seconds > 0 and not bool(getattr(self.driver, "dry_run", False)):
            self.driver.safety.sleep(seconds)

    def _save_snap(self, tag: str, frame_bgr: np.ndarray) -> None:
        if self.log_dir is None or frame_bgr is None or frame_bgr.size == 0:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.log_dir / f"skill_{self.skill_idx:02d}_{tag}.jpg"), frame_bgr)
        except Exception:
            pass

    def _cap(self) -> np.ndarray:
        return self._capturer.capture_game(fallback_fullscreen=False).target_bgr

    def _infer_target_monster(self, goal_text: str) -> str:
        for m in (*_ELITE_MONSTERS, "丘丘人", "史莱姆", "骗骗花", "盗宝团", "野伏众", "蕈兽"):
            if m in goal_text:
                return m
        return "深渊法师"

    def suggest_command(
        self,
        state: WorldState,
        goal_text: str,
        now_mono: float | None = None,
    ) -> CompactCommand | None:
        """Hybrid S2 priority router for deterministic transitions; returns None to delegate to VLM."""
        now = time.monotonic() if now_mono is None else now_mono
        ep = state.epoch_id
        target = self._infer_target_monster(goal_text)

        if state.in_loading:
            return CompactCommand(op="WAIT", args={"seconds": 0.6}, raw="WAIT 0.6", epoch_id=ep)
        if state.party_dead_count >= 1:
            return CompactCommand(op="REVIVE", args={}, raw="REVIVE", epoch_id=ep)
        if state.screen_state == "paimon_menu" or state.revive_modal_open:
            return CompactCommand(op="KEY", args={"key": "esc"}, raw="KEY esc", epoch_id=ep)
        if state.enemy_hp_present:
            self._saw_enemy_hp = True
            self.last_combat_ts = now
            self._loot_done_after_combat = False
            if self._camp_start_marker_ang is None and state.marker_angle_deg is not None:
                self._camp_start_marker_ang = state.marker_angle_deg
            return CompactCommand(
                op="COMBAT",
                args={"profile": "default", "mode": "engage", "ttl": 10.0},
                raw="COMBAT profile=default mode=engage ttl=10.0",
                epoch_id=ep,
            )

        if self._saw_enemy_hp and (now - self.last_combat_ts) <= 9.0 and not self._loot_done_after_combat:
            if self.loot_started_ts < self.last_combat_ts:
                self.loot_started_ts = now
                self._initial_pickups = self.bus.pickup_count
                return CompactCommand(op="LOOT", args={"ttl": 5.5}, raw="LOOT ttl=5.5", epoch_id=ep)
            if (now - self.loot_started_ts) < 5.5:
                return CompactCommand(op="LOOT", args={"ttl": 3.0}, raw="LOOT ttl=3.0", epoch_id=ep)
            self._loot_done_after_combat = True
            self._saw_enemy_hp = False
            marker_shifted = (
                self._camp_start_marker_ang is not None
                and (
                    state.marker_angle_deg is None
                    or abs(shortest_angle_diff(self._camp_start_marker_ang, state.marker_angle_deg)) > 35.0
                )
            )
            got_pickup = self.bus.pickup_count > self._initial_pickups
            if marker_shifted or got_pickup:
                self.camps_cleared += 1
                self._camp_start_marker_ang = None
                if self.camps_cleared >= 1:
                    return CompactCommand(
                        op="DONE",
                        args={"reason": f"已完成{target}营地讨伐与材料拾取 (pickups={self.bus.pickup_count})"},
                        raw=f'DONE "已完成{target}营地讨伐与材料拾取"',
                        epoch_id=ep,
                    )

        if state.screen_state in ("world_map", "map_teleport_popup"):
            return CompactCommand(op="TELEPORT", args={}, raw="TELEPORT", epoch_id=ep)

        if state.screen_state == "overworld":
            if state.marker_angle_deg is not None:
                self._missing_marker_ticks = 0
                if state.marker_norm_dist is not None:
                    self._last_marker_dist = float(state.marker_norm_dist)
            else:
                if self._last_marker_dist is not None and self._last_marker_dist <= 0.36:
                    self._last_marker_dist = None
                    return CompactCommand(
                        op="COMBAT",
                        args={"profile": "default", "mode": "engage", "ttl": 5.0},
                        raw="COMBAT profile=default mode=engage ttl=5.0",
                        epoch_id=ep,
                    )
                if self.teleported_for_track and self._missing_marker_ticks < 6:
                    self._missing_marker_ticks += 1
                    return CompactCommand(op="WAIT", args={"seconds": 0.35}, raw="WAIT 0.35", epoch_id=ep)
                if self.tracked_monster and not self.teleported_for_track:
                    return CompactCommand(op="TELEPORT", args={}, raw="TELEPORT", epoch_id=ep)
                self._missing_marker_ticks = 0
                return CompactCommand(
                    op="TRACK",
                    args={"monster": target},
                    raw=f'TRACK monster="{target}"',
                    epoch_id=ep,
                )
            if not self.teleported_for_track and (state.marker_norm_dist or 1.0) >= 0.65:
                return CompactCommand(op="TELEPORT", args={}, raw="TELEPORT", epoch_id=ep)
            if state.marker_norm_dist is not None and state.marker_norm_dist <= 0.24:
                if self._camp_start_marker_ang is None:
                    self._camp_start_marker_ang = state.marker_angle_deg
                return CompactCommand(
                    op="COMBAT",
                    args={"profile": "default", "mode": "engage", "ttl": 5.0},
                    raw="COMBAT profile=default mode=engage ttl=5.0",
                    epoch_id=ep,
                )
            if state.stuck_score >= 0.85:
                if self._nav_stuck_since is None:
                    self._nav_stuck_since = now
                elif (now - self._nav_stuck_since) >= 1.5:
                    # Delegate visual obstacle avoidance to fast ~0.7s local qwen3-vl:4b VLM.
                    self._nav_stuck_since = None
                    return None
            else:
                self._nav_stuck_since = None
            ang = round(float(state.marker_angle_deg), 1)
            if state.marker_norm_dist is not None and state.marker_norm_dist <= 0.36:
                return CompactCommand(
                    op="NAV",
                    args={"bearing": ang, "sprint": False, "ttl": 4.0},
                    raw=f"NAV bearing={ang} sprint=0 ttl=4.0",
                    epoch_id=ep,
                )
            return CompactCommand(
                op="NAV",
                args={"bearing": ang, "sprint": True, "ttl": 5.0},
                raw=f"NAV bearing={ang} sprint=1 ttl=5.0",
                epoch_id=ep,
            )

        return None

    def format_extra_state(self, now_mono: float | None = None) -> str:
        now = time.monotonic() if now_mono is None else now_mono
        recent_combat = (now - self.last_combat_ts) <= 6.5 and (now - self.loot_started_ts) > 5.0
        return (
            f"teleported={self.teleported_for_track} tracked={self.tracked_monster or 'none'} "
            f"recent_combat={recent_combat} camps={self.camps_cleared}"
        )

    def execute(self, op: str, args: dict[str, Any]) -> tuple[bool, str]:
        op_u = op.upper().strip()
        self.skill_idx += 1
        self.bus.set_bgi_locked(True, f"skill:{op_u}")
        new_ep: int | None = None
        t_done: float = 0.0
        try:
            self.driver.release_all()
            if op_u == "REVIVE":
                ok, note = self.execute_revive()
            elif op_u == "TRACK":
                monster = str(args.get("monster") or args.get("target") or "深渊法师").strip()
                ok, note = self.execute_track(monster)
            elif op_u == "TELEPORT":
                ok, note = self.execute_teleport()
            else:
                ok, note = False, f"unknown_skill:{op_u}"
            new_ep = self.bus.bump_epoch(f"skill:{op_u}")
            t_done = time.monotonic()
            self._emit(f"[SKILL {op_u}] ok={ok} | {note}")
        finally:
            self.driver.release_all()
            self.bus.set_bgi_locked(False, "")
        dry_run = bool(getattr(self.driver, "dry_run", False))
        if new_ep is not None and not dry_run and self._sleep_override is None:
            self.bus.wait_fresh_world_state(
                min_epoch_id=new_ep,
                min_ts_mono=t_done,
                timeout_sec=1.5,
            )
        return ok, note

    def execute_revive(self) -> tuple[bool, str]:
        if self.last_teleport_norm is not None:
            self.failed_waypoints.append(self.last_teleport_norm)
            self.last_teleport_norm = None
        debug_dir = (self.log_dir / f"revive_{self.skill_idx:02d}") if self.log_dir is not None else None
        res = revive_party_at_statue(
            self._capturer,
            self.primitives,
            ocr=self.ocr,
            on_event=self._emit,
            debug_dir=debug_dir,
        )
        if res.success:
            self.teleported_for_track = False
            self._last_marker_dist = None
            self._saw_enemy_hp = False
        return res.success, res.note

    def _load_template(self, monster: str) -> np.ndarray | None:
        tpl_path = self.app_config.project_root / "assets" / "templates" / "monsters" / f"{monster}.png"
        if not tpl_path.exists():
            return None
        try:
            raw = np.fromfile(str(tpl_path), dtype=np.uint8)
            return cv2.imdecode(raw, cv2.IMREAD_COLOR)
        except Exception:
            return None

    def _handbook_scroll(self, notches: int = 8) -> None:
        rect = self.primitives._get_rect()
        if rect is not None:
            sx, sy = rect.norm_to_screen(355, 500)
            self.driver.move_mouse_abs(sx, sy)
            self._sleep(0.08)
        for _ in range(max(1, notches)):
            self.driver.scroll(-120)
            self._sleep(0.03)
        self._sleep(0.50)

    def _wait_track_map_open(self) -> bool:
        """Poll briefly after clicking Track until World Map opens centered on target."""
        dry_run = bool(getattr(self.driver, "dry_run", False))
        if dry_run or self._sleep_override is not None:
            post = self._cap()
            if classify_hunt_screen(post) in ("world_map", "map_teleport_popup"):
                self._save_snap("track_map", post)
                return True
            return False
        deadline = time.monotonic() + 1.8
        while time.monotonic() < deadline:
            post = self._cap()
            if classify_hunt_screen(post) in ("world_map", "map_teleport_popup"):
                self._save_snap("track_map", post)
                return True
            self._sleep(0.25)
        return False

    def execute_track(self, monster: str) -> tuple[bool, str]:
        name = monster.strip() or "深渊法师"
        img = self._cap()
        screen = classify_hunt_screen(img)
        if screen in ("world_map", "map_teleport_popup"):
            if self.tracked_monster == name and not self.teleported_for_track:
                self._missing_marker_ticks = 0
                return True, f"已处于大地图，直接传送追踪「{name}」"
            self.primitives.press_key("m", count=1)
            self._sleep(0.8)
            img = self._cap()
            screen = classify_hunt_screen(img)
        if screen == "paimon_menu":
            self.primitives.press_key("esc", count=1)
            self._sleep(0.8)
            img = self._cap()
            screen = classify_hunt_screen(img)
        if screen != "handbook":
            self.primitives.press_key("f1", count=1)
            self._sleep(1.1)
            img = self._cap()
            screen = classify_hunt_screen(img)
        self._save_snap("track_open", img)
        if screen != "handbook":
            return False, f"打开《冒险之证》失败 (screen={screen})"

        if not is_handbook_hunt_tab_active(img):
            self.primitives.click_ui(150, 495, button="left")
            self._sleep(0.8)
            img = self._cap()

        tpl = self._load_template(name)
        is_elite = any(k in name for k in _ELITE_MONSTERS)
        filtered = False
        matched_and_clicked = False
        tried_slots: set[int] = set()

        for step in range(22):
            title_lines = self.ocr.read_lines(crop_handbook_title(img))
            title_text = "".join(title_lines)
            if name in title_text:
                self._save_snap("track_found", img)
                if is_handbook_stop_tracking_button(img):
                    # Toggle stop->track once so Genshin auto-opens the World Map centered on the target!
                    self.primitives.click_ui(750, 780, button="left")
                    self._sleep(0.45)
                    self.primitives.click_ui(750, 780, button="left")
                    self._sleep(0.95)
                    map_ok = self._wait_track_map_open()
                    self.tracked_monster = name
                    self.teleported_for_track = False
                    self._missing_marker_ticks = 0
                    self._last_marker_dist = None
                    self._saw_enemy_hp = False
                    return True, f"已重新追踪「{name}」并居中打开大地图 (map={map_ok})"
                self.primitives.click_ui(750, 780, button="left")
                self._sleep(0.95)
                map_ok = self._wait_track_map_open()
                self.tracked_monster = name
                self.teleported_for_track = False
                self._missing_marker_ticks = 0
                self._last_marker_dist = None
                self._saw_enemy_hp = False
                return True, f"已点击追踪「{name}」 (map={map_ok})"

            tp_match = match_handbook_monster_template(img, tpl) if tpl is not None and not matched_and_clicked else None
            if tp_match is not None:
                tx, ty = tp_match
                self.primitives.click_ui(tx, ty, button="left")
                matched_and_clicked = True
                self._sleep(0.55)
                img = self._cap()
                continue

            if is_elite and not filtered:
                self.primitives.click_ui(290, 189, button="left")
                self._sleep(0.35)
                self.primitives.click_ui(270, 338, button="left")
                filtered = True
                tried_slots.clear()
                matched_and_clicked = False
                self._sleep(0.55)
                img = self._cap()
                continue

            if tpl is not None and step < 16:
                self._handbook_scroll(notches=8)
                matched_and_clicked = False
                img = self._cap()
                continue

            slots = detect_handbook_monster_slots(img)
            untried = [i for i in range(1, len(slots) + 1) if i not in tried_slots]
            if not untried:
                self._handbook_scroll(notches=6)
                tried_slots.clear()
            else:
                sid = untried[0]
                tried_slots.add(sid)
                nx, ny = slots[sid - 1]
                self.primitives.click_ui(nx, ny, button="left")
                self._sleep(0.50)
            img = self._cap()

        self.primitives.press_key("esc", count=1)
        self._sleep(0.6)
        return False, f"未能在讨伐手册中找到「{name}」"

    @staticmethod
    def _is_rejected_map_popup(hdr: list[str]) -> tuple[bool, bool]:
        """Return (is_rejected, is_custom_pin) for non-teleport World Map right-side panels."""
        is_pin = any(k in line for line in hdr for k in ("标记", "总标记", "更改"))
        is_domain = any("秘境" in line for line in hdr)
        return (is_pin or is_domain, is_pin)

    def execute_teleport(self, max_attempts: int = 6) -> tuple[bool, str]:
        img = self._cap()
        screen = classify_hunt_screen(img)
        if screen == "paimon_menu":
            self.primitives.press_key("esc", count=1)
            self._sleep(0.7)
            img = self._cap()
            screen = classify_hunt_screen(img)
        if screen not in ("world_map", "map_teleport_popup"):
            self.primitives.press_key("m", count=1)
            self._sleep(1.1)

        zoomed = False
        chosen_wp: tuple[int, int] | None = None
        teleported = False

        for attempt in range(1, max(1, max_attempts) + 1):
            cur = self._cap()
            cur_screen = classify_hunt_screen(cur)
            if attempt == 1:
                self._save_snap("tp_map", cur)

            if cur_screen == "map_teleport_popup":
                hdr = read_map_popup_header(cur, self.ocr)
                rejected, is_pin = self._is_rejected_map_popup(hdr)
                if rejected:
                    self._emit(f"跳过非传送弹窗 ({hdr})")
                    if chosen_wp is not None:
                        self.failed_waypoints.append(chosen_wp)
                    if is_pin:
                        self.primitives.click_ui(977, 36, button="left")
                    else:
                        self.primitives.click_ui(500, 500, button="left")
                    self._sleep(0.45)
                    if not zoomed:
                        zoomed = True
                        self._zoom_map(notches=10, direction=1)
                    continue
                self._save_snap("tp_popup", cur)
                self.primitives.click_ui(870, 932, button="left")
                teleported = True
                break

            wp = find_nearest_teleport_to_monster(cur, exclude_norm_points=self.failed_waypoints)
            if wp is None:
                if not zoomed:
                    zoomed = True
                    # Map may be zoomed too far out (waypoints hidden) — zoom IN first to reveal regular anchors!
                    self._zoom_map(notches=10, direction=1)
                    continue
                self._zoom_map(notches=8, direction=-1)
                break

            wx, wy = wp
            chosen_wp = (wx, wy)
            self.primitives.click_ui(wx, wy, button="left")
            self._sleep(0.8)
            after = self._cap()
            after_screen = classify_hunt_screen(after)
            if after_screen != "map_teleport_popup":
                self.primitives.click_ui(715, 485, button="left")
                self._sleep(0.65)
                after = self._cap()
                after_screen = classify_hunt_screen(after)

            if after_screen == "map_teleport_popup":
                hdr = read_map_popup_header(after, self.ocr)
                rejected, is_pin = self._is_rejected_map_popup(hdr)
                if rejected:
                    self._emit(f"锚点 ({wx},{wy}) 非安全传送锚点 ({hdr})，加入黑名单并换点")
                    self.failed_waypoints.append((wx, wy))
                    if is_pin:
                        self.primitives.click_ui(977, 36, button="left")
                    else:
                        self.primitives.click_ui(500, 500, button="left")
                    self._sleep(0.45)
                    if not zoomed:
                        zoomed = True
                        self._zoom_map(notches=10, direction=1)
                    continue
                self._save_snap("tp_popup", after)
                self.primitives.click_ui(870, 932, button="left")
                teleported = True
                break
            else:
                self.failed_waypoints.append((wx, wy))

        if not teleported:
            cur = self._cap()
            if classify_hunt_screen(cur) in ("world_map", "map_teleport_popup"):
                self.primitives.press_key("esc", count=1)
                self._sleep(0.6)
            return False, "未能找到并确认安全传送锚点"

        # Wait up to 15s for teleport loading to complete
        dry_run = bool(getattr(self.driver, "dry_run", False))
        landed = False
        if dry_run:
            for _ in range(6):
                fr = self._cap()
                if not is_loading_screen(fr) and classify_hunt_screen(fr) == "overworld":
                    landed = True
                    break
        else:
            deadline = time.monotonic() + 15.0
            self._sleep(1.0)
            while time.monotonic() < deadline:
                fr = self._cap()
                if is_loading_screen(fr):
                    self._sleep(0.45)
                    continue
                if classify_hunt_screen(fr) == "overworld":
                    landed = True
                    self._save_snap("tp_landed", fr)
                    break
                self._sleep(0.45)

        if not landed:
            return False, "传送后等待返回大世界超时"
        self.last_teleport_norm = chosen_wp
        self.teleported_for_track = True
        self._missing_marker_ticks = 0
        self._last_marker_dist = None
        self._saw_enemy_hp = False
        return True, f"已安全传送至锚点 {chosen_wp}"

    def _zoom_map(self, notches: int = 8, direction: int = -1) -> None:
        rect = self.primitives._get_rect()
        if rect is not None:
            sx, sy = rect.norm_to_screen(500, 500)
            self.driver.move_mouse_abs(sx, sy)
            self._sleep(0.08)
        delta = 120 if direction > 0 else -120
        for _ in range(max(1, notches)):
            self.driver.scroll(delta)
            self._sleep(0.03)
        self._sleep(0.55)
