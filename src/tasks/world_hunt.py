"""P0-2a: Open-world monster material hunting via hybrid zero-token state machine + focused VLM."""

from __future__ import annotations

import datetime as dt
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2

import numpy as np

from src.brain.client import resize_for_vlm
from src.brain.prompts import WORLD_HUNT_SYSTEM_PROMPT
from src.brain.tools import WORLD_HUNT_TOOLS, ParsedToolCall
from src.capture.screen import crop_minimap
from src.config import AppConfig, WorldHuntConfig
from src.control.safety import EmergencyStopTriggered
from src.nav.minimap import detect_yellow_tracking_marker, shortest_angle_diff
from src.nav.statue_revive import revive_party_at_statue
from src.s1.ocr import DEFAULT_GENSHIN_LEXICON, PickupOCR
from src.nav.screen_state import (
    annotate_handbook_slots,
    classify_hunt_screen,
    count_dead_party_members,
    crop_handbook_slot_template,
    crop_handbook_title,
    detect_handbook_monster_slots,
    detect_revive_modal,
    find_nearest_teleport_to_monster,
    is_handbook_hunt_tab_active,
    is_handbook_stop_tracking_button,
    match_handbook_monster_template,
)
from src.tasks.domain_detectors import frames_are_similar, has_enemy_hp_hint, is_loading_screen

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

_HANDBOOK_TOOLS = [
    t for t in WORLD_HUNT_TOOLS if t["function"]["name"] in ("click_ui", "press_key")
]
_HANDBOOK_SOM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "handbook_action",
            "description": "在《冒险之证》讨伐页执行一个动作",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["click_slot", "click_track", "scroll_down", "close"],
                    },
                    "slot_id": {
                        "type": "integer",
                        "description": "当 action=click_slot 时填写图片上红底白字编号(1~9)",
                    },
                },
                "required": ["action"],
            },
        },
    }
]
_UNSTUCK_TOOLS = [
    t
    for t in WORLD_HUNT_TOOLS
    if t["function"]["name"] in ("turn_camera", "move_forward", "press_key")
]


@dataclass(frozen=True)
class WorldHuntReport:
    target_monster: str
    camps_cleared: int
    target_camps: int
    chests_opened: int
    oculus_alerts: int
    total_steps: int
    skipped_loading_frames: int
    nav_runs: int
    combat_runs: int
    combat_total_sec: float
    vlm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_cost_cny: float
    avg_latency_sec: float
    stop_reason: str
    log_dir: Path


def _marker_shifted(prev_marker: Any | None, post_marker: Any | None) -> bool:
    """Return True if the tracking marker vanished or jumped cleanly to a new camp after combat."""
    if prev_marker is not None and post_marker is None:
        return True
    if prev_marker is not None and post_marker is not None:
        ang_diff = abs(shortest_angle_diff(prev_marker.angle_deg, post_marker.angle_deg))
        dist_diff = abs(post_marker.norm_dist - prev_marker.norm_dist)
        if ang_diff > 35.0 or dist_diff > 0.30:
            return True
    return False


class WorldHuntTask:
    """Hybrid zero-token UI/navigation/combat state machine with focused VLM fallback."""

    def __init__(
        self,
        app_config: AppConfig,
        hunt_config: WorldHuntConfig,
        capturer: Any,
        primitives: Any,
        combat_runner: Any,
        navigator: Any,
        brain_client: Any,
        combat_profile: str | None = None,
        auto_combat_on_encounter: bool = True,
        auto_revive: bool = True,
        enable_fast_path: bool = True,
        fallback_fullscreen: bool = False,
        loading_wait_sec: float = 1.5,
        post_action_settle_sec: float = 0.65,
        log_dir: Path | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.app_config = app_config
        self.hunt_config = hunt_config
        self.capturer = capturer
        self.primitives = primitives
        self.combat_runner = combat_runner
        self.navigator = navigator
        self.brain_client = brain_client
        self.combat_profile = combat_profile or app_config.combat.default_profile
        self.auto_combat_on_encounter = auto_combat_on_encounter
        self.auto_revive = auto_revive
        self.enable_fast_path = enable_fast_path
        self.fallback_fullscreen = fallback_fullscreen
        self.loading_wait_sec = loading_wait_sec
        self.post_action_settle_sec = post_action_settle_sec
        self._on_event = on_event
        self._ocr = PickupOCR(enabled=True)

        if log_dir is None:
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_dir = app_config.logs_path / f"hunt_{ts}"
        else:
            self.log_dir = Path(log_dir)

    def _emit(self, message: str) -> None:
        if self._on_event is not None:
            self._on_event(message)

    def _settle(self, safety: Any, seconds: float) -> None:
        if seconds > 0 and not getattr(self.primitives.driver, "dry_run", False):
            safety.sleep(seconds)

    def _append_trace(self, trace_path: Path, record: dict[str, Any]) -> None:
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _collect_and_verify_drops(
        self,
        seconds: float = 4.5,
        camp_idx: int = 0,
    ) -> tuple[str, list[str]]:
        """Sweep nearby drops pressing F while sampling CPU PickupOCR to confirm loot."""
        if getattr(self.primitives.driver, "dry_run", False):
            msg = self.primitives.scan_and_collect_nearby(seconds)
            return msg, []

        import time as _time

        dur = max(0.8, min(15.0, float(seconds)))
        deadline = _time.perf_counter() + dur
        next_sweep = _time.perf_counter() + 0.55
        next_ocr = _time.perf_counter() + 0.15
        f_presses = 0
        sweeps = 0
        seen_items: list[str] = []
        seen_toasts: list[str] = []
        saved_loot_img = False
        safety = self.primitives.driver.safety

        try:
            while True:
                safety.check_or_raise()
                now = _time.perf_counter()
                if now >= deadline:
                    break
                if now >= next_ocr:
                    try:
                        frame = self.capturer.capture_game(
                            fallback_fullscreen=self.fallback_fullscreen
                        ).target_bgr
                        interacts = self._ocr.read_interact_items(frame)
                        toasts = self._ocr.read_pickup_toasts(frame)
                        hit_any = False
                        for it in interacts:
                            if it in seen_items or it in ("F", "调查", "七天神像"):
                                continue
                            if len(it) < 2 and it not in DEFAULT_GENSHIN_LEXICON:
                                continue
                            seen_items.append(it)
                            hit_any = True
                        for ts in toasts:
                            if ts in seen_toasts:
                                continue
                            if len(ts) < 2 and ts not in DEFAULT_GENSHIN_LEXICON:
                                continue
                            seen_toasts.append(ts)
                            hit_any = True
                        if hit_any and not saved_loot_img and self.hunt_config.save_debug_frames:
                            cv2.imwrite(
                                str(self.log_dir / f"loot_camp_{camp_idx}.jpg"),
                                frame,
                            )
                            saved_loot_img = True
                    except Exception:
                        pass
                    next_ocr = _time.perf_counter() + 0.55

                self.primitives.driver.press_key("f", hold_sec=0.04)
                f_presses += 1
                if now >= next_sweep:
                    self.primitives.turn_camera(40.0, 0.0)
                    self.primitives.driver.key_down("w")
                    try:
                        safety.sleep(min(0.18, max(0.0, deadline - _time.perf_counter())))
                    finally:
                        self.primitives.driver.key_up("w", bypass_stop_check=True)
                    sweeps += 1
                    next_sweep = _time.perf_counter() + 0.65
                safety.sleep(min(0.12, max(0.0, deadline - _time.perf_counter())))
        finally:
            self.primitives.driver.key_up("w", bypass_stop_check=True)

        loot_hits = seen_toasts + [x for x in seen_items if x not in seen_toasts]
        summary = (
            f"loot_sweep {dur:.1f}s (f={f_presses}, sweeps={sweeps}, "
            f"ocr_items={seen_items}, ocr_toasts={seen_toasts})"
        )
        return summary, loot_hits

    def _build_instruction(
        self,
        camps_cleared: int,
        steps_in_current_camp: int,
        has_marker: bool,
        enemy_hint: bool,
        consecutive_similar: int,
        recent_actions: deque[str],
    ) -> str:
        lines = [
            f"任务：大世界讨伐刷材料（目标怪物：{self.hunt_config.target_monster}，"
            f"当前第 {camps_cleared + 1}/{self.hunt_config.target_camps} 个营地，"
            f"本营地第 {steps_in_current_camp + 1} 步）。",
            f"战斗配队：{self.combat_profile}。",
            f"小地图检测：{'has_marker=True（发现讨伐追踪标，可立刻 follow_tracking_marker）' if has_marker else 'has_marker=False（未检测到追踪标）'}；"
            f"{'检测到疑似怪物红血条' if enemy_hint else '未检测到明显红血条'}。",
        ]
        if consecutive_similar >= 2:
            lines.append(
                f"警告：画面已连续 {consecutive_similar} 次几乎无变化，可能卡墙或点击无效，请换方向绕开或检查界面状态。"
            )
        if recent_actions:
            lines.append("最近动作记录：")
            for item in list(recent_actions)[-5:]:
                lines.append(f"- {item}")
        return "\n".join(lines)

    def _handbook_som_prompt(self) -> str:
        m = self.hunt_config.target_monster
        return (
            f"你是原神《冒险之证》助手。目标怪物：{m}。左侧每个怪物头像左上角都有红底白字编号 1~9。\n"
            f"- 若右侧大标题已是「{m}」且右下角按钮写「停止追踪」 -> action='close'\n"
            f"- 若右侧大标题已是「{m}」且右下角按钮写「追踪」 -> action='click_track'\n"
            f"- 否则若左侧带编号的头像里有「{m}」 -> action='click_slot', slot_id=对应红底编号\n"
            "- 若左侧没看到目标怪物 -> action='scroll_down'"
        )

    def _map_prompt(self) -> str:
        m = self.hunt_config.target_monster
        return (
            f"你是原神大地图传送定位助手，坐标0~1000。目标怪物：{m}。\n"
            "请调用 click_ui 点击离怪物圆标最近的蓝色传送锚点；如果看不到锚点，调用 press_key(key='esc', count=1)。"
        )

    def _unstuck_prompt(self) -> str:
        return (
            "你是原神大世界脱困助手。刚才向追踪标跑图卡住了，请调用 1 个脱困工具：\n"
            "turn_camera(dx_deg=60 或 -60)、move_forward(seconds=2.5, sprint=True) 或 press_key(key='space')。"
        )

    def run(self) -> WorldHuntReport:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        trace_path = self.log_dir / "trace.jsonl"
        safety = self.primitives.driver.safety

        camps_cleared = 0
        chests_opened = 0
        oculus_alerts = 0
        total_steps = 0
        steps_in_current_camp = 0
        skipped_loading = 0
        nav_runs = 0
        combat_runs = 0
        combat_total_sec = 0.0
        consecutive_similar = 0
        consecutive_empty = 0
        last_frame_bgr = None
        recent_actions: deque[str] = deque(maxlen=6)
        stop_reason = ""

        # Hybrid closed-loop state
        tracking_confirmed = False
        consecutive_stucks = 0
        last_teleport_norm: tuple[int, int] | None = None
        failed_waypoints: list[tuple[int, int]] = []
        pending_unstuck_vlm = False
        tried_slots: set[int] = set()
        last_slot_norm: tuple[int, int] | None = None
        last_map_click_norm: tuple[int, int] | None = None
        last_map_click_count = 0
        template_path = (
            self.app_config.project_root
            / "assets"
            / "templates"
            / "monsters"
            / f"{self.hunt_config.target_monster}.png"
        )
        cached_template = None
        if template_path.exists():
            try:
                raw_bytes = np.fromfile(str(template_path), dtype=np.uint8)
                cached_template = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            except Exception:
                cached_template = None
        template_clicked = False
        initial_dead: int | None = None
        last_nav_unclear = False
        revive_attempts = 0
        handbook_filter_applied = False
        hb_fast_scrolls = 0

        try:
            while (
                total_steps < self.hunt_config.max_total_steps
                and camps_cleared < self.hunt_config.target_camps
            ):
                safety.check_or_raise()

                current_cost = self.brain_client.cost_tracker.total_cost_cny
                if current_cost >= self.hunt_config.max_cost_cny:
                    stop_reason = (
                        f"触发预算熔断 (¥{current_cost:.4f} >= ¥{self.hunt_config.max_cost_cny:.2f})"
                    )
                    self._emit(stop_reason)
                    break

                frame = self.capturer.capture_game(fallback_fullscreen=self.fallback_fullscreen)
                img_bgr = frame.target_bgr

                if is_loading_screen(img_bgr):
                    skipped_loading += 1
                    self._emit(
                        f"[跳过加载画面 #{skipped_loading}] 零 Token 等待 {self.loading_wait_sec:.1f}s"
                    )
                    safety.sleep(self.loading_wait_sec)
                    continue

                if last_frame_bgr is not None and frames_are_similar(last_frame_bgr, img_bgr):
                    consecutive_similar += 1
                else:
                    consecutive_similar = 0
                last_frame_bgr = img_bgr.copy()

                mm = crop_minimap(img_bgr, self.app_config.game.minimap_roi)
                marker = detect_yellow_tracking_marker(mm)
                has_marker = marker is not None
                enemy_hint = has_enemy_hp_hint(img_bgr)
                screen = classify_hunt_screen(img_bgr) if self.enable_fast_path else "unknown"

                # ---------------- Hybrid Zero-Token Fast Paths ----------------
                if screen != "handbook":
                    handbook_filter_applied = False
                    hb_fast_scrolls = 0
                if self.enable_fast_path and not pending_unstuck_vlm:
                    fast_action = ""
                    fast_result = ""
                    fast_settle = 0.0
                    loot_hits: list[str] = []

                    if screen == "paimon_menu":
                        fast_action = "fast_close_paimon"
                        fast_result = self.primitives.press_key("esc", count=1)
                        fast_settle = 0.85

                    elif screen == "map_teleport_popup":
                        fast_action = "fast_confirm_teleport"
                        fast_result = self.primitives.click_ui(870, 932, button="left")
                        consecutive_stucks = 0
                        last_map_click_norm = None
                        last_map_click_count = 0
                        last_nav_unclear = False
                        fast_settle = 3.2

                    elif screen == "handbook" and not is_handbook_hunt_tab_active(img_bgr):
                        # Only auto-switch when we actually detect the colored Handbook [X] button
                        hh, ww = img_bgr.shape[:2]
                        x_btn = img_bgr[int(hh * 0.21) : int(hh * 0.26), int(ww * 0.852) : int(ww * 0.888)]
                        if x_btn.size > 0:
                            xhsv = cv2.cvtColor(x_btn, cv2.COLOR_BGR2HSV)
                            xh, xs, xv = (
                                float(xhsv[:, :, 0].mean()),
                                float(xhsv[:, :, 1].mean()),
                                float(xhsv[:, :, 2].mean()),
                            )
                            if 80.0 <= xh <= 112.0 and 45.0 <= xs <= 130.0 and 65.0 <= xv <= 145.0:
                                fast_action = "fast_switch_hunt_tab"
                                fast_result = self.primitives.click_ui(150, 495, button="left")
                                fast_settle = 0.85

                    elif screen == "handbook" and hasattr(self.brain_client, "read_text_from_crop"):
                        title_crop = crop_handbook_title(img_bgr)
                        title_text, ocr_lat = self.brain_client.read_text_from_crop(title_crop)
                        target_name = self.hunt_config.target_monster
                        if target_name in title_text:
                            if last_slot_norm is not None:
                                tpl = crop_handbook_slot_template(
                                    img_bgr, last_slot_norm[0], last_slot_norm[1]
                                )
                                if tpl is not None:
                                    template_path.parent.mkdir(parents=True, exist_ok=True)
                                    ok_enc, enc_buf = cv2.imencode(".png", tpl)
                                    if ok_enc:
                                        enc_buf.tofile(str(template_path))
                                    cached_template = tpl
                            if is_handbook_stop_tracking_button(img_bgr):
                                fast_action = "fast_hb_close_tracked"
                                fast_result = (
                                    f"title='{title_text}' ({ocr_lat:.2f}s) 停止追踪 -> "
                                    + self.primitives.press_key("esc", count=1)
                                )
                                tracking_confirmed = True
                                tried_slots.clear()
                                last_slot_norm = None
                                template_clicked = False
                                fast_settle = 1.15
                            else:
                                fast_action = "fast_hb_click_track"
                                fast_result = (
                                    f"title='{title_text}' ({ocr_lat:.2f}s) -> "
                                    + self.primitives.click_ui(750, 780, button="left")
                                )
                                tracking_confirmed = True
                                tried_slots.clear()
                                last_slot_norm = None
                                template_clicked = False
                                fast_settle = 1.35
                        else:
                            tp_match = (
                                match_handbook_monster_template(img_bgr, cached_template)
                                if cached_template is not None and not template_clicked
                                else None
                            )
                            if tp_match is not None:
                                tx, ty = tp_match
                                last_slot_norm = (tx, ty)
                                template_clicked = True
                                fast_action = "fast_hb_template_click"
                                fast_result = (
                                    f"title='{title_text}' ({ocr_lat:.2f}s) template -> "
                                    + self.primitives.click_ui(tx, ty, button="left")
                                )
                                fast_settle = 0.55
                            else:
                                is_real_hb = False
                                hh, ww = img_bgr.shape[:2]
                                x_btn = img_bgr[
                                    int(hh * 0.21) : int(hh * 0.26),
                                    int(ww * 0.852) : int(ww * 0.888),
                                ]
                                if x_btn.size > 0:
                                    xhsv = cv2.cvtColor(x_btn, cv2.COLOR_BGR2HSV)
                                    xh, xs, xv = (
                                        float(xhsv[:, :, 0].mean()),
                                        float(xhsv[:, :, 1].mean()),
                                        float(xhsv[:, :, 2].mean()),
                                    )
                                    is_real_hb = (
                                        80.0 <= xh <= 112.0
                                        and 45.0 <= xs <= 130.0
                                        and 65.0 <= xv <= 145.0
                                    )
                                if (
                                    is_real_hb
                                    and not handbook_filter_applied
                                    and any(k in target_name for k in _ELITE_MONSTERS)
                                ):
                                    self.primitives.click_ui(290, 189, button="left")
                                    self._settle(safety, 0.35)
                                    self.primitives.click_ui(270, 338, button="left")
                                    handbook_filter_applied = True
                                    hb_fast_scrolls = 0
                                    tried_slots.clear()
                                    last_slot_norm = None
                                    template_clicked = False
                                    fast_action = "fast_hb_filter_elite"
                                    fast_result = f"title='{title_text}' ({ocr_lat:.2f}s) -> filtered 精英"
                                    fast_settle = 0.60
                                elif cached_template is not None and hb_fast_scrolls < 14:
                                    rect = self.primitives._get_rect()
                                    if rect is not None:
                                        sx, sy = rect.norm_to_screen(355, 500)
                                        self.primitives.driver.move_mouse_abs(sx, sy)
                                        safety.sleep(0.08)
                                    for _ in range(8):
                                        self.primitives.driver.scroll(-120)
                                        safety.sleep(0.03)
                                    hb_fast_scrolls += 1
                                    tried_slots.clear()
                                    last_slot_norm = None
                                    template_clicked = False
                                    fast_action = "fast_hb_fast_scroll"
                                    fast_result = (
                                        f"title='{title_text}' ({ocr_lat:.2f}s) -> fast scroll #{hb_fast_scrolls}"
                                    )
                                    fast_settle = 0.55
                                else:
                                    template_clicked = False
                                    hb_slots = detect_handbook_monster_slots(img_bgr)
                                    untried = [
                                        i for i in range(1, len(hb_slots) + 1) if i not in tried_slots
                                    ]
                                    if not untried:
                                        rect = self.primitives._get_rect()
                                        if rect is not None:
                                            sx, sy = rect.norm_to_screen(355, 500)
                                            self.primitives.driver.move_mouse_abs(sx, sy)
                                            safety.sleep(0.08)
                                        for _ in range(6):
                                            self.primitives.driver.scroll(-120)
                                            safety.sleep(0.04)
                                        tried_slots.clear()
                                        last_slot_norm = None
                                        fast_action = "fast_hb_scroll_down"
                                        fast_result = f"title='{title_text}' ({ocr_lat:.2f}s) -> scrolled down"
                                        fast_settle = 0.65
                                    else:
                                        slot_id = untried[0]
                                        nx, ny = hb_slots[slot_id - 1]
                                        tried_slots.add(slot_id)
                                        last_slot_norm = (nx, ny)
                                        fast_action = "fast_hb_probe_slot"
                                        fast_result = (
                                            f"title='{title_text}' ({ocr_lat:.2f}s) probe #{slot_id} -> "
                                            + self.primitives.click_ui(nx, ny, button="left")
                                        )
                                        fast_settle = 0.55

                    elif screen == "world_map":
                        tp = find_nearest_teleport_to_monster(
                            img_bgr, exclude_norm_points=failed_waypoints
                        )
                        if tp is not None:
                            wx, wy = tp
                            if (
                                last_map_click_norm is not None
                                and abs(last_map_click_norm[0] - wx) <= 18
                                and abs(last_map_click_norm[1] - wy) <= 18
                            ):
                                last_map_click_count += 1
                                if last_map_click_count == 2:
                                    # Overlap list likely opened — click top item on right panel
                                    fast_action = "fast_pick_overlap_item"
                                    fast_result = self.primitives.click_ui(715, 485, button="left")
                                    fast_settle = 0.85
                                else:
                                    failed_waypoints.append((wx, wy))
                                    last_map_click_norm = None
                                    last_map_click_count = 0
                                    fast_action = "fast_skip_bad_waypoint"
                                    fast_result = f"skipped unresponsive waypoint ({wx}, {wy})"
                                    fast_settle = 0.35
                            else:
                                fast_action = "fast_pick_teleport"
                                fast_result = self.primitives.click_ui(wx, wy, button="left")
                                last_teleport_norm = (wx, wy)
                                last_map_click_norm = (wx, wy)
                                last_map_click_count = 1
                                fast_settle = 0.85

                    elif screen == "overworld":
                        dead_now = count_dead_party_members(img_bgr)
                        if initial_dead is None:
                            initial_dead = dead_now
                        if dead_now >= 1 and not getattr(self.primitives.driver, "dry_run", False):
                            # Debounce 1-frame occlusion / Statue glow / hit-flash before opening map.
                            safety.sleep(0.35)
                            confirm_img = self.capturer.capture_game(
                                fallback_fullscreen=self.fallback_fullscreen
                            ).target_bgr
                            dead_now = min(dead_now, count_dead_party_members(confirm_img))
                        if dead_now >= 1 and self.auto_revive and revive_attempts < 3:
                            if last_teleport_norm is not None:
                                failed_waypoints.append(last_teleport_norm)
                                last_teleport_norm = None
                            revive_attempts += 1
                            rev_res = revive_party_at_statue(
                                self.capturer,
                                self.primitives,
                                ocr=self._ocr,
                                fallback_fullscreen=self.fallback_fullscreen,
                                on_event=self._emit,
                            )
                            fast_action = "fast_auto_revive_statue"
                            fast_result = f"attempt={revive_attempts} ok={rev_res.success} ({rev_res.note})"
                            if rev_res.success:
                                initial_dead = 0
                                last_nav_unclear = False
                                fast_settle = 0.6
                            elif dead_now >= 2:
                                stop_reason = (
                                    f"安全保护触发：检测到队伍 {dead_now} 名角色阵亡且神像复活失败，已自动中止"
                                )
                                self._emit(stop_reason)
                                break
                            else:
                                initial_dead = dead_now
                                fast_settle = 0.6
                        elif dead_now >= 2:
                            stop_reason = (
                                f"安全保护触发：检测到队伍 {dead_now} 名角色阵亡，已自动中止以防团灭"
                            )
                            self._emit(stop_reason)
                            break
                        elif dead_now > initial_dead:
                            initial_dead = dead_now
                            if last_teleport_norm is not None:
                                failed_waypoints.append(last_teleport_norm)
                            fast_action = "fast_abort_deadly_waypoint"
                            fast_result = (
                                f"检测到新阵亡({dead_now}人)，拉黑当前锚点并按 M 换平地营地: "
                                + self.primitives.press_key("m", count=1)
                            )
                            fast_settle = 1.15
                            last_nav_unclear = False
                        elif has_marker:
                            tracking_confirmed = True
                        if not fast_action and enemy_hint:
                            dur = max(14.0, self.app_config.combat.default_duration_sec)
                            cres = self.combat_runner.run_loop(self.combat_profile, duration_sec=dur)
                            collect_msg, loot_wave = self._collect_and_verify_drops(
                                4.5, camp_idx=camps_cleared + 1
                            )
                            loot_hits.extend(x for x in loot_wave if x not in loot_hits)
                            combat_runs += 1
                            combat_total_sec += dur
                            fast_action = "fast_combat"
                            fast_result = (
                                f"combat '{cres.profile_name}' ({cres.elapsed_sec:.1f}s) -> {collect_msg}"
                            )
                            post_img = self.capturer.capture_game(
                                fallback_fullscreen=self.fallback_fullscreen
                            ).target_bgr
                            died_mid_combat = False
                            for wave_idx in range(2, 4):
                                if detect_revive_modal(post_img):
                                    self.primitives.press_key("esc", count=1)
                                    died_mid_combat = True
                                    fast_result += " | 战斗中检测到复苏弹窗，已关闭准备复活"
                                    break
                                if count_dead_party_members(post_img) > (initial_dead or 0):
                                    died_mid_combat = True
                                    fast_result += " | 战斗中检测到新阵亡，中断追击准备复活"
                                    break
                                if not has_enemy_hp_hint(post_img):
                                    break
                                extra_dur = 12.0
                                cres_extra = self.combat_runner.run_loop(
                                    self.combat_profile, duration_sec=extra_dur
                                )
                                collect_msg_extra, loot_extra = self._collect_and_verify_drops(
                                    4.5, camp_idx=camps_cleared + 1
                                )
                                loot_hits.extend(x for x in loot_extra if x not in loot_hits)
                                combat_runs += 1
                                combat_total_sec += extra_dur
                                fast_result += (
                                    f" -> combat#{wave_idx} ({cres_extra.elapsed_sec:.1f}s) -> {collect_msg_extra}"
                                )
                                post_img = self.capturer.capture_game(
                                    fallback_fullscreen=self.fallback_fullscreen
                                ).target_bgr
                            post_mm = crop_minimap(post_img, self.app_config.game.minimap_roi)
                            post_marker = detect_yellow_tracking_marker(post_mm)
                            if (
                                not died_mid_combat
                                and not has_enemy_hp_hint(post_img)
                                and _marker_shifted(marker, post_marker)
                            ):
                                camps_cleared += 1
                                steps_in_current_camp = 0
                                consecutive_stucks = 0
                                last_nav_unclear = False
                                fast_result += (
                                    f" | 营地 {camps_cleared}/{self.hunt_config.target_camps} 已清理"
                                )
                        elif not fast_action and has_marker:
                            start_dist = marker.norm_dist if marker is not None else 1.0
                            try:
                                nav_res = self.navigator.follow_tracking_marker(
                                    max_seconds=18.0,
                                    sprint=True,
                                    stop_on_enemy=True,
                                    initial_dead_count=initial_dead or 0,
                                )
                            except TypeError:
                                nav_res = self.navigator.follow_tracking_marker(
                                    max_seconds=18.0,
                                    sprint=True,
                                    stop_on_enemy=True,
                                )
                            nav_runs += 1
                            if nav_res.oculus_detected:
                                oculus_alerts += 1
                            fast_action = "fast_follow_marker"
                            fast_result = (
                                f"nav status={nav_res.status} steps={nav_res.steps_taken} "
                                f"dist={nav_res.last_marker_dist}"
                            )
                            if nav_res.status == "party_member_died":
                                post_d = count_dead_party_members(
                                    self.capturer.capture_game(
                                        fallback_fullscreen=self.fallback_fullscreen
                                    ).target_bgr
                                )
                                if last_teleport_norm is not None:
                                    failed_waypoints.append(last_teleport_norm)
                                    last_teleport_norm = None
                                if self.auto_revive and revive_attempts < 3:
                                    revive_attempts += 1
                                    rev_res = revive_party_at_statue(
                                        self.capturer,
                                        self.primitives,
                                        ocr=self._ocr,
                                        fallback_fullscreen=self.fallback_fullscreen,
                                        on_event=self._emit,
                                    )
                                    fast_action = "fast_auto_revive_statue"
                                    fast_result += (
                                        f" -> 神像复活 attempt={revive_attempts} ok={rev_res.success} ({rev_res.note})"
                                    )
                                    if rev_res.success:
                                        initial_dead = 0
                                        last_nav_unclear = False
                                        fast_settle = 0.6
                                    elif post_d >= 2:
                                        stop_reason = (
                                            f"安全保护触发：检测到队伍 {post_d} 名角色阵亡且神像复活失败，已自动中止"
                                        )
                                        self._emit(stop_reason)
                                        break
                                    else:
                                        initial_dead = max(initial_dead or 0, post_d)
                                        fast_settle = 0.6
                                else:
                                    initial_dead = max(initial_dead or 0, post_d)
                                    if initial_dead >= 2:
                                        stop_reason = (
                                            f"安全保护触发：检测到队伍 {initial_dead} 名角色阵亡，已自动中止以防团灭"
                                        )
                                        self._emit(stop_reason)
                                        break
                                    fast_action = "fast_abort_deadly_waypoint"
                                    fast_result += " -> 拉黑当前锚点并按 M 换平地营地: " + self.primitives.press_key(
                                        "m", count=1
                                    )
                                    fast_settle = 1.15
                            elif nav_res.status in ("enemy_encountered", "arrived") or (
                                nav_res.status in ("marker_lost", "timeout")
                                and nav_res.last_marker_dist is not None
                                and nav_res.last_marker_dist <= 0.42
                            ):
                                dur = (
                                    max(14.0, self.app_config.combat.default_duration_sec)
                                    if nav_res.status == "enemy_encountered"
                                    else 14.0
                                )
                                cres = self.combat_runner.run_loop(
                                    self.combat_profile, duration_sec=dur
                                )
                                collect_msg, loot_wave = self._collect_and_verify_drops(
                                    4.5, camp_idx=camps_cleared + 1
                                )
                                loot_hits.extend(x for x in loot_wave if x not in loot_hits)
                                combat_runs += 1
                                combat_total_sec += dur
                                fast_result += (
                                    f" -> combat '{cres.profile_name}' ({cres.elapsed_sec:.1f}s)"
                                    f" -> {collect_msg}"
                                )
                                post_img = self.capturer.capture_game(
                                    fallback_fullscreen=self.fallback_fullscreen
                                ).target_bgr
                                died_mid_combat = False
                                for wave_idx in range(2, 4):
                                    if detect_revive_modal(post_img):
                                        self.primitives.press_key("esc", count=1)
                                        died_mid_combat = True
                                        fast_result += " | 检测到复苏弹窗，已按 ESC 关闭且不计入清理"
                                        break
                                    if count_dead_party_members(post_img) > (initial_dead or 0):
                                        died_mid_combat = True
                                        fast_result += " | 战斗中检测到新阵亡，中断追击准备复活"
                                        break
                                    if not has_enemy_hp_hint(post_img):
                                        break
                                    extra_dur = 12.0
                                    cres_extra = self.combat_runner.run_loop(
                                        self.combat_profile, duration_sec=extra_dur
                                    )
                                    collect_msg_extra, loot_extra = self._collect_and_verify_drops(
                                        4.5, camp_idx=camps_cleared + 1
                                    )
                                    loot_hits.extend(x for x in loot_extra if x not in loot_hits)
                                    combat_runs += 1
                                    combat_total_sec += extra_dur
                                    fast_result += (
                                        f" -> combat#{wave_idx} ({cres_extra.elapsed_sec:.1f}s) -> {collect_msg_extra}"
                                    )
                                    post_img = self.capturer.capture_game(
                                        fallback_fullscreen=self.fallback_fullscreen
                                    ).target_bgr
                                post_mm = crop_minimap(post_img, self.app_config.game.minimap_roi)
                                post_marker = detect_yellow_tracking_marker(post_mm)
                                if died_mid_combat or detect_revive_modal(post_img):
                                    if detect_revive_modal(post_img):
                                        self.primitives.press_key("esc", count=1)
                                    last_nav_unclear = True
                                    shifted = False
                                else:
                                    shifted = _marker_shifted(marker, post_marker)
                                if shifted and not getattr(self.primitives.driver, "dry_run", False):
                                    # Double-check after 0.4s to avoid transient occlusion false clears
                                    safety.sleep(0.4)
                                    post_img2 = self.capturer.capture_game(
                                        fallback_fullscreen=self.fallback_fullscreen
                                    ).target_bgr
                                    if detect_revive_modal(post_img2):
                                        self.primitives.press_key("esc", count=1)
                                        fast_result += " | 复核时检测到复苏弹窗，已按 ESC 关闭"
                                        shifted = False
                                        post_img = post_img2
                                    else:
                                        post_mm2 = crop_minimap(
                                            post_img2, self.app_config.game.minimap_roi
                                        )
                                        post_marker2 = detect_yellow_tracking_marker(post_mm2)
                                        shifted = _marker_shifted(marker, post_marker2)
                                        post_img = post_img2
                                if not died_mid_combat and not has_enemy_hp_hint(post_img) and shifted:
                                    camps_cleared += 1
                                    steps_in_current_camp = 0
                                    consecutive_stucks = 0
                                    last_nav_unclear = False
                                    if self.hunt_config.save_debug_frames:
                                        cv2.imwrite(
                                            str(self.log_dir / f"camp_{camps_cleared}_after.jpg"),
                                            post_img,
                                        )
                                    fast_result += (
                                        f" | 营地 {camps_cleared}/{self.hunt_config.target_camps} 已清理"
                                    )
                                else:
                                    last_nav_unclear = True
                            elif nav_res.status in ("stuck", "timeout", "marker_lost"):
                                last_nav_unclear = True
                                mean_disp = float(getattr(nav_res, "mean_displacement", 0.0) or 0.0)
                                # Distant targets stay pinned to the minimap rim (dist >= 0.62);
                                # rely on terrain displacement so long-range runs aren't aborted early.
                                if start_dist >= 0.62 and mean_disp >= 3.5:
                                    no_progress = False
                                else:
                                    no_progress = nav_res.last_marker_dist is None or (
                                        start_dist - nav_res.last_marker_dist
                                    ) < 0.08
                                if no_progress:
                                    consecutive_stucks += 1
                                    if nav_res.status == "marker_lost" or consecutive_stucks >= 2:
                                        if last_teleport_norm is not None:
                                            failed_waypoints.append(last_teleport_norm)
                                        consecutive_stucks = 0
                                        fast_action = "fast_reteleport_after_stuck"
                                        fast_result += (
                                            " -> 无位移/丢失追踪，按 M 换传送锚点: "
                                            + self.primitives.press_key("m", count=1)
                                        )
                                        fast_settle = 1.15
                                    else:
                                        pending_unstuck_vlm = True
                                        fast_result += " -> 无位移，请求 VLM 单次脱困"
                        elif not fast_action and tracking_confirmed:
                            if last_nav_unclear and last_teleport_norm is not None:
                                failed_waypoints.append(last_teleport_norm)
                                last_nav_unclear = False
                            fast_action = "fast_open_map"
                            fast_result = self.primitives.press_key("m", count=1)
                            fast_settle = 1.15
                        elif not fast_action:
                            fast_action = "fast_open_handbook"
                            fast_result = self.primitives.press_key("f1", count=1)
                            fast_settle = 1.15

                    if fast_action:
                        total_steps += 1
                        steps_in_current_camp += 1
                        if self.hunt_config.save_debug_frames:
                            cv2.imwrite(str(self.log_dir / f"step_{total_steps:03d}.jpg"), img_bgr)
                        recent_actions.append(f"{fast_action} -> {fast_result}")
                        self._emit(
                            f"[C{min(camps_cleared + 1, self.hunt_config.target_camps)} S{total_steps}] "
                            f"{fast_action} -> {fast_result} (0 Token)"
                        )
                        self._append_trace(
                            trace_path,
                            {
                                "step": total_steps,
                                "camp": camps_cleared,
                                "screen": screen,
                                "tool": fast_action,
                                "result": fast_result,
                                "has_marker": has_marker,
                                "enemy_hint": enemy_hint,
                                "loot_hits": loot_hits,
                                "cost_cny": 0.0,
                                "latency_sec": 0.0,
                            },
                        )
                        if camps_cleared >= self.hunt_config.target_camps:
                            stop_reason = (
                                f"已完成目标 {camps_cleared}/{self.hunt_config.target_camps} 个营地讨伐"
                            )
                            break
                        if fast_settle > 0:
                            self._settle(safety, fast_settle)
                        if steps_in_current_camp >= self.hunt_config.max_steps_per_camp:
                            stop_reason = (
                                f"单个营地步数达到上限 ({steps_in_current_camp}/{self.hunt_config.max_steps_per_camp})，已安全中止"
                            )
                            self._emit(stop_reason)
                            break
                        continue

                # ---------------- Focused VLM Decision Fallback ----------------
                if screen != "handbook":
                    tried_slots.clear()
                handbook_slots: list[tuple[int, int]] = []
                frame_for_vlm = img_bgr

                if pending_unstuck_vlm:
                    pending_unstuck_vlm = False
                    system_prompt = self._unstuck_prompt()
                    tools = _UNSTUCK_TOOLS
                    instruction = "导航刚回报卡住，请观察前方地形输出 1 个脱困工具。"
                elif screen == "handbook":
                    handbook_slots = detect_handbook_monster_slots(img_bgr)
                    frame_for_vlm = annotate_handbook_slots(img_bgr, handbook_slots)
                    system_prompt = self._handbook_som_prompt()
                    tools = _HANDBOOK_SOM_TOOLS
                    tried_hint = (
                        f"已点过但不是目标的编号：{sorted(tried_slots)}（请勿重复点击）。"
                        if tried_slots
                        else ""
                    )
                    instruction = (
                        f"目标怪物：「{self.hunt_config.target_monster}」。{tried_hint}"
                        f"左侧可见编号 1~{len(handbook_slots)}，请调用 handbook_action。"
                    )
                elif screen == "world_map":
                    system_prompt = self._map_prompt()
                    tools = _HANDBOOK_TOOLS
                    instruction = "观察当前大地图界面，点击离目标怪物圆标最近的蓝色传送锚点。"
                else:
                    system_prompt = WORLD_HUNT_SYSTEM_PROMPT
                    tools = WORLD_HUNT_TOOLS
                    instruction = self._build_instruction(
                        camps_cleared=camps_cleared,
                        steps_in_current_camp=steps_in_current_camp,
                        has_marker=has_marker,
                        enemy_hint=enemy_hint,
                        consecutive_similar=consecutive_similar,
                        recent_actions=recent_actions,
                    )

                vlm_frame = resize_for_vlm(
                    frame_for_vlm, (self.app_config.game.vlm_width, self.app_config.game.vlm_height)
                )
                decision = self.brain_client.decide_from_frame(
                    frame_bgr=vlm_frame,
                    user_instruction=instruction,
                    system_prompt=system_prompt,
                    tools=tools,
                    jpeg_quality=self.app_config.game.jpeg_quality,
                )

                total_steps += 1
                steps_in_current_camp += 1

                if self.hunt_config.save_debug_frames:
                    cv2.imwrite(str(self.log_dir / f"step_{total_steps:03d}.jpg"), img_bgr)

                if not decision.tool_calls:
                    consecutive_empty += 1
                    warn = f"step #{total_steps}: 模型未返回工具调用 ({decision.content[:80]})"
                    recent_actions.append(warn)
                    self._emit(warn)
                    self._append_trace(
                        trace_path,
                        {
                            "step": total_steps,
                            "camp": camps_cleared + 1,
                            "screen": screen,
                            "content": decision.content,
                            "tool": None,
                            "result": "empty_tool_calls",
                            "cost_cny": decision.estimated_cost_cny,
                        },
                    )
                    if consecutive_empty >= 3:
                        stop_reason = "连续 3 次未解析到有效工具调用，已安全中止"
                        break
                    safety.sleep(1.0)
                    continue

                consecutive_empty = 0
                call: ParsedToolCall = decision.tool_calls[0]
                name = call.name
                args = call.arguments or {}
                should_break = False
                result_text = ""
                settle_after = 0.0

                if name == "handbook_action":
                    hb_act = str(args.get("action", "")).strip().lower()
                    if hb_act == "close":
                        result_text = self.primitives.press_key("esc", count=1)
                        tracking_confirmed = True
                        tried_slots.clear()
                        settle_after = 1.15
                    elif hb_act == "click_track":
                        result_text = self.primitives.click_ui(750, 780, button="left")
                        tracking_confirmed = True
                        tried_slots.clear()
                        settle_after = 1.25
                    elif hb_act == "scroll_down":
                        rect = self.primitives._get_rect()
                        if rect is not None:
                            sx, sy = rect.norm_to_screen(355, 500)
                            self.primitives.driver.move_mouse_abs(sx, sy)
                        self.primitives.driver.scroll(-420)
                        tried_slots.clear()
                        result_text = "scrolled handbook list down (-420)"
                        settle_after = 0.60
                    elif hb_act == "click_slot":
                        raw_id = args.get("slot_id")
                        try:
                            slot_id = int(raw_id) if raw_id is not None else -1
                        except (TypeError, ValueError):
                            slot_id = -1
                        if slot_id < 1 or slot_id > len(handbook_slots) or slot_id in tried_slots:
                            untried = [i for i in range(1, len(handbook_slots) + 1) if i not in tried_slots]
                            if not untried:
                                rect = self.primitives._get_rect()
                                if rect is not None:
                                    sx, sy = rect.norm_to_screen(355, 500)
                                    self.primitives.driver.move_mouse_abs(sx, sy)
                                self.primitives.driver.scroll(-420)
                                tried_slots.clear()
                                result_text = "all slots tried -> scrolled handbook list down (-420)"
                                settle_after = 0.60
                            else:
                                slot_id = untried[0]
                                nx, ny = handbook_slots[slot_id - 1]
                                tried_slots.add(slot_id)
                                result_text = (
                                    f"slot fallback -> #{slot_id} "
                                    + self.primitives.click_ui(nx, ny, button="left")
                                )
                                settle_after = 0.65
                        else:
                            nx, ny = handbook_slots[slot_id - 1]
                            tried_slots.add(slot_id)
                            result_text = f"slot #{slot_id} " + self.primitives.click_ui(
                                nx, ny, button="left"
                            )
                            settle_after = 0.65
                    else:
                        result_text = f"ignored unknown handbook_action '{hb_act}'"
                elif name == "click_ui":
                    cx = int(args.get("x", 500))
                    cy = int(args.get("y", 500))
                    result_text = self.primitives.click_ui(
                        cx, cy, button=str(args.get("button", "left"))
                    )
                    if screen == "handbook" and cx >= 650 and cy >= 700:
                        tracking_confirmed = True
                        settle_after = 1.15
                    elif screen == "handbook" and not is_handbook_hunt_tab_active(img_bgr):
                        # Only auto-switch when we actually detect the colored Handbook [X] button
                        hh, ww = img_bgr.shape[:2]
                        x_btn = img_bgr[int(hh * 0.21) : int(hh * 0.26), int(ww * 0.852) : int(ww * 0.888)]
                        if x_btn.size > 0:
                            xhsv = cv2.cvtColor(x_btn, cv2.COLOR_BGR2HSV)
                            xh, xs, xv = (
                                float(xhsv[:, :, 0].mean()),
                                float(xhsv[:, :, 1].mean()),
                                float(xhsv[:, :, 2].mean()),
                            )
                            if 80.0 <= xh <= 112.0 and 45.0 <= xs <= 130.0 and 65.0 <= xv <= 145.0:
                                result_text += " -> switch_hunt_tab: " + self.primitives.click_ui(
                                    150, 495, button="left"
                                )
                                settle_after = 0.85

                    elif screen == "world_map":
                        last_teleport_norm = (cx, cy)
                        settle_after = 0.85
                    else:
                        settle_after = self.post_action_settle_sec
                elif name == "press_key":
                    key = str(args.get("key", "f")).lower()
                    result_text = self.primitives.press_key(key, count=int(args.get("count", 1)))
                    if screen == "handbook" and key == "esc":
                        tracking_confirmed = True
                        settle_after = 1.15
                    elif key in ("f1", "m"):
                        settle_after = 1.15
                    else:
                        settle_after = self.post_action_settle_sec
                elif name == "move_forward":
                    result_text = self.primitives.move_forward(
                        float(args.get("seconds", 2.0)),
                        sprint=bool(args.get("sprint", False)),
                        spam_f=bool(args.get("spam_f", False)),
                    )
                elif name == "turn_camera":
                    result_text = self.primitives.turn_camera(
                        float(args.get("dx_deg", 0.0)),
                        float(args.get("dy_deg", 0.0)),
                    )
                elif name == "wait_and_observe":
                    result_text = self.primitives.wait_and_observe(float(args.get("seconds", 2.0)))
                elif name == "run_combat":
                    dur = max(
                        3.0,
                        min(
                            30.0,
                            float(
                                args.get("duration_sec", self.app_config.combat.default_duration_sec)
                            ),
                        ),
                    )
                    profile = (
                        str(args.get("profile") or self.combat_profile).strip()
                        or self.combat_profile
                    )
                    res = self.combat_runner.run_loop(profile, duration_sec=dur)
                    combat_runs += 1
                    combat_total_sec += dur
                    result_text = (
                        f"combat '{res.profile_name}' ran {res.elapsed_sec:.1f}s "
                        f"({res.cycles_completed} cycles)"
                    )
                elif name == "scan_and_collect_nearby":
                    dur = float(args.get("seconds", 4.0))
                    result_text = self.primitives.scan_and_collect_nearby(dur)
                elif name == "follow_tracking_marker":
                    max_sec = max(5.0, min(40.0, float(args.get("max_seconds", 20.0))))
                    sprint = bool(args.get("sprint", True))
                    nav_res = self.navigator.follow_tracking_marker(
                        max_seconds=max_sec, sprint=sprint, stop_on_enemy=True
                    )
                    nav_runs += 1
                    if nav_res.oculus_detected:
                        oculus_alerts += 1
                    result_text = (
                        f"nav status={nav_res.status} steps={nav_res.steps_taken} "
                        f"dist={nav_res.last_marker_dist} ({nav_res.note})"
                    )
                    if nav_res.status == "enemy_encountered" and self.auto_combat_on_encounter:
                        dur = self.app_config.combat.default_duration_sec
                        cres = self.combat_runner.run_loop(self.combat_profile, duration_sec=dur)
                        collect_msg = self.primitives.scan_and_collect_nearby(3.5)
                        combat_runs += 1
                        combat_total_sec += dur
                        result_text += (
                            f" -> auto_combat '{cres.profile_name}' ({cres.elapsed_sec:.1f}s) "
                            f"-> {collect_msg}"
                        )
                    elif nav_res.status == "stuck":
                        result_text += " [请大脑观察画面绕开障碍物]"
                elif name == "report_camp_cleared":
                    opened = max(0, int(args.get("chests_opened", 0)))
                    chests_opened += opened
                    camps_cleared += 1
                    steps_in_current_camp = 0
                    note = str(args.get("note", "")).strip()
                    result_text = (
                        f"营地 {camps_cleared}/{self.hunt_config.target_camps} 已清理 "
                        f"(本营开箱={opened}, 累计开箱={chests_opened}) {note}".strip()
                    )
                    if camps_cleared >= self.hunt_config.target_camps:
                        should_break = True
                        stop_reason = (
                            f"已完成目标 {camps_cleared}/{self.hunt_config.target_camps} 个营地讨伐"
                        )
                elif name == "finish_task":
                    stop_reason = str(args.get("reason", "任务结束")).strip() or "任务结束"
                    result_text = f"finish_task: {stop_reason}"
                    should_break = True
                else:
                    result_text = f"ignored unknown tool '{name}'"

                recent_actions.append(f"{name}({args}) -> {result_text}")
                self._emit(
                    f"[C{min(camps_cleared + 1, self.hunt_config.target_camps)} S{total_steps}] "
                    f"{name} -> {result_text} ({decision.latency_sec:.2f}s, ¥{decision.estimated_cost_cny:.4f})"
                )
                self._append_trace(
                    trace_path,
                    {
                        "step": total_steps,
                        "camp": camps_cleared,
                        "screen": screen,
                        "content": decision.content,
                        "tool": name,
                        "arguments": args,
                        "result": result_text,
                        "has_marker": has_marker,
                        "enemy_hint": enemy_hint,
                        "prompt_tokens": decision.prompt_tokens,
                        "completion_tokens": decision.completion_tokens,
                        "cost_cny": decision.estimated_cost_cny,
                        "latency_sec": decision.latency_sec,
                    },
                )

                if should_break:
                    break

                if settle_after > 0:
                    self._settle(safety, settle_after)

                if steps_in_current_camp >= self.hunt_config.max_steps_per_camp:
                    stop_reason = (
                        f"单个营地步数达到上限 ({steps_in_current_camp}/{self.hunt_config.max_steps_per_camp})，已安全中止"
                    )
                    self._emit(stop_reason)
                    break

            if not stop_reason:
                if camps_cleared >= self.hunt_config.target_camps:
                    stop_reason = (
                        f"已完成目标 {camps_cleared}/{self.hunt_config.target_camps} 个营地讨伐"
                    )
                else:
                    stop_reason = (
                        f"总步数达到上限 ({total_steps}/{self.hunt_config.max_total_steps})，已安全中止"
                    )

        except EmergencyStopTriggered as exc:
            stop_reason = str(exc) or "用户触发急停"
            self._emit(f"已触发急停：{stop_reason}")
        finally:
            self.primitives.driver.release_all()

        tracker = self.brain_client.cost_tracker
        return WorldHuntReport(
            target_monster=self.hunt_config.target_monster,
            camps_cleared=camps_cleared,
            target_camps=self.hunt_config.target_camps,
            chests_opened=chests_opened,
            oculus_alerts=oculus_alerts,
            total_steps=total_steps,
            skipped_loading_frames=skipped_loading,
            nav_runs=nav_runs,
            combat_runs=combat_runs,
            combat_total_sec=combat_total_sec,
            vlm_calls=tracker.total_calls,
            prompt_tokens=tracker.total_prompt_tokens,
            completion_tokens=tracker.total_completion_tokens,
            total_cost_cny=tracker.total_cost_cny,
            avg_latency_sec=tracker.avg_latency_sec,
            stop_reason=stop_reason,
            log_dir=self.log_dir,
        )
