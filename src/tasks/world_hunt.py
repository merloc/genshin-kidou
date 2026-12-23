"""P0-2a: Open-world monster material hunting via Adventurer Handbook tracking + mid-brain nav."""

from __future__ import annotations

import datetime as dt
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2

from src.brain.client import resize_for_vlm
from src.brain.prompts import WORLD_HUNT_SYSTEM_PROMPT
from src.brain.tools import WORLD_HUNT_TOOLS, ParsedToolCall
from src.capture.screen import crop_minimap
from src.config import AppConfig, WorldHuntConfig
from src.control.safety import EmergencyStopTriggered
from src.nav.minimap import detect_yellow_tracking_marker
from src.tasks.domain_detectors import frames_are_similar, has_enemy_hp_hint, is_loading_screen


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


class WorldHuntTask:
    """Combines VLM handbook/map/chest decisions with zero-token minimap tracking and combat."""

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
        self.fallback_fullscreen = fallback_fullscreen
        self.loading_wait_sec = loading_wait_sec
        self.post_action_settle_sec = post_action_settle_sec
        self._on_event = on_event

        if log_dir is None:
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_dir = app_config.logs_path / f"hunt_{ts}"
        else:
            self.log_dir = Path(log_dir)

    def _emit(self, message: str) -> None:
        if self._on_event is not None:
            self._on_event(message)

    def _append_trace(self, trace_path: Path, record: dict[str, Any]) -> None:
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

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
                    self._emit(f"[跳过加载画面 #{skipped_loading}] 零 Token 等待 {self.loading_wait_sec:.1f}s")
                    safety.sleep(self.loading_wait_sec)
                    continue

                if last_frame_bgr is not None and frames_are_similar(last_frame_bgr, img_bgr):
                    consecutive_similar += 1
                else:
                    consecutive_similar = 0
                last_frame_bgr = img_bgr.copy()

                mm = crop_minimap(img_bgr, self.app_config.game.minimap_roi)
                has_marker = detect_yellow_tracking_marker(mm) is not None
                enemy_hint = has_enemy_hp_hint(img_bgr)

                instruction = self._build_instruction(
                    camps_cleared=camps_cleared,
                    steps_in_current_camp=steps_in_current_camp,
                    has_marker=has_marker,
                    enemy_hint=enemy_hint,
                    consecutive_similar=consecutive_similar,
                    recent_actions=recent_actions,
                )

                vlm_frame = resize_for_vlm(
                    img_bgr, (self.app_config.game.vlm_width, self.app_config.game.vlm_height)
                )
                decision = self.brain_client.decide_from_frame(
                    frame_bgr=vlm_frame,
                    user_instruction=instruction,
                    system_prompt=WORLD_HUNT_SYSTEM_PROMPT,
                    tools=WORLD_HUNT_TOOLS,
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

                if name == "click_ui":
                    result_text = self.primitives.click_ui(
                        int(args.get("x", 500)),
                        int(args.get("y", 500)),
                        button=str(args.get("button", "left")),
                    )
                elif name == "press_key":
                    result_text = self.primitives.press_key(
                        str(args.get("key", "f")),
                        count=int(args.get("count", 1)),
                    )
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
                        min(30.0, float(args.get("duration_sec", self.app_config.combat.default_duration_sec))),
                    )
                    profile = str(args.get("profile") or self.combat_profile).strip() or self.combat_profile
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
                        stop_reason = f"已完成目标 {camps_cleared}/{self.hunt_config.target_camps} 个营地讨伐"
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

                if (
                    name in ("click_ui", "press_key")
                    and self.post_action_settle_sec > 0
                    and not getattr(self.primitives.driver, "dry_run", False)
                ):
                    safety.sleep(self.post_action_settle_sec)

                if steps_in_current_camp >= self.hunt_config.max_steps_per_camp:
                    stop_reason = (
                        f"单个营地步数达到上限 ({steps_in_current_camp}/{self.hunt_config.max_steps_per_camp})，已安全中止"
                    )
                    self._emit(stop_reason)
                    break

            if not stop_reason:
                if camps_cleared >= self.hunt_config.target_camps:
                    stop_reason = f"已完成目标 {camps_cleared}/{self.hunt_config.target_camps} 个营地讨伐"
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
