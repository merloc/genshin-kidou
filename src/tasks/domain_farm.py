"""Automated domain farming loop combining VLM brain + local combat cerebellum."""

from __future__ import annotations

import datetime as dt
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2

from src.brain.client import resize_for_vlm
from src.brain.prompts import DOMAIN_FARM_SYSTEM_PROMPT
from src.brain.tools import DOMAIN_FARM_TOOLS, ParsedToolCall
from src.config import AppConfig, DomainFarmConfig
from src.control.safety import EmergencyStopTriggered
from src.tasks.domain_detectors import frames_are_similar, has_enemy_hp_hint, is_loading_screen


@dataclass(frozen=True)
class DomainFarmReport:
    runs_completed: int
    target_runs: int
    total_steps: int
    skipped_loading_frames: int
    combat_runs: int
    combat_total_sec: float
    vlm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_cost_cny: float
    avg_latency_sec: float
    stop_reason: str
    log_dir: Path


class DomainFarmTask:
    """Stateless-frame VLM decision loop with local combat delegation and budget guards."""

    def __init__(
        self,
        app_config: AppConfig,
        farm_config: DomainFarmConfig,
        capturer: Any,
        primitives: Any,
        combat_runner: Any,
        brain_client: Any,
        combat_profile: str | None = None,
        fallback_fullscreen: bool = False,
        loading_wait_sec: float = 1.5,
        post_action_settle_sec: float = 0.65,
        log_dir: Path | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.app_config = app_config
        self.farm_config = farm_config
        self.capturer = capturer
        self.primitives = primitives
        self.combat_runner = combat_runner
        self.brain_client = brain_client
        self.combat_profile = combat_profile or app_config.combat.default_profile
        self.fallback_fullscreen = fallback_fullscreen
        self.loading_wait_sec = loading_wait_sec
        self.post_action_settle_sec = post_action_settle_sec
        self._on_event = on_event

        if log_dir is None:
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_dir = app_config.logs_path / f"domain_{ts}"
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
        runs_completed: int,
        steps_in_current_run: int,
        enemy_hint: bool,
        consecutive_similar: int,
        recent_actions: deque[str],
    ) -> str:
        current_run = runs_completed + 1
        lines = [
            f"任务：刷秘境材料（当前第 {current_run}/{self.farm_config.target_runs} 轮，本轮第 {steps_in_current_run + 1} 步）。",
            f"树脂偏好：{self.farm_config.resin_preference}。",
            f"默认战斗配队：{self.combat_profile}。",
            f"轻量视觉提示：{'检测到疑似怪物红血条' if enemy_hint else '未检测到明显红血条'}。",
        ]
        if consecutive_similar >= 2:
            lines.append(
                f"警告：画面已连续 {consecutive_similar} 次几乎无变化，可能卡墙或点击无效，请尝试换方向或重新确认按钮坐标。"
            )
        if recent_actions:
            lines.append("最近动作记录：")
            for item in list(recent_actions)[-5:]:
                lines.append(f"- {item}")
        return "\n".join(lines)

    def _dispatch_action(
        self,
        call: ParsedToolCall,
        runs_completed: int,
    ) -> tuple[str, int, bool, str, bool]:
        """Execute one parsed tool call.

        Returns:
            (result_text, new_runs_completed, should_break, stop_reason, ran_combat)
        """
        name = call.name
        args = call.arguments or {}

        if name == "click_ui":
            x = int(args.get("x", 500))
            y = int(args.get("y", 500))
            btn = str(args.get("button", "left"))
            return self.primitives.click_ui(x, y, button=btn), runs_completed, False, "", False

        if name == "press_key":
            key = str(args.get("key", "f"))
            count = int(args.get("count", 1))
            return self.primitives.press_key(key, count=count), runs_completed, False, "", False

        if name == "move_forward":
            seconds = float(args.get("seconds", 2.5))
            sprint = bool(args.get("sprint", False))
            spam_f = bool(args.get("spam_f", False))
            return (
                self.primitives.move_forward(seconds, sprint=sprint, spam_f=spam_f),
                runs_completed,
                False,
                "",
                False,
            )

        if name == "turn_camera":
            dx_deg = float(args.get("dx_deg", 0.0))
            dy_deg = float(args.get("dy_deg", 0.0))
            return self.primitives.turn_camera(dx_deg, dy_deg), runs_completed, False, "", False

        if name == "wait_and_observe":
            seconds = float(args.get("seconds", 2.0))
            return self.primitives.wait_and_observe(seconds), runs_completed, False, "", False

        if name == "run_combat":
            dur = float(args.get("duration_sec", self.app_config.combat.default_duration_sec))
            dur = max(3.0, min(30.0, dur))
            profile = str(args.get("profile") or self.combat_profile).strip() or self.combat_profile
            res = self.combat_runner.run_loop(profile, duration_sec=dur)
            text = (
                f"combat '{res.profile_name}' ran {res.elapsed_sec:.1f}s "
                f"({res.cycles_completed} cycles, {res.steps_executed} steps)"
            )
            return text, runs_completed, False, "", True

        if name == "complete_run_and_click":
            next_action = str(args.get("next_action", "exit")).strip().lower()
            resin_used = str(args.get("resin_used", "unknown")).strip().lower()
            x = int(args.get("x", 500))
            y = int(args.get("y", 500))
            new_completed = runs_completed + 1

            # Safety guard: never accidentally click "retry" once target_runs is satisfied
            if new_completed >= self.farm_config.target_runs and next_action == "retry":
                msg = (
                    f"已达到目标 {new_completed}/{self.farm_config.target_runs} 轮，"
                    f"跳过模型误选的 retry 点击（resin={resin_used}）"
                )
                self._emit(msg)
                return msg, new_completed, True, f"已完成目标 {new_completed}/{self.farm_config.target_runs} 轮刷本", False

            click_msg = self.primitives.click_ui(x, y, button="left")
            tracker = self.brain_client.cost_tracker
            msg = (
                f"第 {new_completed}/{self.farm_config.target_runs} 轮完成 "
                f"(resin={resin_used}, next={next_action}) -> {click_msg} | "
                f"累计费用 ¥{tracker.total_cost_cny:.4f}"
            )
            self._emit(msg)
            if next_action == "exit" or new_completed >= self.farm_config.target_runs:
                reason = (
                    f"已完成目标 {new_completed}/{self.farm_config.target_runs} 轮刷本"
                    if new_completed >= self.farm_config.target_runs
                    else f"模型选择退出秘境（已完成 {new_completed}/{self.farm_config.target_runs} 轮）"
                )
                return msg, new_completed, True, reason, False
            return msg, new_completed, False, "", False

        if name == "finish_task":
            reason = str(args.get("reason", "任务结束")).strip() or "任务结束"
            return f"finish_task: {reason}", runs_completed, True, reason, False

        return f"ignored unknown tool '{name}'", runs_completed, False, "", False

    def run(self) -> DomainFarmReport:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        trace_path = self.log_dir / "trace.jsonl"
        safety = self.primitives.driver.safety

        runs_completed = 0
        total_steps = 0
        steps_in_current_run = 0
        skipped_loading = 0
        combat_runs = 0
        combat_total_sec = 0.0
        consecutive_similar = 0
        consecutive_empty = 0
        last_frame_bgr = None
        recent_actions: deque[str] = deque(maxlen=6)
        stop_reason = ""

        try:
            while total_steps < self.farm_config.max_total_steps and runs_completed < self.farm_config.target_runs:
                safety.check_or_raise()

                # Budget circuit breaker
                current_cost = self.brain_client.cost_tracker.total_cost_cny
                if current_cost >= self.farm_config.max_cost_cny:
                    stop_reason = (
                        f"触发预算熔断 (¥{current_cost:.4f} >= ¥{self.farm_config.max_cost_cny:.2f})"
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

                enemy_hint = has_enemy_hp_hint(img_bgr)
                user_instruction = self._build_instruction(
                    runs_completed=runs_completed,
                    steps_in_current_run=steps_in_current_run,
                    enemy_hint=enemy_hint,
                    consecutive_similar=consecutive_similar,
                    recent_actions=recent_actions,
                )

                vlm_frame = resize_for_vlm(
                    img_bgr, (self.app_config.game.vlm_width, self.app_config.game.vlm_height)
                )
                decision = self.brain_client.decide_from_frame(
                    frame_bgr=vlm_frame,
                    user_instruction=user_instruction,
                    system_prompt=DOMAIN_FARM_SYSTEM_PROMPT,
                    tools=DOMAIN_FARM_TOOLS,
                    jpeg_quality=self.app_config.game.jpeg_quality,
                )

                total_steps += 1
                steps_in_current_run += 1

                if self.farm_config.save_debug_frames:
                    frame_file = self.log_dir / f"step_{total_steps:03d}.jpg"
                    cv2.imwrite(str(frame_file), img_bgr)

                if not decision.tool_calls:
                    consecutive_empty += 1
                    warn = f"step #{total_steps}: 模型未返回工具调用 ({decision.content[:80]})"
                    recent_actions.append(warn)
                    self._emit(warn)
                    self._append_trace(
                        trace_path,
                        {
                            "step": total_steps,
                            "run": runs_completed + 1,
                            "content": decision.content,
                            "tool": None,
                            "result": "empty_tool_calls",
                            "enemy_hint": enemy_hint,
                            "cost_cny": decision.estimated_cost_cny,
                            "latency_sec": decision.latency_sec,
                        },
                    )
                    if consecutive_empty >= 3:
                        stop_reason = "连续 3 次未解析到有效工具调用，已安全中止"
                        break
                    safety.sleep(1.0)
                    continue

                consecutive_empty = 0
                call = decision.tool_calls[0]
                t_combat_before = combat_total_sec
                result_text, new_runs, should_break, reason, ran_combat = self._dispatch_action(
                    call, runs_completed
                )
                if ran_combat:
                    combat_runs += 1
                    combat_total_sec += float(
                        call.arguments.get("duration_sec", self.app_config.combat.default_duration_sec)
                    )
                    _ = t_combat_before  # reserved for readability

                if new_runs != runs_completed:
                    runs_completed = new_runs
                    steps_in_current_run = 0

                recent_actions.append(f"{call.name}({call.arguments}) -> {result_text}")
                self._emit(
                    f"[R{min(runs_completed + 1, self.farm_config.target_runs)} S{total_steps}] "
                    f"{call.name} -> {result_text} ({decision.latency_sec:.2f}s, ¥{decision.estimated_cost_cny:.4f})"
                )

                self._append_trace(
                    trace_path,
                    {
                        "step": total_steps,
                        "run": runs_completed,
                        "content": decision.content,
                        "tool": call.name,
                        "arguments": call.arguments,
                        "result": result_text,
                        "enemy_hint": enemy_hint,
                        "consecutive_similar": consecutive_similar,
                        "prompt_tokens": decision.prompt_tokens,
                        "completion_tokens": decision.completion_tokens,
                        "cost_cny": decision.estimated_cost_cny,
                        "latency_sec": decision.latency_sec,
                    },
                )

                if should_break:
                    stop_reason = reason
                    break

                if (
                    call.name in ("click_ui", "press_key")
                    and self.post_action_settle_sec > 0
                    and not getattr(self.primitives.driver, "dry_run", False)
                ):
                    safety.sleep(self.post_action_settle_sec)

                if steps_in_current_run >= self.farm_config.max_steps_per_run:
                    stop_reason = (
                        f"单轮步数达到上限 ({steps_in_current_run}/{self.farm_config.max_steps_per_run})，已安全中止"
                    )
                    self._emit(stop_reason)
                    break

            if not stop_reason:
                if runs_completed >= self.farm_config.target_runs:
                    stop_reason = f"已完成目标 {runs_completed}/{self.farm_config.target_runs} 轮刷本"
                else:
                    stop_reason = (
                        f"总步数达到上限 ({total_steps}/{self.farm_config.max_total_steps})，已安全中止"
                    )

        except EmergencyStopTriggered as exc:
            stop_reason = str(exc) or "用户触发急停"
            self._emit(f"已触发急停：{stop_reason}")
        finally:
            self.primitives.driver.release_all()

        tracker = self.brain_client.cost_tracker
        return DomainFarmReport(
            runs_completed=runs_completed,
            target_runs=self.farm_config.target_runs,
            total_steps=total_steps,
            skipped_loading_frames=skipped_loading,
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
