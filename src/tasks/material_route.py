"""P0-2b: Material route runner with optional VLM teleport, unstuck recovery, and spotter."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.brain.client import resize_for_vlm
from src.brain.prompts import MATERIAL_ROUTE_SYSTEM_PROMPT
from src.brain.tools import MATERIAL_ROUTE_TOOLS, ParsedToolCall
from src.config import AppConfig
from src.control.safety import EmergencyStopTriggered
from src.nav.recorder import MaterialRoute, RouteReplayer, RouteWaypoint


@dataclass(frozen=True)
class MaterialRouteReport:
    route_name: str
    material: str
    waypoints_completed: int
    total_waypoints: int
    combats_triggered: int
    unstuck_calls: int
    oculus_alerts: int
    vlm_calls: int
    total_cost_cny: float
    stop_reason: str
    log_dir: Path


class MaterialRouteTask:
    """Runs a recorded MaterialRoute offline (0 tokens) or with AI VLM escort."""

    def __init__(
        self,
        app_config: AppConfig,
        route: MaterialRoute,
        capturer: Any,
        primitives: Any,
        combat_runner: Any,
        replayer: RouteReplayer,
        brain_client: Any | None = None,
        combat_profile: str | None = None,
        auto_teleport: bool = False,
        max_cost_cny: float = 1.0,
        log_dir: Path | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.app_config = app_config
        self.route = route
        self.capturer = capturer
        self.primitives = primitives
        self.combat_runner = combat_runner
        self.replayer = replayer
        self.brain_client = brain_client
        self.combat_profile = combat_profile or app_config.combat.default_profile
        self.auto_teleport = auto_teleport
        self.max_cost_cny = float(max_cost_cny)
        self._on_event = on_event

        if log_dir is None:
            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_dir = app_config.logs_path / f"route_{route.name}_{ts}"
        else:
            self.log_dir = Path(log_dir)

    def _emit(self, message: str) -> None:
        if self._on_event is not None:
            self._on_event(message)

    def _can_call_vlm(self) -> bool:
        if self.brain_client is None:
            return False
        return self.brain_client.cost_tracker.total_cost_cny < self.max_cost_cny

    def _execute_vlm_call(self, call: ParsedToolCall) -> str:
        name = call.name
        args = call.arguments or {}
        if name == "click_ui":
            return self.primitives.click_ui(
                int(args.get("x", 500)),
                int(args.get("y", 500)),
                button=str(args.get("button", "left")),
            )
        if name == "press_key":
            return self.primitives.press_key(
                str(args.get("key", "f")), count=int(args.get("count", 1))
            )
        if name == "move_forward":
            return self.primitives.move_forward(
                float(args.get("seconds", 1.5)),
                sprint=bool(args.get("sprint", False)),
                spam_f=bool(args.get("spam_f", False)),
            )
        if name == "turn_camera":
            return self.primitives.turn_camera(
                float(args.get("dx_deg", 0.0)), float(args.get("dy_deg", 0.0))
            )
        if name == "scan_and_collect_nearby":
            return self.primitives.scan_and_collect_nearby(float(args.get("seconds", 3.0)))
        if name == "wait_and_observe":
            return self.primitives.wait_and_observe(float(args.get("seconds", 1.5)))
        if name == "run_combat":
            dur = float(args.get("duration_sec", self.app_config.combat.default_duration_sec))
            res = self.combat_runner.run_loop(self.combat_profile, duration_sec=dur)
            return f"combat '{res.profile_name}' ran {res.elapsed_sec:.1f}s"
        return f"ignored tool '{name}'"

    def _append_trace(self, trace_path: Path, record: dict[str, Any]) -> None:
        with trace_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _run_auto_teleport(self, trace_path: Path) -> None:
        if not self.auto_teleport or not self._can_call_vlm():
            return
        self._emit(f"[自动传送阶段] 目标锚点提示: {self.route.teleport_hint or self.route.name}")
        for step in range(1, 9):
            if not self._can_call_vlm():
                self._emit("自动传送阶段触发预算熔断，跳过剩余传送步骤")
                return
            frame = self.capturer.capture_game(fallback_fullscreen=self.replayer.fallback_fullscreen)
            instruction = (
                f"模式：传送就位（第 {step}/8 步）。路线={self.route.name}，目标特产={self.route.material}，"
                f"目标传送锚点提示={self.route.teleport_hint}。"
                "如果已传送落地进入大世界画面，请调用 replay_route 开始回放。"
            )
            vlm_frame = resize_for_vlm(
                frame.target_bgr, (self.app_config.game.vlm_width, self.app_config.game.vlm_height)
            )
            decision = self.brain_client.decide_from_frame(
                frame_bgr=vlm_frame,
                user_instruction=instruction,
                system_prompt=MATERIAL_ROUTE_SYSTEM_PROMPT,
                tools=MATERIAL_ROUTE_TOOLS,
                jpeg_quality=self.app_config.game.jpeg_quality,
            )
            if not decision.tool_calls:
                continue
            call = decision.tool_calls[0]
            if call.name in ("replay_route", "finish_task"):
                self._emit(f"[自动传送完成] {call.name} -> 开始回放路线")
                return
            res = self._execute_vlm_call(call)
            self._emit(f"[传送 S{step}] {call.name} -> {res}")
            self._append_trace(
                trace_path,
                {"phase": "teleport", "step": step, "tool": call.name, "args": call.arguments, "result": res},
            )

    def run(self) -> MaterialRouteReport:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        trace_path = self.log_dir / "trace.jsonl"

        waypoints_completed = 0
        combats = 0
        unstucks = 0
        oculus_alerts = 0
        stop_reason = "completed"

        def _on_enemy(_frame: Any) -> None:
            dur = self.app_config.combat.default_duration_sec
            cres = self.combat_runner.run_loop(self.combat_profile, duration_sec=dur)
            self.primitives.scan_and_collect_nearby(3.0)
            self._emit(f"  中途遇怪自动战斗完成: {cres.elapsed_sec:.1f}s ({cres.cycles_completed} cycles)")
            self._append_trace(trace_path, {"phase": "combat", "elapsed_sec": cres.elapsed_sec})

        def _on_stuck(post_frame: Any, wp: RouteWaypoint) -> None:
            if not self._can_call_vlm():
                self.primitives.press_key("space", count=1)
                return
            instruction = (
                f"模式：卡墙脱困。刚执行 {wp.action}(seconds={wp.seconds}) 后小地图几乎未位移。"
                "请观察前方地形，调用 1 个脱困工具（turn_camera / press_key space / move_forward）。"
            )
            vlm_frame = resize_for_vlm(
                post_frame.target_bgr, (self.app_config.game.vlm_width, self.app_config.game.vlm_height)
            )
            decision = self.brain_client.decide_from_frame(
                frame_bgr=vlm_frame,
                user_instruction=instruction,
                system_prompt=MATERIAL_ROUTE_SYSTEM_PROMPT,
                tools=MATERIAL_ROUTE_TOOLS,
                jpeg_quality=self.app_config.game.jpeg_quality,
            )
            if decision.tool_calls:
                call = decision.tool_calls[0]
                res = self._execute_vlm_call(call)
                self._emit(f"  [VLM 脱困] {call.name} -> {res}")
                self._append_trace(
                    trace_path,
                    {"phase": "unstuck", "tool": call.name, "args": call.arguments, "result": res},
                )

        def _on_collect_point(frame: Any, wp: RouteWaypoint) -> None:
            if not self._can_call_vlm():
                return
            instruction = (
                f"模式：采集点精定位。当前目标特产是「{self.route.material}」({wp.note})。"
                "如果画面中能看到目标特产且未捡到，请给出调整朝向或靠近采集的工具调用；否则 wait_and_observe。"
            )
            vlm_frame = resize_for_vlm(
                frame.target_bgr, (self.app_config.game.vlm_width, self.app_config.game.vlm_height)
            )
            decision = self.brain_client.decide_from_frame(
                frame_bgr=vlm_frame,
                user_instruction=instruction,
                system_prompt=MATERIAL_ROUTE_SYSTEM_PROMPT,
                tools=MATERIAL_ROUTE_TOOLS,
                jpeg_quality=self.app_config.game.jpeg_quality,
            )
            if decision.tool_calls:
                call = decision.tool_calls[0]
                res = self._execute_vlm_call(call)
                self._emit(f"  [VLM 采集辅助] {call.name} -> {res}")
                self._append_trace(
                    trace_path,
                    {"phase": "collect", "tool": call.name, "args": call.arguments, "result": res},
                )

        try:
            self._run_auto_teleport(trace_path)
            replay_res = self.replayer.replay(
                self.route,
                on_enemy=_on_enemy,
                on_stuck=_on_stuck,
                on_collect_point=_on_collect_point,
            )
            waypoints_completed = replay_res.waypoints_completed
            combats = replay_res.combats_triggered
            unstucks = replay_res.unstuck_calls
            oculus_alerts = replay_res.oculus_alerts
            stop_reason = replay_res.stop_reason
        except EmergencyStopTriggered as exc:
            stop_reason = str(exc) or "用户触发急停"
            self._emit(f"已触发急停：{stop_reason}")
        finally:
            self.primitives.driver.release_all()

        vlm_calls = self.brain_client.cost_tracker.total_calls if self.brain_client is not None else 0
        total_cost = self.brain_client.cost_tracker.total_cost_cny if self.brain_client is not None else 0.0

        return MaterialRouteReport(
            route_name=self.route.name,
            material=self.route.material,
            waypoints_completed=waypoints_completed,
            total_waypoints=len(self.route.waypoints),
            combats_triggered=combats,
            unstuck_calls=unstucks,
            oculus_alerts=oculus_alerts,
            vlm_calls=vlm_calls,
            total_cost_cny=total_cost,
            stop_reason=stop_reason,
            log_dir=self.log_dir,
        )
