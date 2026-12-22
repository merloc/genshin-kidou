"""OpenAI-format Tool Calling schemas and resilient response parser."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParsedToolCall:
    name: str
    arguments: dict[str, Any]
    call_id: str = ""


MILESTONE1_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "click_ui",
            "description": "在游戏菜单、弹窗、地图或结算界面点击归一化坐标 (0~1000)。左上角为 (0,0)，右下角为 (1000,1000)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "minimum": 0, "maximum": 1000, "description": "归一化横坐标 0~1000"},
                    "y": {"type": "integer", "minimum": 0, "maximum": 1000, "description": "归一化纵坐标 0~1000"},
                    "button": {"type": "string", "enum": ["left", "right"], "default": "left"},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press_key",
            "description": "点按键盘按键，例如 f(交互/拾取)、m(地图)、f1(冒险之证)、esc、1~4(切人)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "按键名称，如 f, m, esc, f1, space, 1, 2, 3, 4"},
                    "count": {"type": "integer", "minimum": 1, "maximum": 10, "default": 1},
                },
                "required": ["key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_forward",
            "description": "按住 W 向前移动指定秒数，可选冲刺与沿途狂按 F 拾取/开钥匙/领古树。",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "minimum": 0.1, "maximum": 15.0},
                    "sprint": {"type": "boolean", "default": False},
                    "spam_f": {"type": "boolean", "default": False},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "turn_camera",
            "description": "通过相对鼠标位移转动 3D 视角，正数向右/向下，负数向左/向上。",
            "parameters": {
                "type": "object",
                "properties": {
                    "dx_deg": {"type": "number", "minimum": -180, "maximum": 180, "description": "水平转动角度"},
                    "dy_deg": {"type": "number", "minimum": -60, "maximum": 60, "default": 0, "description": "垂直俯仰角度"},
                },
                "required": ["dx_deg"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wait_and_observe",
            "description": "等待过场动画、传送读条或战斗特效结束后重新观察画面。",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "number", "minimum": 0.5, "maximum": 15.0, "default": 2.0},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "当前任务已完成、体力耗尽或无法继续时结束并返回原因。",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "结束原因说明"},
                },
                "required": ["reason"],
            },
        },
    },
]

DOMAIN_FARM_TOOLS: list[dict[str, Any]] = [
    *MILESTONE1_TOOLS,
    {
        "type": "function",
        "function": {
            "name": "run_combat",
            "description": "启动本地 30Hz 配队战斗小脑执行连招循环（期间零 Token 消耗）。战斗阶段必须调用此工具，不要手动逐下点击。",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration_sec": {
                        "type": "number",
                        "minimum": 3.0,
                        "maximum": 30.0,
                        "default": 12.0,
                        "description": "本轮战斗循环持续秒数",
                    },
                    "profile": {
                        "type": "string",
                        "description": "可选：指定配队配置名（留空使用默认配置）",
                    },
                },
                "required": ["duration_sec"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "complete_run_and_click",
            "description": "在奖励结算界面（可见“再次挑战”或“退出秘境”按钮）调用：一次性记录本轮刷本完成并点击目标按钮。",
            "parameters": {
                "type": "object",
                "properties": {
                    "next_action": {
                        "type": "string",
                        "enum": ["retry", "exit"],
                        "description": "还需继续刷选 retry（点击再次挑战），已达目标轮数选 exit（点击退出秘境）",
                    },
                    "x": {"type": "integer", "minimum": 0, "maximum": 1000, "description": "按钮归一化横坐标 0~1000"},
                    "y": {"type": "integer", "minimum": 0, "maximum": 1000, "description": "按钮归一化纵坐标 0~1000"},
                    "resin_used": {
                        "type": "string",
                        "enum": ["condensed", "original", "unknown"],
                        "default": "unknown",
                        "description": "本轮消耗的树脂类型",
                    },
                },
                "required": ["next_action", "x", "y"],
            },
        },
    },
]

_RUN_COMBAT_TOOL: dict[str, Any] = DOMAIN_FARM_TOOLS[len(MILESTONE1_TOOLS)]

_SCAN_COLLECT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "scan_and_collect_nearby",
        "description": "在原地小幅度旋转视角并高频按 F 扫荡拾取周围的掉落材料、特产（如清心）或已解锁宝箱。",
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "number",
                    "minimum": 1.0,
                    "maximum": 10.0,
                    "default": 4.0,
                    "description": "扫荡拾取持续秒数",
                },
            },
            "required": ["seconds"],
        },
    },
}

WORLD_HUNT_TOOLS: list[dict[str, Any]] = [
    *MILESTONE1_TOOLS,
    _RUN_COMBAT_TOOL,
    _SCAN_COLLECT_TOOL,
    {
        "type": "function",
        "function": {
            "name": "follow_tracking_marker",
            "description": "启动本地零 Token 中脑视觉导航，沿着左上角小地图的黄色讨伐追踪标奔跑。遇怪、卡墙或抵达时会自动交回控制权。",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_seconds": {
                        "type": "number",
                        "minimum": 5.0,
                        "maximum": 40.0,
                        "default": 20.0,
                    },
                    "sprint": {"type": "boolean", "default": True},
                },
                "required": ["max_seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "report_camp_cleared",
            "description": "确认当前讨伐营地已清理完毕（掉落物已捡、附近已解锁宝箱已开）时调用，用于累计完成营地数并准备追踪下一个目标。",
            "parameters": {
                "type": "object",
                "properties": {
                    "chests_opened": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 5,
                        "default": 0,
                        "description": "本营地顺手开启的宝箱数量",
                    },
                    "note": {"type": "string", "default": "", "description": "简短备注"},
                },
                "required": ["chests_opened"],
            },
        },
    },
]

MATERIAL_ROUTE_TOOLS: list[dict[str, Any]] = [
    *MILESTONE1_TOOLS,
    _RUN_COMBAT_TOOL,
    _SCAN_COLLECT_TOOL,
    {
        "type": "function",
        "function": {
            "name": "replay_route",
            "description": "传送到达目标锚点后调用：启动本地中脑按录制路线回放采集特产（途中遇怪/卡墙会自动回调）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "route_name": {"type": "string", "description": "路线名称"},
                },
                "required": ["route_name"],
            },
        },
    },
]


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Fallback parser extracting JSON tool-call dicts from markdown or raw text."""
    results: list[dict[str, Any]] = []
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = fenced if fenced else [text]

    for chunk in candidates:
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                results.append(obj)
            elif isinstance(obj, list):
                results.extend(item for item in obj if isinstance(item, dict))
            continue
        except json.JSONDecodeError:
            pass

        # Best-effort brace scanning for inline JSON snippets
        start = chunk.find("{")
        end = chunk.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(chunk[start : end + 1])
                if isinstance(obj, dict):
                    results.append(obj)
            except json.JSONDecodeError:
                pass
    return results


def parse_tool_calls_from_message(message: Any) -> list[ParsedToolCall]:
    """Parse OpenAI native tool_calls, with resilient JSON-in-content fallback for small VLMs."""
    parsed: list[ParsedToolCall] = []

    raw_tool_calls = getattr(message, "tool_calls", None) or []
    for tc in raw_tool_calls:
        fn = getattr(tc, "function", None)
        if fn is None:
            continue
        name = str(getattr(fn, "name", "")).strip()
        raw_args = getattr(fn, "arguments", "{}")
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(str(raw_args) or "{}")
            except json.JSONDecodeError:
                args = {"_raw": str(raw_args)}
        if name:
            parsed.append(ParsedToolCall(name=name, arguments=args, call_id=str(getattr(tc, "id", ""))))

    if parsed:
        return parsed

    # Fallback: parse {"name": "...", "arguments": {...}} or {"tool": "...", "args": {...}}
    content = getattr(message, "content", None) or ""
    if isinstance(content, str) and content.strip():
        for obj in _extract_json_objects(content):
            name = obj.get("name") or obj.get("tool")
            args = obj.get("arguments") if "arguments" in obj else obj.get("args", {})
            if isinstance(name, str) and name.strip() and isinstance(args, dict):
                parsed.append(ParsedToolCall(name=name.strip(), arguments=args))

    return parsed
