"""Robust CompactDSL parser stripping <think> tags (essential for qwen3-vl:4b) with JSON fallback."""

from __future__ import annotations

import json
import re
import shlex
from typing import Any

from src.s2.base import CompactCommand

VALID_OPS: frozenset[str] = frozenset(
    {
        "NOOP",
        "UI_CLICK",
        "KEY",
        "NAV",
        "GLIDE",
        "APPROACH",
        "STEER",
        "COMBAT",
        "LOOT",
        "WAIT",
        "DONE",
        "ASK_BGI",
    }
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)\s*```", re.DOTALL)


def _coerce_scalar(val: str) -> Any:
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _strip_noise(raw_text: str) -> str:
    txt = _THINK_RE.sub("", str(raw_text or "")).strip()
    fence_match = _FENCE_RE.search(txt)
    if fence_match:
        txt = fence_match.group(1).strip()
    return txt


def _try_json_fallback(text: str, epoch_id: int, base_frame_ts: float) -> CompactCommand | None:
    if not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    op = str(obj.get("op") or obj.get("name") or obj.get("action") or "").strip().upper()
    if op not in VALID_OPS:
        return None
    args = obj.get("args") or obj.get("arguments") or {k: v for k, v in obj.items() if k not in ("op", "name", "action")}
    if not isinstance(args, dict):
        args = {}
    return CompactCommand(op=op, args=args, raw=text, epoch_id=epoch_id, base_frame_ts=base_frame_ts)


def parse_compact_dsl(
    raw_text: str,
    epoch_id: int = 1,
    base_frame_ts: float = 0.0,
) -> CompactCommand:
    """Parse one-line CompactDSL from local Qwen or cloud Doubao, safely defaulting to NOOP."""
    cleaned = _strip_noise(raw_text)
    if not cleaned:
        return CompactCommand(op="NOOP", raw=str(raw_text), epoch_id=epoch_id, base_frame_ts=base_frame_ts)

    # Try JSON fallback first if full cleaned payload is JSON
    jcmd = _try_json_fallback(cleaned, epoch_id, base_frame_ts)
    if jcmd is not None:
        return jcmd

    # Find the first line starting with a known DSL op
    candidate = ""
    for line in cleaned.splitlines():
        ln = line.strip()
        if not ln:
            continue
        first_tok = ln.split(None, 1)[0].strip("`:,.").upper()
        if first_tok in VALID_OPS:
            candidate = ln
            break
    if not candidate:
        return CompactCommand(op="NOOP", raw=cleaned[:120], epoch_id=epoch_id, base_frame_ts=base_frame_ts)

    try:
        tokens = shlex.split(candidate)
    except ValueError:
        tokens = candidate.split()

    op = tokens[0].strip("`:,.").upper()
    if op not in VALID_OPS:
        return CompactCommand(op="NOOP", raw=candidate, epoch_id=epoch_id, base_frame_ts=base_frame_ts)

    args: dict[str, Any] = {}
    pos: list[str] = []
    for tok in tokens[1:]:
        if "=" in tok and not tok.startswith("="):
            k, v = tok.split("=", 1)
            k = k.strip().lower()
            v = v.strip()
            if k == "sprint":
                args[k] = v not in ("0", "false", "False", "")
            else:
                args[k] = _coerce_scalar(v)
        else:
            pos.append(tok)

    if op == "KEY" and pos and "key" not in args:
        args["key"] = pos[0].lower()
    elif op == "WAIT" and pos and "seconds" not in args:
        try:
            args["seconds"] = float(pos[0])
        except ValueError:
            args["seconds"] = 1.0
    elif op == "UI_CLICK":
        if len(pos) >= 2 and "x" not in args and "y" not in args:
            try:
                args["x"] = int(float(pos[0]))
                args["y"] = int(float(pos[1]))
            except ValueError:
                args["target"] = " ".join(pos)
        elif pos and "target" not in args:
            args["target"] = " ".join(pos)
    elif op == "DONE" and pos and "reason" not in args:
        args["reason"] = " ".join(pos)
    elif op == "APPROACH" and pos and "target" not in args:
        args["target"] = " ".join(pos)
    elif op == "ASK_BGI" and pos and "path" not in args:
        args["path"] = pos[0]
    elif op == "GLIDE" and pos and "bearing" not in args:
        try:
            args["bearing"] = float(pos[0])
        except ValueError:
            pass

    return CompactCommand(op=op, args=args, raw=candidate, epoch_id=epoch_id, base_frame_ts=base_frame_ts)
