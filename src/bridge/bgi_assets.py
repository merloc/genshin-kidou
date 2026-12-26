"""BetterGI experience asset reuse: pathing JSON parser, combat macro importer, and SFT label mapper."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from src.combat.profile import CombatProfile, CombatStep


@dataclass(frozen=True)
class BgiWaypoint:
    id: int
    x: float
    y: float
    type: str = "path"
    move_mode: str = "walk"
    action: str = ""
    action_params: str = ""


@dataclass(frozen=True)
class BgiRouteSummary:
    path: Path
    rel_path: str
    name: str
    material: str
    author: str = ""
    description: str = ""
    teleport_count: int = 0
    target_count: int = 0
    waypoint_count: int = 0
    move_modes: tuple[str, ...] = ()
    actions: tuple[str, ...] = ()
    terrain_tags: tuple[str, ...] = ()
    recommended_anchor: str = ""
    waypoints: tuple[BgiWaypoint, ...] = ()


_ANCHOR_HINT_RE = re.compile(r"([\u4e00-\u9fa5A-Za-z0-9]+?(?:传送锚点|七天神像|锚点|神像|秘境))")
_SEP_RE = re.compile(r"[;\n]+")
_ACTION_RE = re.compile(r"^([a-zA-Z_]+)(?:\(([^)]*)\))?$")
_IGNORED_MAT_PREFIXES = ("采集", "收集", "刷", "挖", "讨伐", "锄地", "路径")


def _extract_terrain_tags(move_modes: Sequence[str], actions: Sequence[str]) -> tuple[str, ...]:
    tags: list[str] = []
    mode_set = {m.lower() for m in move_modes}
    act_set = {a.lower() for a in actions}
    if "fly" in mode_set:
        tags.append("高差滑翔")
    if "climb" in mode_set:
        tags.append("需攀爬")
    if "swim" in mode_set:
        tags.append("涉水")
    if "fight" in act_set:
        tags.append("含战斗")
    if "stop_flying" in act_set:
        tags.append("下落防摔")
    return tuple(tags)


def _infer_material(info: dict[str, Any], path: Path, root_dir: Path | None) -> str:
    explicit = str(info.get("material") or "").strip()
    if explicit:
        return explicit
    name = str(info.get("name") or "").strip()
    if name:
        base = re.split(r"[-_—·\s(（]", name, maxsplit=1)[0].strip()
        for prefix in _IGNORED_MAT_PREFIXES:
            if base.startswith(prefix) and len(base) > len(prefix):
                base = base[len(prefix) :].strip()
        if base:
            return base
    if root_dir is not None:
        try:
            rel = path.resolve().relative_to(root_dir.resolve())
            if len(rel.parts) >= 2:
                return rel.parts[0].strip()
        except Exception:
            pass
    return path.stem.strip()


def _infer_anchor(info: dict[str, Any]) -> str:
    explicit = str(info.get("teleport_hint") or "").strip()
    if explicit:
        return explicit
    for field in (info.get("name"), info.get("description")):
        text = str(field or "").strip()
        if not text:
            continue
        m = _ANCHOR_HINT_RE.search(text)
        if m:
            return m.group(1)
    return ""


def parse_bgi_pathing_json(path: Path, root_dir: Path | None = None) -> BgiRouteSummary | None:
    """Parse a BetterGI pathing JSON (info + positions) or legacy Kidou JSON route file."""
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    info = data.get("info") if isinstance(data.get("info"), dict) else data
    raw_positions = data.get("positions")
    has_bgi_positions = isinstance(raw_positions, list) and len(raw_positions) > 0
    has_legacy_meta = bool(info.get("material") or info.get("teleport_hint"))
    if not has_bgi_positions and not has_legacy_meta:
        return None

    waypoints: list[BgiWaypoint] = []
    move_modes_seen: list[str] = []
    actions_seen: list[str] = []
    teleport_count = 0
    target_count = 0

    if isinstance(raw_positions, list):
        for idx, raw_wp in enumerate(raw_positions, start=1):
            if not isinstance(raw_wp, dict):
                continue
            wp_type = str(raw_wp.get("type") or "path").strip().lower()
            move_mode = str(raw_wp.get("move_mode") or "walk").strip().lower()
            action = str(raw_wp.get("action") or "").strip().lower()
            action_params = str(raw_wp.get("action_params") or "").strip()
            try:
                wx = float(raw_wp.get("x", 0.0) or 0.0)
                wy = float(raw_wp.get("y", 0.0) or 0.0)
            except (TypeError, ValueError):
                wx, wy = 0.0, 0.0
            try:
                wid = int(raw_wp.get("id", idx) or idx)
            except (TypeError, ValueError):
                wid = idx
            if wp_type == "teleport":
                teleport_count += 1
            elif wp_type == "target":
                target_count += 1
            if move_mode and move_mode not in move_modes_seen:
                move_modes_seen.append(move_mode)
            if action and action not in actions_seen:
                actions_seen.append(action)
            waypoints.append(
                BgiWaypoint(
                    id=wid,
                    x=wx,
                    y=wy,
                    type=wp_type,
                    move_mode=move_mode,
                    action=action,
                    action_params=action_params,
                )
            )

    try:
        rel_path = str(path.resolve().relative_to(root_dir.resolve())).replace("\\", "/") if root_dir is not None else path.name
    except Exception:
        rel_path = path.name

    name = str(info.get("name") or path.stem).strip()
    material = _infer_material(info, path, root_dir)
    author = str(info.get("author") or "").strip()
    description = str(info.get("description") or "").strip()
    recommended_anchor = _infer_anchor(info)
    terrain_tags = _extract_terrain_tags(move_modes_seen, actions_seen)

    return BgiRouteSummary(
        path=path,
        rel_path=rel_path,
        name=name,
        material=material,
        author=author,
        description=description,
        teleport_count=teleport_count,
        target_count=target_count,
        waypoint_count=len(waypoints),
        move_modes=tuple(move_modes_seen),
        actions=tuple(actions_seen),
        terrain_tags=terrain_tags,
        recommended_anchor=recommended_anchor,
        waypoints=tuple(waypoints),
    )


def scan_bgi_routes_dir(directory: Path) -> list[BgiRouteSummary]:
    """Recursively scan a directory for BetterGI pathing JSON or legacy route metadata files."""
    if not directory.exists():
        return []
    out: list[BgiRouteSummary] = []
    for p in sorted(directory.rglob("*.json")):
        if not p.is_file():
            continue
        summary = parse_bgi_pathing_json(p, root_dir=directory)
        if summary is not None:
            out.append(summary)
    return out


def _parse_float_arg(raw_arg: str, default: float) -> float:
    cleaned = raw_arg.strip()
    if not cleaned:
        return default
    try:
        return max(0.0, float(cleaned))
    except ValueError:
        return default


def convert_bgi_combat_script(
    text: str,
    profile_name: str,
    description: str = "",
) -> CombatProfile:
    """Convert a BetterGI combat strategy script into a validated Kidou CombatProfile."""
    slot_map: dict[str, str] = {}
    slots: dict[str, str] = {}
    rotation: list[CombatStep] = []
    current_slot: str | None = None

    for chunk in _SEP_RE.split(str(text or "")):
        line = chunk.strip()
        if not line:
            continue
        # Strip inline // or # comments
        line = re.split(r"\s*(?://|#)", line, maxsplit=1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        char_name, action_seq = parts[0].strip(), parts[1].strip()
        if not char_name or not action_seq:
            continue

        if char_name not in slot_map:
            if len(slot_map) >= 4:
                raise ValueError(f"BetterGI combat script exceeds 4 party slots near '{char_name}'")
            slot_num = str(len(slot_map) + 1)
            slot_map[char_name] = slot_num
            slots[slot_num] = char_name
        target_slot = slot_map[char_name]
        if target_slot != current_slot:
            rotation.append(CombatStep(action="switch", target=target_slot, wait_after=0.25))
            current_slot = target_slot

        for raw_tok in action_seq.split(","):
            tok = raw_tok.strip()
            if not tok:
                continue
            m = _ACTION_RE.match(tok)
            if not m:
                continue
            op = m.group(1).lower()
            arg = (m.group(2) or "").strip().lower()
            if op == "e":
                if arg == "hold":
                    rotation.append(CombatStep(action="skill_hold", duration=0.9, wait_after=0.2))
                else:
                    rotation.append(CombatStep(action="skill", wait_after=0.2))
            elif op == "q":
                rotation.append(CombatStep(action="burst", wait_after=0.4))
            elif op == "attack":
                dur = _parse_float_arg(arg, 0.8) if arg else 0.8
                rotation.append(CombatStep(action="attack", duration=dur, wait_after=0.1))
            elif op == "charge":
                dur = _parse_float_arg(arg, 1.5) if arg else 1.5
                rotation.append(CombatStep(action="charge", duration=dur, wait_after=0.15))
            elif op == "dash":
                rotation.append(CombatStep(action="dash", wait_after=0.15))
            elif op == "jump":
                rotation.append(CombatStep(action="jump", wait_after=0.15))
            elif op == "wait":
                dur = _parse_float_arg(arg, 0.3) if arg else 0.3
                rotation.append(CombatStep(action="wait", duration=dur, wait_after=0.0))

    if not rotation:
        raise ValueError(f"No valid combat actions parsed for BetterGI profile '{profile_name}'")

    return CombatProfile(
        name=profile_name.strip() or "bgi_imported",
        description=description.strip() or "从 BetterGI 战斗策略脚本导入的配队循环",
        slots=slots,
        rotation=rotation,
    )


def export_combat_profile_yaml(profile: CombatProfile, out_path: Path) -> Path:
    """Serialize a CombatProfile to YAML compatible with src.combat.profile.load_combat_profile."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps_payload: list[dict[str, Any]] = []
    for step in profile.rotation:
        item: dict[str, Any] = {"action": step.action}
        if step.target is not None:
            item["target"] = step.target
        if step.duration > 0:
            item["duration"] = round(float(step.duration), 3)
        if step.count != 1:
            item["count"] = int(step.count)
        if abs(step.spin_deg) > 1e-6:
            item["spin_deg"] = float(step.spin_deg)
        item["wait_after"] = round(float(step.wait_after), 3)
        steps_payload.append(item)

    payload = {
        "name": profile.name,
        "description": profile.description,
        "slots": dict(profile.slots),
        "rotation": steps_payload,
    }
    out_path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out_path


def bgi_waypoint_to_dsl_label(
    wp: BgiWaypoint,
    bearing_deg: float | None = None,
    interact_items: Sequence[str] = (),
    enemy_hp_present: bool = False,
) -> str | None:
    """Map an active BetterGI waypoint + visual cues into a CompactDSL training label."""
    wp_type = (wp.type or "path").strip().lower()
    move_mode = (wp.move_mode or "walk").strip().lower()
    action = (wp.action or "").strip().lower()

    if wp_type == "teleport":
        return None
    if action == "fight" or enemy_hp_present:
        return "COMBAT profile=default mode=engage ttl=8.0"
    if wp_type == "target" and interact_items:
        return "LOOT ttl=3.0"
    if move_mode == "fly":
        brg = int(round(bearing_deg)) % 360 if bearing_deg is not None else 0
        return f"GLIDE bearing={brg} ttl=4.0"
    if move_mode in ("walk", "dash", "run", "climb", "jump"):
        brg = int(round(bearing_deg or 0.0)) % 360
        sprint = 1 if move_mode in ("dash", "run") else 0
        return f"NAV bearing={brg} sprint={sprint} ttl=3.0"
    return None
