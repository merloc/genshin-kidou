"""YAML-backed team combat rotation profile schema and loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_COMBAT_ACTIONS: frozenset[str] = frozenset(
    {"switch", "skill", "skill_hold", "burst", "attack", "charge", "dash", "jump", "wait"}
)


@dataclass(frozen=True)
class CombatStep:
    action: str
    target: str | None = None
    duration: float = 0.0
    count: int = 1
    spin_deg: float = 0.0
    wait_after: float = 0.15


@dataclass(frozen=True)
class CombatProfile:
    name: str
    description: str
    slots: dict[str, str] = field(default_factory=dict)
    rotation: list[CombatStep] = field(default_factory=list)


def _parse_step(raw: dict[str, Any], idx: int, profile_name: str) -> CombatStep:
    action = str(raw.get("action", "")).strip().lower()
    if action not in SUPPORTED_COMBAT_ACTIONS:
        raise ValueError(
            f"Combat profile '{profile_name}' step #{idx}: unsupported action '{action}'. "
            f"Supported: {sorted(SUPPORTED_COMBAT_ACTIONS)}"
        )
    target_val = raw.get("target")
    target = str(target_val).strip().lower() if target_val is not None else None
    if action == "switch" and not target:
        raise ValueError(f"Combat profile '{profile_name}' step #{idx}: 'switch' requires 'target' (e.g. '1'..'4').")
    return CombatStep(
        action=action,
        target=target,
        duration=max(0.0, float(raw.get("duration", 0.0))),
        count=max(1, int(raw.get("count", 1))),
        spin_deg=float(raw.get("spin_deg", 0.0)),
        wait_after=max(0.0, float(raw.get("wait_after", 0.15))),
    )


def _resolve_profile_path(name_or_path: str, profiles_dir: Path) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    if candidate.suffix.lower() in (".yaml", ".yml"):
        direct = profiles_dir / candidate.name
        if direct.is_file():
            return direct
    yaml_path = profiles_dir / f"{name_or_path}.yaml"
    if yaml_path.is_file():
        return yaml_path
    yml_path = profiles_dir / f"{name_or_path}.yml"
    if yml_path.is_file():
        return yml_path
    raise FileNotFoundError(f"Combat profile '{name_or_path}' not found in {profiles_dir}")


def load_combat_profile(name_or_path: str, profiles_dir: Path) -> CombatProfile:
    """Load and validate a combat profile YAML by stem name or file path."""
    path = _resolve_profile_path(name_or_path, profiles_dir)
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}

    name = str(data.get("name") or path.stem).strip()
    description = str(data.get("description", "")).strip()
    raw_slots = data.get("slots", {}) or {}
    slots = {str(k): str(v) for k, v in raw_slots.items()}
    raw_rotation = data.get("rotation", []) or []
    rotation = [_parse_step(step, i + 1, name) for i, step in enumerate(raw_rotation)]
    if not rotation:
        raise ValueError(f"Combat profile '{name}' ({path}) has an empty rotation.")

    return CombatProfile(name=name, description=description, slots=slots, rotation=rotation)


def list_combat_profiles(profiles_dir: Path) -> list[CombatProfile]:
    """Load all YAML combat profiles from profiles_dir sorted by filename."""
    if not profiles_dir.exists():
        return []
    files = sorted(
        p for p in profiles_dir.iterdir() if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
    )
    return [load_combat_profile(str(p), profiles_dir) for p in files]
