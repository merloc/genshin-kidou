"""Configuration loading utilities for genshin-kidou."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml
from dotenv import load_dotenv


@dataclass
class BackendConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str
    default_api_key: str = ""
    timeout_sec: int = 30
    max_tokens: int = 512
    temperature: float = 0.1
    thinking: str = ""
    price_per_1m_input_cny: float = 0.0
    price_per_1m_output_cny: float = 0.0

    def resolve_api_key(self) -> str:
        val = os.getenv(self.api_key_env, "").strip()
        if val:
            return val
        return self.default_api_key

    def resolve_model(self) -> str:
        override = os.getenv("KIDOU_MODEL_OVERRIDE", "").strip()
        return override if override else self.model


@dataclass
class GameConfig:
    window_titles: list[str] = field(default_factory=lambda: ["原神", "Genshin Impact"])
    target_width: int = 1280
    target_height: int = 720
    vlm_width: int = 960
    vlm_height: int = 540
    jpeg_quality: int = 78
    minimap_roi: tuple[float, float, float, float] = (0.025, 0.020, 0.155, 0.250)


@dataclass
class ControlConfig:
    emergency_stop_key: str = "f12"
    mouse_sensitivity_scale: float = 8.5
    click_jitter_px: int = 3
    action_delay_ms_min: int = 35
    action_delay_ms_max: int = 85


@dataclass
class PathsConfig:
    logs_dir: str = "logs"
    routes_dir: str = "routes"


@dataclass
class CombatConfig:
    profiles_dir: str = "src/combat/profiles"
    default_profile: str = "default"
    default_duration_sec: float = 12.0


@dataclass
class DomainFarmConfig:
    target_runs: int = 4
    resin_preference: str = "condensed_first"
    max_steps_per_run: int = 25
    max_total_steps: int = 120
    max_cost_cny: float = 2.0
    save_debug_frames: bool = True


@dataclass
class NavigationConfig:
    heading_deadzone_deg: float = 12.0
    turn_gain: float = 0.75
    max_turn_step_deg: float = 55.0
    step_walk_sec: float = 0.85
    arrival_norm_dist: float = 0.28
    stuck_threshold: float = 2.2
    stuck_max_strikes: int = 3
    detect_oculus: bool = True


@dataclass
class WorldHuntConfig:
    target_monster: str = "丘丘人"
    target_camps: int = 5
    max_steps_per_camp: int = 20
    max_total_steps: int = 120
    max_cost_cny: float = 2.0
    save_debug_frames: bool = True


@dataclass
class HudConfig:
    enabled_by_default: bool = False
    alpha: float = 0.86
    width: int = 380
    position: str = "top_right"
    click_reticle: bool = True
    oculus_beep: bool = True


@dataclass
class AppConfig:
    active_backend: str
    backends: dict[str, BackendConfig]
    game: GameConfig
    control: ControlConfig
    paths: PathsConfig
    project_root: Path
    combat: CombatConfig = field(default_factory=CombatConfig)
    domain_farm: DomainFarmConfig = field(default_factory=DomainFarmConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    world_hunt: WorldHuntConfig = field(default_factory=WorldHuntConfig)
    hud: HudConfig = field(default_factory=HudConfig)

    def get_backend(self, name: str | None = None) -> BackendConfig:
        target = name or self.active_backend
        if target not in self.backends:
            available = ", ".join(sorted(self.backends.keys()))
            raise KeyError(f"Unknown backend '{target}'. Available: {available}")
        return self.backends[target]

    @property
    def logs_path(self) -> Path:
        p = self.project_root / self.paths.logs_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def routes_path(self) -> Path:
        p = self.project_root / self.paths.routes_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def combat_profiles_path(self) -> Path:
        return self.project_root / self.combat.profiles_dir


def resolve_ollama_base_url(default_base_url: str) -> str:
    """Resolve the Ollama OpenAI-compatible base URL, preferring OLLAMA_HOST if set."""
    raw = os.getenv("OLLAMA_HOST", "").strip()
    if not raw:
        return default_base_url
    if "://" not in raw:
        raw = f"http://127.0.0.1{raw}" if raw.startswith(":") else f"http://{raw}"
    parsed = urlsplit(raw)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    host_fmt = f"[{host}]" if ":" in host else host
    netloc = f"{host_fmt}:{parsed.port}" if parsed.port is not None else host_fmt
    path = parsed.path.rstrip("/")
    if not path:
        path = "/v1"
    elif not path.endswith("/v1"):
        path = f"{path}/v1"
    return f"{scheme}://{netloc}{path}"


def _parse_backend(name: str, raw: dict[str, Any]) -> BackendConfig:
    base_url = str(raw["base_url"])
    if name == "ollama":
        base_url = resolve_ollama_base_url(base_url)
    return BackendConfig(
        name=name,
        base_url=base_url,
        model=str(raw["model"]),
        api_key_env=str(raw.get("api_key_env", "")),
        default_api_key=str(raw.get("default_api_key", "")),
        timeout_sec=int(raw.get("timeout_sec", 30)),
        max_tokens=int(raw.get("max_tokens", 512)),
        temperature=float(raw.get("temperature", 0.1)),
        thinking=str(raw.get("thinking", "")).strip(),
        price_per_1m_input_cny=float(raw.get("price_per_1m_input_cny", 0.0)),
        price_per_1m_output_cny=float(raw.get("price_per_1m_output_cny", 0.0)),
    )


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load config.yaml (with optional config.local.yaml override) and .env."""
    root = Path.cwd() if config_path is None else Path(config_path).resolve().parent
    cfg_file = Path(config_path) if config_path is not None else root / "config.yaml"

    load_dotenv(root / ".env", override=False)

    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f) or {}

    local_cfg = root / "config.local.yaml"
    if local_cfg.exists():
        with local_cfg.open("r", encoding="utf-8") as f:
            local_data = yaml.safe_load(f) or {}
        _deep_merge(data, local_data)

    raw_backends = data.get("backends", {})
    backends = {name: _parse_backend(name, cfg) for name, cfg in raw_backends.items()}

    raw_game = data.get("game", {})
    roi = raw_game.get("minimap_roi", [0.025, 0.020, 0.155, 0.250])
    game = GameConfig(
        window_titles=list(raw_game.get("window_titles", ["原神", "Genshin Impact"])),
        target_width=int(raw_game.get("target_width", 1280)),
        target_height=int(raw_game.get("target_height", 720)),
        vlm_width=int(raw_game.get("vlm_width", 960)),
        vlm_height=int(raw_game.get("vlm_height", 540)),
        jpeg_quality=int(raw_game.get("jpeg_quality", 78)),
        minimap_roi=(float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])),
    )

    raw_ctrl = data.get("control", {})
    control = ControlConfig(
        emergency_stop_key=str(raw_ctrl.get("emergency_stop_key", "f12")).lower(),
        mouse_sensitivity_scale=float(raw_ctrl.get("mouse_sensitivity_scale", 8.5)),
        click_jitter_px=int(raw_ctrl.get("click_jitter_px", 3)),
        action_delay_ms_min=int(raw_ctrl.get("action_delay_ms_min", 35)),
        action_delay_ms_max=int(raw_ctrl.get("action_delay_ms_max", 85)),
    )

    raw_paths = data.get("paths", {})
    paths = PathsConfig(
        logs_dir=str(raw_paths.get("logs_dir", "logs")),
        routes_dir=str(raw_paths.get("routes_dir", "routes")),
    )

    raw_combat = data.get("combat", {})
    combat = CombatConfig(
        profiles_dir=str(raw_combat.get("profiles_dir", "src/combat/profiles")),
        default_profile=str(raw_combat.get("default_profile", "default")),
        default_duration_sec=float(raw_combat.get("default_duration_sec", 12.0)),
    )

    raw_farm = data.get("domain_farm", {})
    domain_farm = DomainFarmConfig(
        target_runs=int(raw_farm.get("target_runs", 4)),
        resin_preference=str(raw_farm.get("resin_preference", "condensed_first")),
        max_steps_per_run=int(raw_farm.get("max_steps_per_run", 25)),
        max_total_steps=int(raw_farm.get("max_total_steps", 120)),
        max_cost_cny=float(raw_farm.get("max_cost_cny", 2.0)),
        save_debug_frames=bool(raw_farm.get("save_debug_frames", True)),
    )

    raw_nav = data.get("navigation", {})
    navigation = NavigationConfig(
        heading_deadzone_deg=float(raw_nav.get("heading_deadzone_deg", 12.0)),
        turn_gain=float(raw_nav.get("turn_gain", 0.75)),
        max_turn_step_deg=float(raw_nav.get("max_turn_step_deg", 55.0)),
        step_walk_sec=float(raw_nav.get("step_walk_sec", 0.85)),
        arrival_norm_dist=float(raw_nav.get("arrival_norm_dist", 0.28)),
        stuck_threshold=float(raw_nav.get("stuck_threshold", 2.2)),
        stuck_max_strikes=int(raw_nav.get("stuck_max_strikes", 3)),
        detect_oculus=bool(raw_nav.get("detect_oculus", True)),
    )

    raw_hunt = data.get("world_hunt", {})
    world_hunt = WorldHuntConfig(
        target_monster=str(raw_hunt.get("target_monster", "丘丘人")),
        target_camps=int(raw_hunt.get("target_camps", 5)),
        max_steps_per_camp=int(raw_hunt.get("max_steps_per_camp", 20)),
        max_total_steps=int(raw_hunt.get("max_total_steps", 120)),
        max_cost_cny=float(raw_hunt.get("max_cost_cny", 2.0)),
        save_debug_frames=bool(raw_hunt.get("save_debug_frames", True)),
    )

    raw_hud = data.get("hud", {})
    hud = HudConfig(
        enabled_by_default=bool(raw_hud.get("enabled_by_default", False)),
        alpha=float(raw_hud.get("alpha", 0.86)),
        width=int(raw_hud.get("width", 380)),
        position=str(raw_hud.get("position", "top_right")),
        click_reticle=bool(raw_hud.get("click_reticle", True)),
        oculus_beep=bool(raw_hud.get("oculus_beep", True)),
    )

    env_backend = os.getenv("KIDOU_BACKEND", "").strip()
    if env_backend:
        active_backend = env_backend
    else:
        active_backend = str(data.get("active_backend", "volcengine"))
        if active_backend in backends and not backends[active_backend].resolve_api_key():
            for b_name, b_cfg in backends.items():
                if b_name != "ollama" and b_cfg.resolve_api_key():
                    active_backend = b_name
                    break

    return AppConfig(
        active_backend=active_backend,
        backends=backends,
        game=game,
        control=control,
        paths=paths,
        project_root=root,
        combat=combat,
        domain_farm=domain_farm,
        navigation=navigation,
        world_hunt=world_hunt,
        hud=hud,
    )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> None:
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
