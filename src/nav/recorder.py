"""Lightweight material route recorder, JSON storage, and AI-escorted replayer."""

from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from src.capture.screen import crop_minimap
from src.config import GameConfig, NavigationConfig
from src.nav.minimap import (
    detect_oculus_star,
    detect_player_heading,
    minimap_displacement_score,
    shortest_angle_diff,
)
from src.tasks.domain_detectors import has_enemy_hp_hint, is_loading_screen

try:
    from pynput import keyboard as pynput_keyboard  # type: ignore
except Exception:  # pragma: no cover
    pynput_keyboard = None

SUPPORTED_WAYPOINT_ACTIONS: frozenset[str] = frozenset(
    {"move_forward", "turn", "press_key", "wait", "collect"}
)


@dataclass(frozen=True)
class RouteWaypoint:
    action: str
    seconds: float = 0.0
    sprint: bool = False
    spam_f: bool = False
    target_heading_deg: float | None = None
    dx_deg: float = 0.0
    dy_deg: float = 0.0
    key: str = ""
    count: int = 1
    note: str = ""


@dataclass(frozen=True)
class MaterialRoute:
    name: str
    material: str
    description: str
    teleport_hint: str
    waypoints: list[RouteWaypoint]
    created_at: str = ""


@dataclass(frozen=True)
class RouteReplayResult:
    route_name: str
    waypoints_completed: int
    total_waypoints: int
    combats_triggered: int
    unstuck_calls: int
    oculus_alerts: int
    stop_reason: str = ""


def _parse_waypoint(raw: dict[str, Any], idx: int, route_name: str) -> RouteWaypoint:
    action = str(raw.get("action", "")).strip().lower()
    if action not in SUPPORTED_WAYPOINT_ACTIONS:
        raise ValueError(
            f"Route '{route_name}' waypoint #{idx}: unsupported action '{action}'. "
            f"Supported: {sorted(SUPPORTED_WAYPOINT_ACTIONS)}"
        )
    hdg = raw.get("target_heading_deg")
    return RouteWaypoint(
        action=action,
        seconds=max(0.0, float(raw.get("seconds", 0.0))),
        sprint=bool(raw.get("sprint", False)),
        spam_f=bool(raw.get("spam_f", False)),
        target_heading_deg=float(hdg) if hdg is not None else None,
        dx_deg=float(raw.get("dx_deg", 0.0)),
        dy_deg=float(raw.get("dy_deg", 0.0)),
        key=str(raw.get("key", "")).strip().lower(),
        count=max(1, int(raw.get("count", 1))),
        note=str(raw.get("note", "")).strip(),
    )


def save_route(route: MaterialRoute, routes_dir: Path) -> Path:
    routes_dir.mkdir(parents=True, exist_ok=True)
    path = routes_dir / f"{route.name}.json"
    payload = {
        "name": route.name,
        "material": route.material,
        "description": route.description,
        "teleport_hint": route.teleport_hint,
        "created_at": route.created_at or dt.datetime.now().isoformat(timespec="seconds"),
        "waypoints": [asdict(wp) for wp in route.waypoints],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_route(name_or_path: str, routes_dir: Path) -> MaterialRoute:
    candidate = Path(name_or_path)
    if candidate.is_file():
        path = candidate
    else:
        stem = name_or_path[:-5] if name_or_path.lower().endswith(".json") else name_or_path
        path = routes_dir / f"{stem}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Route '{name_or_path}' not found in {routes_dir}")

    data = json.loads(path.read_text(encoding="utf-8"))
    name = str(data.get("name") or path.stem).strip()
    waypoints = [
        _parse_waypoint(wp, i + 1, name) for i, wp in enumerate(data.get("waypoints", []) or [])
    ]
    return MaterialRoute(
        name=name,
        material=str(data.get("material", "")).strip(),
        description=str(data.get("description", "")).strip(),
        teleport_hint=str(data.get("teleport_hint", "")).strip(),
        waypoints=waypoints,
        created_at=str(data.get("created_at", "")).strip(),
    )


def list_routes(routes_dir: Path) -> list[MaterialRoute]:
    if not routes_dir.exists():
        return []
    files = sorted(p for p in routes_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json")
    return [load_route(str(p), routes_dir) for p in files]


def events_to_waypoints(events: list[dict[str, Any]]) -> list[RouteWaypoint]:
    """Convert raw timestamped key events into clean, replayable RouteWaypoints."""
    ordered = sorted(events, key=lambda e: float(e.get("t", 0.0)))
    waypoints: list[RouteWaypoint] = []

    w_down_t: float | None = None
    w_heading: float | None = None
    w_sprint = False
    w_spam_f = False

    for ev in ordered:
        ev_type = str(ev.get("type", "")).lower()
        key = str(ev.get("key", "")).lower()
        t = float(ev.get("t", 0.0))

        if key == "w":
            if ev_type == "key_down" and w_down_t is None:
                w_down_t = t
                raw_hdg = ev.get("heading_deg")
                w_heading = float(raw_hdg) if raw_hdg is not None else None
                w_sprint = False
                w_spam_f = False
            elif ev_type == "key_up" and w_down_t is not None:
                dur = t - w_down_t
                if dur >= 0.12:
                    waypoints.append(
                        RouteWaypoint(
                            action="move_forward",
                            seconds=round(dur, 2),
                            sprint=w_sprint,
                            spam_f=w_spam_f,
                            target_heading_deg=round(w_heading, 1) if w_heading is not None else None,
                        )
                    )
                w_down_t = None
                w_heading = None
                w_sprint = False
                w_spam_f = False
        elif key == "shift" and ev_type == "key_down":
            if w_down_t is not None:
                w_sprint = True
        elif key == "f" and ev_type == "key_down":
            if w_down_t is not None:
                w_spam_f = True
            else:
                waypoints.append(
                    RouteWaypoint(action="collect", seconds=2.5, note="录制的采集交互点")
                )
        elif key == "space" and ev_type == "key_down":
            waypoints.append(RouteWaypoint(action="press_key", key="space", count=1))

    # Flush unclosed trailing 'w' press if any
    if w_down_t is not None and ordered:
        dur = float(ordered[-1].get("t", w_down_t)) - w_down_t
        if dur >= 0.12:
            waypoints.append(
                RouteWaypoint(
                    action="move_forward",
                    seconds=round(dur, 2),
                    sprint=w_sprint,
                    spam_f=w_spam_f,
                    target_heading_deg=round(w_heading, 1) if w_heading is not None else None,
                )
            )

    return waypoints


class RouteRecorder:
    """Records player keyboard movement + minimap heading into a MaterialRoute JSON."""

    def __init__(
        self,
        game_config: GameConfig,
        capturer: Any | None = None,
        stop_key: str = "f10",
        cancel_key: str = "f12",
        fallback_fullscreen: bool = False,
    ) -> None:
        self.game_config = game_config
        self.capturer = capturer
        self.stop_key = stop_key.lower()
        self.cancel_key = cancel_key.lower()
        self.fallback_fullscreen = fallback_fullscreen

    def _sample_heading(self) -> float | None:
        if self.capturer is None:
            return None
        try:
            frame = self.capturer.capture_game(fallback_fullscreen=self.fallback_fullscreen)
            mm = crop_minimap(frame.target_bgr, self.game_config.minimap_roi)
            return detect_player_heading(mm)
        except Exception:
            return None

    def _key_name(self, key: Any) -> str | None:
        if hasattr(key, "char") and key.char:
            return str(key.char).lower()
        name = getattr(key, "name", None)
        if not name:
            return None
        n = str(name).lower()
        if n in ("shift", "shift_l", "shift_r"):
            return "shift"
        return n

    def record(
        self,
        name: str,
        material: str,
        teleport_hint: str,
        description: str,
        routes_dir: Path,
    ) -> tuple[MaterialRoute, Path | None]:
        if pynput_keyboard is None:
            raise RuntimeError("pynput 未安装，无法使用键盘路线录制器。")

        events: list[dict[str, Any]] = []
        pressed_now: set[str] = set()
        cancelled = {"flag": False}
        t0 = time.perf_counter()

        def _on_press(key: Any) -> bool | None:
            k = self._key_name(key)
            if not k:
                return None
            if k == self.cancel_key:
                cancelled["flag"] = True
                return False
            if k == self.stop_key:
                return False
            if k in ("w", "shift", "f", "space") and k not in pressed_now:
                pressed_now.add(k)
                hdg = self._sample_heading() if k == "w" else None
                events.append(
                    {"type": "key_down", "key": k, "t": time.perf_counter() - t0, "heading_deg": hdg}
                )
            return None

        def _on_release(key: Any) -> None:
            k = self._key_name(key)
            if k and k in pressed_now:
                pressed_now.discard(k)
                events.append({"type": "key_up", "key": k, "t": time.perf_counter() - t0})

        with pynput_keyboard.Listener(on_press=_on_press, on_release=_on_release) as listener:
            listener.join()

        if cancelled["flag"]:
            empty = MaterialRoute(
                name=name,
                material=material,
                description=description,
                teleport_hint=teleport_hint,
                waypoints=[],
            )
            return empty, None

        waypoints = events_to_waypoints(events)
        route = MaterialRoute(
            name=name,
            material=material,
            description=description,
            teleport_hint=teleport_hint,
            waypoints=waypoints,
            created_at=dt.datetime.now().isoformat(timespec="seconds"),
        )
        saved_path = save_route(route, routes_dir)
        return route, saved_path


class RouteReplayer:
    """Replays a recorded MaterialRoute with optional combat, unstuck, collect, and oculus hooks."""

    def __init__(
        self,
        capturer: Any,
        primitives: Any,
        game_config: GameConfig,
        nav_config: NavigationConfig,
        fallback_fullscreen: bool = False,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.capturer = capturer
        self.primitives = primitives
        self.game_config = game_config
        self.nav_config = nav_config
        self.fallback_fullscreen = fallback_fullscreen
        self._on_event = on_event

    def _emit(self, message: str) -> None:
        if self._on_event is not None:
            self._on_event(message)

    def replay(
        self,
        route: MaterialRoute,
        on_enemy: Callable[[Any], None] | None = None,
        on_stuck: Callable[[Any, RouteWaypoint], None] | None = None,
        on_collect_point: Callable[[Any, RouteWaypoint], None] | None = None,
        on_oculus: Callable[[Any], None] | None = None,
    ) -> RouteReplayResult:
        safety = self.primitives.driver.safety
        completed = 0
        combats = 0
        unstucks = 0
        oculus_alerts = 0
        stop_reason = "completed"

        try:
            for idx, wp in enumerate(route.waypoints, start=1):
                safety.check_or_raise()
                frame = self.capturer.capture_game(fallback_fullscreen=self.fallback_fullscreen)
                img = frame.target_bgr
                if is_loading_screen(img):
                    safety.sleep(0.6)
                    frame = self.capturer.capture_game(fallback_fullscreen=self.fallback_fullscreen)
                    img = frame.target_bgr

                if has_enemy_hp_hint(img) and on_enemy is not None:
                    self._emit(f"[航点 {idx}/{len(route.waypoints)}] 遭遇敌人，触发自动战斗")
                    on_enemy(frame)
                    combats += 1

                mm_before = crop_minimap(img, self.game_config.minimap_roi)
                if self.nav_config.detect_oculus and detect_oculus_star(mm_before) is not None:
                    oculus_alerts += 1
                    self._emit(f"[航点 {idx}/{len(route.waypoints)}] ✨ 顺路发现疑似神瞳白星！")
                    if on_oculus is not None:
                        on_oculus(frame)

                if wp.action == "move_forward":
                    if wp.target_heading_deg is not None:
                        heading = detect_player_heading(mm_before)
                        if heading is not None:
                            diff = shortest_angle_diff(heading, wp.target_heading_deg)
                            if abs(diff) > self.nav_config.heading_deadzone_deg:
                                self.primitives.turn_camera(diff, 0.0)
                    self.primitives.move_forward(wp.seconds or 0.5, sprint=wp.sprint, spam_f=wp.spam_f)
                    if wp.seconds >= 0.8:
                        post_frame = self.capturer.capture_game(
                            fallback_fullscreen=self.fallback_fullscreen
                        )
                        mm_after = crop_minimap(post_frame.target_bgr, self.game_config.minimap_roi)
                        disp = minimap_displacement_score(mm_before, mm_after)
                        if disp < self.nav_config.stuck_threshold and on_stuck is not None:
                            self._emit(f"[航点 {idx}] 疑似卡墙 (disp={disp:.2f})，请求大脑脱困")
                            on_stuck(post_frame, wp)
                            unstucks += 1

                elif wp.action == "turn":
                    self.primitives.turn_camera(wp.dx_deg, wp.dy_deg)

                elif wp.action == "press_key":
                    self.primitives.press_key(wp.key or "space", count=wp.count)

                elif wp.action == "wait":
                    self.primitives.wait_and_observe(wp.seconds or 1.0)

                elif wp.action == "collect":
                    self.primitives.scan_and_collect_nearby(wp.seconds or 3.5)
                    if on_collect_point is not None:
                        on_collect_point(frame, wp)

                completed += 1
        finally:
            self.primitives.driver.release_all()

        return RouteReplayResult(
            route_name=route.name,
            waypoints_completed=completed,
            total_waypoints=len(route.waypoints),
            combats_triggered=combats,
            unstuck_calls=unstucks,
            oculus_alerts=oculus_alerts,
            stop_reason=stop_reason,
        )
