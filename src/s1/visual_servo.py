"""VisualServo translating active Subgoal + WorldState into continuous MotionIntent."""

from __future__ import annotations

from dataclasses import replace
import time
from typing import Any

from src.nav.minimap import shortest_angle_diff
from src.runtime.types import DetectionBox, MotionIntent, Subgoal, WorldState
from src.s0.combat_stepper import CombatStepper
from src.s1.depth import choose_avoidance_side, is_cliff_ahead
from src.s1.ocr import DEFAULT_GENSHIN_LEXICON, PickupOCR

_IGNORED_INTERACT_ITEMS: frozenset[str] = frozenset({"F", "调查", "七天神像", "山脊守望", "冒险之证"})


def _has_valid_loot_item(items: tuple[str, ...]) -> bool:
    for it in items:
        s = it.strip()
        if not s or s in _IGNORED_INTERACT_ITEMS:
            continue
        if len(s) < 2 and s not in DEFAULT_GENSHIN_LEXICON:
            continue
        return True
    return False


class VisualServo:
    """Closed-loop S1 policy combining heading control, 4-sector cliff avoidance, and OCR pickup."""

    def __init__(
        self,
        combat_stepper: CombatStepper,
        ocr: PickupOCR | None = None,
        grounder: Any | None = None,
        cliff_threshold: float = 0.28,
        obstacle_threshold: float = 0.36,
        wm_policy: Any | None = None,
    ) -> None:
        self.combat_stepper = combat_stepper
        self.ocr = ocr or PickupOCR(enabled=False)
        self.grounder = grounder
        self.cliff_threshold = float(cliff_threshold)
        self.obstacle_threshold = float(obstacle_threshold)
        self.wm_policy = wm_policy
        self._last_approach_ts: float = -1e9
        self._close_without_prompt_count: int = 0
        self._nav_stuck_ticks: int = 0
        self._loot_tick: int = 0
        self._last_valid_heading_deg: float | None = None
        self._last_valid_heading_ts: float = -1e9
        self._glide_token: tuple[int, float] | None = None
        self._glide_launch_ts: float | None = None
        self._glide_space_attempts: int = 0
        self._glide_last_space_ts: float = -1e9
        self._airborne_fall_ticks: int = 0
        self._last_passive_glide_ts: float = -1e9

    def _find_target_box(self, state: WorldState, target: str) -> DetectionBox | None:
        if not state.detections:
            return None
        t = target.strip().lower()
        exact = [b for b in state.detections if t and t in b.label.lower()]
        pool = exact if exact else list(state.detections)
        return max(pool, key=lambda b: b.conf * max(1, b.area_norm))

    def compute_intent(
        self,
        subgoal: Subgoal | None,
        state: WorldState,
        frame_bgr: Any | None = None,
        dt_sec: float = 0.08,
        now_mono: float | None = None,
    ) -> tuple[MotionIntent | None, list[str]]:
        """Return (MotionIntent | None, flywheel_event_triggers)."""
        now = time.monotonic() if now_mono is None else now_mono
        triggers: list[str] = []

        # Safety first: dismiss revive modal immediately.
        if state.revive_modal_open:
            triggers.append("STUCK_OR_FALL")
            return (
                MotionIntent(
                    epoch_id=state.epoch_id,
                    base_frame_ts=now,
                    source="safety",
                    ttl_sec=0.35,
                    tap_keys=("esc",),
                ),
                triggers,
            )

        if state.in_loading:
            return None, triggers

        if state.low_conf_detections:
            triggers.append("LOW_CONF_DET")
        if state.stuck_score >= 0.85 or state.gliding:
            triggers.append("STUCK_OR_FALL")

        if subgoal is None or subgoal.op in ("NOOP", "WAIT", "DONE", "ASK_BGI"):
            return None, triggers

        op = subgoal.op.upper()

        # Passive anti-fall spinal reflex outside GLIDE / COMBAT / UI_CLICK.
        if (
            op not in ("GLIDE", "COMBAT", "UI_CLICK")
            and state.depth_sectors is not None
            and state.depth_sectors[3] < 0.12
            and state.depth_sectors[1] > 0.65
            and not state.gliding
        ):
            self._airborne_fall_ticks += 1
            if self._airborne_fall_ticks >= 2 and (now - self._last_passive_glide_ts) >= 0.6:
                self._airborne_fall_ticks = 0
                self._last_passive_glide_ts = now
                triggers.append("STUCK_OR_FALL")
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="safety",
                        ttl_sec=0.45,
                        move_y=0.4,
                        tap_keys=("space",),
                    ),
                    triggers,
                )
        else:
            self._airborne_fall_ticks = 0

        if op == "GLIDE":
            g_token = (subgoal.epoch_id, subgoal.created_ts)
            if g_token != self._glide_token:
                self._glide_token = g_token
                self._glide_launch_ts = None
                self._glide_space_attempts = 0
                self._glide_last_space_ts = -1e9

            if state.heading_deg is not None:
                self._last_valid_heading_deg = float(state.heading_deg)
                self._last_valid_heading_ts = now
            heading = (
                float(state.heading_deg)
                if state.heading_deg is not None
                else (
                    self._last_valid_heading_deg
                    if self._last_valid_heading_deg is not None and (now - self._last_valid_heading_ts) <= 0.6
                    else None
                )
            )
            target_bearing = subgoal.args.get("bearing")
            if target_bearing is None:
                target_bearing = state.marker_angle_deg
            yaw_rate = 0.0
            err = 0.0
            if target_bearing is not None and heading is not None:
                err = shortest_angle_diff(heading, float(target_bearing))
                if abs(err) > 5.0:
                    yaw_rate = max(-150.0, min(150.0, err * 2.2))

            # Phase 1: Align heading before stepping off cliff
            if self._glide_launch_ts is None and target_bearing is not None and heading is not None and abs(err) > 12.0:
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="s1",
                        ttl_sec=0.4,
                        move_y=0.25,
                        sprint=False,
                        yaw_rate_dps=yaw_rate,
                    ),
                    triggers,
                )

            # Phase 2: Intentionally lift cliff brake, sprint forward, and jump off
            if self._glide_launch_ts is None:
                self._glide_launch_ts = now
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="s1",
                        ttl_sec=0.45,
                        move_y=1.0,
                        sprint=True,
                        jump=True,
                        yaw_rate_dps=yaw_rate,
                    ),
                    triggers,
                )

            elapsed = now - self._glide_launch_ts

            # Phase 5: Safe landing protection (low stamina cancel or near-ground plunge attack)
            if state.stamina_low:
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="safety",
                        ttl_sec=0.4,
                        move_y=0.5,
                        tap_keys=("x",),
                    ),
                    triggers,
                )
            if elapsed >= 0.8 and state.depth_sectors is not None and state.depth_sectors[3] >= 0.78:
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="combat",
                        ttl_sec=0.35,
                        move_y=0.0,
                        click_norm_xy=(500, 500),
                        click_button="left",
                    ),
                    triggers,
                )

            # Phase 3: Auto-deploy glider 0.25..1.1s after launch with up to 3 retries
            taps: tuple[str, ...] = ()
            if (
                0.25 <= elapsed <= 1.1
                and not state.gliding
                and self._glide_space_attempts < 3
                and (now - self._glide_last_space_ts) >= 0.25
            ):
                taps = ("space",)
                self._glide_space_attempts += 1
                self._glide_last_space_ts = now

            # Phase 4: Hold forward + closed-loop heading in mid-air
            return (
                MotionIntent(
                    epoch_id=state.epoch_id,
                    base_frame_ts=now,
                    source="s1",
                    ttl_sec=0.45,
                    move_y=1.0,
                    sprint=False,
                    yaw_rate_dps=yaw_rate,
                    tap_keys=taps,
                ),
                triggers,
            )

        if op == "COMBAT":
            if state.party_dead_count >= 2:
                triggers.append("STUCK_OR_FALL")
                return None, triggers
            intent = self.combat_stepper.step(
                dt_sec=dt_sec, world_state=state, epoch_id=state.epoch_id, now_mono=now
            )
            lock_yaw = 0.0
            lock_move_y = 0.0
            if state.enemy_hp_x_norm is not None:
                dx_norm = state.enemy_hp_x_norm - 500
                if abs(dx_norm) > 65:
                    lock_yaw = max(-135.0, min(135.0, dx_norm * 0.35))
                lock_move_y = 0.35
            elif state.detections:
                enemy_boxes = [
                    b
                    for b in state.detections
                    if any(k in b.label.lower() for k in ("enemy", "monster", "abyss", "hilichurl", "slime"))
                ]
                if enemy_boxes:
                    best = max(enemy_boxes, key=lambda b: b.conf * max(1, b.area_norm))
                    dx_norm = best.center_norm[0] - 500
                    if abs(dx_norm) > 65:
                        lock_yaw = max(-135.0, min(135.0, dx_norm * 0.35))
                    lock_move_y = 0.55
            elif state.marker_angle_deg is not None and state.heading_deg is not None:
                err = shortest_angle_diff(state.heading_deg, float(state.marker_angle_deg))
                if abs(err) > 12.0:
                    lock_yaw = max(-120.0, min(120.0, err * 1.8))
                lock_move_y = 0.65

            if intent is not None:
                if abs(lock_yaw) > 1e-3 or (lock_move_y > 0.0 and intent.move_y < lock_move_y):
                    yaw_final = lock_yaw if abs(lock_yaw) > abs(intent.yaw_rate_dps) else intent.yaw_rate_dps
                    mv_final = (
                        max(intent.move_y, lock_move_y)
                        if (intent.click_norm_xy is not None or intent.tap_keys in (("e",), ()))
                        else intent.move_y
                    )
                    intent = replace(intent, yaw_rate_dps=yaw_final, move_y=mv_final)
                return intent, triggers
            if abs(lock_yaw) > 1e-3 or lock_move_y > 0.0:
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="combat",
                        ttl_sec=0.35,
                        move_y=lock_move_y,
                        yaw_rate_dps=lock_yaw,
                    ),
                    triggers,
                )
            return None, triggers

        if op == "LOOT":
            self._loot_tick += 1
            if _has_valid_loot_item(state.interact_items):
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="s1",
                        ttl_sec=0.35,
                        move_y=0.0,
                        tap_keys=("f",),
                    ),
                    triggers,
                )
            taps = ("f",) if (self._loot_tick % 2 == 1) else ()
            return (
                MotionIntent(
                    epoch_id=state.epoch_id,
                    base_frame_ts=now,
                    source="s1",
                    ttl_sec=0.4,
                    move_y=0.45,
                    sprint=False,
                    yaw_rate_dps=65.0,
                    tap_keys=taps,
                ),
                triggers,
            )

        if op == "KEY":
            key = str(subgoal.args.get("key", "")).strip().lower()
            if not key:
                return None, triggers
            return (
                MotionIntent(
                    epoch_id=state.epoch_id,
                    base_frame_ts=now,
                    source="s2",
                    ttl_sec=0.45,
                    tap_keys=(key,),
                ),
                triggers,
            )

        if op == "UI_CLICK":
            xy: tuple[int, int] | None = None
            if "x" in subgoal.args and "y" in subgoal.args:
                xy = (int(subgoal.args["x"]), int(subgoal.args["y"]))
            elif self.grounder is not None and frame_bgr is not None:
                desc = str(subgoal.args.get("target", "")).strip()
                xy = self.grounder.ground(frame_bgr, desc)
            if xy is None:
                return None, triggers
            return (
                MotionIntent(
                    epoch_id=state.epoch_id,
                    base_frame_ts=now,
                    source="s2",
                    ttl_sec=0.5,
                    click_norm_xy=xy,
                    click_button=str(subgoal.args.get("button", "left")),  # type: ignore[arg-type]
                ),
                triggers,
            )

        if op == "STEER":
            dx = float(subgoal.args.get("dx", 0.0))
            dy = float(subgoal.args.get("dy", 0.0))
            dur = max(0.15, float(subgoal.args.get("dur", 0.5)))
            return (
                MotionIntent(
                    epoch_id=state.epoch_id,
                    base_frame_ts=now,
                    source="s2",
                    ttl_sec=dur,
                    yaw_rate_dps=max(-180.0, min(180.0, dx / dur)),
                    pitch_rate_dps=max(-90.0, min(90.0, dy / dur)),
                ),
                triggers,
            )

        if op == "NAV":
            # Hard cliff brake + turn away when bottom_cliff drops below safe threshold
            if is_cliff_ahead(state.depth_sectors, self.cliff_threshold):
                triggers.append("STUCK_OR_FALL")
                side = choose_avoidance_side(
                    state.depth_sectors, str(subgoal.args.get("bias", ""))
                )
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="safety",
                        ttl_sec=0.45,
                        move_y=0.0,
                        move_x=side * 0.6,
                        yaw_rate_dps=side * 85.0,
                    ),
                    triggers,
                )

            # Optional SuperMimic-style local world-model policy with OOD variance fallback
            if self.wm_policy is not None:
                wm_intent = self.wm_policy.predict(state, subgoal, now_mono=now)
                if wm_intent is not None:
                    return wm_intent, triggers
                triggers.append("WM_OOD")

            yaw_rate = 0.0
            move_y = 1.0
            sprint = bool(subgoal.args.get("sprint", True))
            if state.heading_deg is not None:
                self._last_valid_heading_deg = float(state.heading_deg)
                self._last_valid_heading_ts = now
            heading = (
                float(state.heading_deg)
                if state.heading_deg is not None
                else (
                    self._last_valid_heading_deg
                    if self._last_valid_heading_deg is not None and (now - self._last_valid_heading_ts) <= 0.6
                    else None
                )
            )
            target_bearing = subgoal.args.get("bearing")
            if target_bearing is None:
                target_bearing = state.marker_angle_deg
            if target_bearing is not None and heading is not None:
                err = shortest_angle_diff(heading, float(target_bearing))
                if abs(err) > 45.0:
                    # Turn quickly with gentle forward jog so body arrow stays locked to rotating camera.
                    yaw_rate = max(-160.0, min(160.0, err * 2.6))
                    move_y = 0.30
                    sprint = False
                elif abs(err) > 6.0:
                    yaw_rate = max(-140.0, min(140.0, err * 2.2))

            move_x = 0.0
            jump = False
            bias = str(subgoal.args.get("bias", "")).strip().lower()
            if (
                state.depth_sectors is not None
                and state.depth_sectors[1] < self.obstacle_threshold
            ):
                side = choose_avoidance_side(state.depth_sectors, bias)
                move_x = side * 0.85
                yaw_rate = side * 65.0
                if state.stuck_score >= 0.7:
                    jump = True
            elif bias == "left":
                move_x = -0.35
            elif bias == "right":
                move_x = 0.35

            # Escape prolonged stall or accidental wall climb while navigating.
            if state.stuck_score >= 0.80 or state.gliding:
                self._nav_stuck_ticks += 1
                if self._nav_stuck_ticks >= 4:
                    self._nav_stuck_ticks = 0
                    side = choose_avoidance_side(
                        state.depth_sectors, str(subgoal.args.get("bias", ""))
                    )
                    taps = ("x",) if state.gliding else ()
                    return (
                        MotionIntent(
                            epoch_id=state.epoch_id,
                            base_frame_ts=now,
                            source="s1",
                            ttl_sec=0.5,
                            move_x=side * 0.7,
                            move_y=0.6 if not state.gliding else -0.4,
                            jump=not state.gliding,
                            yaw_rate_dps=side * 95.0,
                            tap_keys=taps,
                        ),
                        triggers,
                    )
            else:
                self._nav_stuck_ticks = 0

            nav_taps = ("f",) if _has_valid_loot_item(state.interact_items) else ()
            return (
                MotionIntent(
                    epoch_id=state.epoch_id,
                    base_frame_ts=now,
                    source="s1",
                    ttl_sec=0.45,
                    move_x=move_x,
                    move_y=move_y,
                    sprint=sprint,
                    jump=jump,
                    yaw_rate_dps=yaw_rate,
                    tap_keys=nav_taps,
                ),
                triggers,
            )

        if op == "APPROACH":
            target = str(subgoal.args.get("target", "")).strip()
            matched_item = self.ocr.match_target(state.interact_items, target)
            if matched_item is not None:
                self._close_without_prompt_count = 0
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="s1",
                        ttl_sec=0.35,
                        move_y=0.0,
                        tap_keys=("f",),
                    ),
                    triggers,
                )

            if is_cliff_ahead(state.depth_sectors, self.cliff_threshold):
                triggers.append("STUCK_OR_FALL")
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="safety",
                        ttl_sec=0.4,
                        move_y=0.0,
                        yaw_rate_dps=-70.0,
                    ),
                    triggers,
                )

            box = self._find_target_box(state, target)
            if box is None:
                # Target not visible; gently yaw to scan without blind F spam
                return (
                    MotionIntent(
                        epoch_id=state.epoch_id,
                        base_frame_ts=now,
                        source="s1",
                        ttl_sec=0.4,
                        yaw_rate_dps=42.0,
                    ),
                    triggers,
                )

            cx, cy = box.center_norm
            yaw_rate = max(-110.0, min(110.0, (cx - 500) * 0.25))
            # Close enough (large box or near bottom) but no OCR F prompt -> log PICKUP_MISS flywheel event
            if (box.area_norm >= 18000 or cy >= 660) and matched_item is None:
                self._close_without_prompt_count += 1
                if self._close_without_prompt_count >= 3:
                    triggers.append("PICKUP_MISS")
                    self._close_without_prompt_count = 0
            else:
                self._close_without_prompt_count = 0

            return (
                MotionIntent(
                    epoch_id=state.epoch_id,
                    base_frame_ts=now,
                    source="s1",
                    ttl_sec=0.4,
                    move_y=0.9 if abs(cx - 500) < 220 else 0.4,
                    sprint=False,
                    yaw_rate_dps=yaw_rate,
                ),
                triggers,
            )

        return None, triggers
