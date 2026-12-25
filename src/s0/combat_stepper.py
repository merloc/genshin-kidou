"""Non-blocking, epoch-interruptible combat rotation stepper reusing v2 YAML profiles."""

from __future__ import annotations

import time
from pathlib import Path

from src.combat.profile import CombatProfile, load_combat_profile
from src.runtime.types import MotionIntent, WorldState


class CombatStepper:
    """Steps through a CombatProfile without blocking sleep; skips dead party slots."""

    def __init__(self, profiles_dir: Path, profile_name: str = "default") -> None:
        self.profiles_dir = profiles_dir
        self.profile_name = profile_name
        self._profile: CombatProfile | None = None
        self._step_idx = 0
        self._step_remaining_sec = 0.0
        self._attack_burst_remaining = 0.0
        self._active_epoch: int | None = None
        self._current_slot = 1
        self.cycles_completed = 0
        self.steps_started = 0
        self.skipped_dead_switches = 0

    def load_profile(self, profile_name: str) -> None:
        self.profile_name = profile_name
        self._profile = load_combat_profile(profile_name, self.profiles_dir)
        self.reset()

    def reset(self) -> None:
        self._step_idx = 0
        self._step_remaining_sec = 0.0
        self._attack_burst_remaining = 0.0
        self._active_epoch = None

    def _ensure_profile(self) -> CombatProfile:
        if self._profile is None:
            self._profile = load_combat_profile(self.profile_name, self.profiles_dir)
        return self._profile

    def step(
        self,
        dt_sec: float,
        world_state: WorldState,
        epoch_id: int,
        now_mono: float | None = None,
    ) -> MotionIntent | None:
        """Advance combat state machine by dt_sec and return a short-TTL MotionIntent or None."""
        now = time.monotonic() if now_mono is None else now_mono

        # Reset immediately if epoch bumped or safety stop condition encountered
        if self._active_epoch is not None and self._active_epoch != epoch_id:
            self.reset()
            return None
        self._active_epoch = epoch_id

        if world_state.revive_modal_open:
            self.reset()
            return MotionIntent(
                epoch_id=epoch_id,
                base_frame_ts=now,
                source="safety",
                ttl_sec=0.35,
                tap_keys=("esc",),
            )
        if world_state.party_dead_count >= 2:
            self.reset()
            return None

        profile = self._ensure_profile()
        if not profile.rotation:
            return None

        self._step_remaining_sec -= max(0.0, float(dt_sec))
        if self._step_remaining_sec > 0.0:
            return None

        if self._attack_burst_remaining > 0.0:
            step_dt = max(0.25, float(dt_sec))
            self._attack_burst_remaining = max(0.0, self._attack_burst_remaining - step_dt)
            self._step_remaining_sec = 0.25
            return MotionIntent(
                epoch_id=epoch_id,
                base_frame_ts=now,
                source="combat",
                ttl_sec=0.3,
                click_norm_xy=(500, 500),
                click_button="left",
            )

        alive = set(world_state.alive_party_slots) if world_state.alive_party_slots else {1, 2, 3, 4}
        attempts = 0
        while attempts < len(profile.rotation):
            attempts += 1
            step = profile.rotation[self._step_idx]
            self._step_idx = (self._step_idx + 1) % len(profile.rotation)
            if self._step_idx == 0:
                self.cycles_completed += 1

            if step.action == "switch":
                try:
                    slot = int(str(step.target).strip())
                except ValueError:
                    slot = 0
                if slot in (1, 2, 3, 4) and slot not in alive:
                    self.skipped_dead_switches += 1
                    continue
                if slot in (1, 2, 3, 4):
                    self._current_slot = slot
                self.steps_started += 1
                self._step_remaining_sec = max(0.25, float(step.wait_after))
                return MotionIntent(
                    epoch_id=epoch_id,
                    base_frame_ts=now,
                    source="combat",
                    ttl_sec=max(0.3, self._step_remaining_sec),
                    tap_keys=(str(slot),),
                )

            if step.action in ("skill", "skill_hold"):
                self.steps_started += 1
                dur = float(step.duration) if step.action == "skill_hold" and step.duration > 0 else 0.0
                self._step_remaining_sec = max(0.15, dur + float(step.wait_after))
                yaw_rate = (float(step.spin_deg) / dur) if dur > 0 and abs(step.spin_deg) > 1e-3 else 0.0
                return MotionIntent(
                    epoch_id=epoch_id,
                    base_frame_ts=now,
                    source="combat",
                    ttl_sec=max(0.3, self._step_remaining_sec),
                    yaw_rate_dps=yaw_rate,
                    tap_keys=("e",),
                )

            if step.action == "burst":
                self.steps_started += 1
                self._step_remaining_sec = max(0.35, float(step.wait_after))
                return MotionIntent(
                    epoch_id=epoch_id,
                    base_frame_ts=now,
                    source="combat",
                    ttl_sec=max(0.35, self._step_remaining_sec),
                    tap_keys=("q",),
                )

            if step.action in ("attack", "charge"):
                self.steps_started += 1
                dur = float(step.duration) if step.duration > 0 else max(0.25, 0.2 * max(1, step.count))
                yaw_rate = (float(step.spin_deg) / dur) if dur > 0 and abs(step.spin_deg) > 1e-3 else 0.0
                if step.action == "attack" and dur > 0.35:
                    self._attack_burst_remaining = max(0.0, dur - 0.25)
                    self._step_remaining_sec = 0.25
                    ttl = 0.3
                else:
                    self._step_remaining_sec = max(0.2, dur + float(step.wait_after))
                    ttl = max(0.3, self._step_remaining_sec)
                return MotionIntent(
                    epoch_id=epoch_id,
                    base_frame_ts=now,
                    source="combat",
                    ttl_sec=ttl,
                    yaw_rate_dps=yaw_rate,
                    click_norm_xy=(500, 500),
                    click_button="left",
                )

            if step.action == "dash":
                self.steps_started += 1
                self._step_remaining_sec = max(0.15, float(step.wait_after))
                return MotionIntent(
                    epoch_id=epoch_id,
                    base_frame_ts=now,
                    source="combat",
                    ttl_sec=0.35,
                    move_y=1.0,
                    sprint=True,
                )

            if step.action == "jump":
                self.steps_started += 1
                self._step_remaining_sec = max(0.15, float(step.wait_after))
                return MotionIntent(
                    epoch_id=epoch_id,
                    base_frame_ts=now,
                    source="combat",
                    ttl_sec=0.35,
                    jump=True,
                )

            if step.action == "wait":
                self._step_remaining_sec = max(0.05, float(step.duration))
                return None

        return None
