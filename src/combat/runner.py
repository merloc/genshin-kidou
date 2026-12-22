"""Interruptible local combat rotation executor (zero VLM tokens)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.combat.profile import CombatProfile, CombatStep, load_combat_profile
from src.control.primitives import ActionPrimitives
from src.control.win_input import WinInputDriver


@dataclass(frozen=True)
class CombatRunResult:
    profile_name: str
    elapsed_sec: float
    cycles_completed: int
    steps_executed: int
    stopped_early_reason: str = ""


class CombatRunner:
    """Executes configured 4-character combat rotations with full emergency-stop safety."""

    def __init__(
        self,
        driver: WinInputDriver,
        primitives: ActionPrimitives,
        profiles_dir: Path,
    ) -> None:
        self.driver = driver
        self.primitives = primitives
        self.profiles_dir = profiles_dir

    def load_profile(self, name_or_path: str) -> CombatProfile:
        return load_combat_profile(name_or_path, self.profiles_dir)

    def _hold_with_optional_spin(
        self,
        duration_sec: float,
        spin_deg: float,
        deadline: float,
        should_stop: Callable[[], bool] | None,
    ) -> None:
        dur = max(0.05, min(duration_sec, max(0.05, deadline - time.perf_counter())))
        if abs(spin_deg) < 1e-3:
            end_at = time.perf_counter() + dur
            while time.perf_counter() < end_at:
                self.driver.safety.check_or_raise()
                if should_stop is not None and should_stop():
                    return
                self.driver.safety.sleep(min(0.04, max(0.0, end_at - time.perf_counter())))
            return

        slice_sec = 0.05
        n_slices = max(1, int(math.ceil(dur / slice_sec)))
        step_deg = spin_deg / n_slices
        actual_sleep = dur / n_slices
        for _ in range(n_slices):
            self.driver.safety.check_or_raise()
            if should_stop is not None and should_stop():
                return
            self.primitives.turn_camera(step_deg, 0.0)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return
            self.driver.safety.sleep(min(actual_sleep, remaining))

    def _execute_step(
        self,
        step: CombatStep,
        deadline: float,
        should_stop: Callable[[], bool] | None,
    ) -> None:
        safety = self.driver.safety
        safety.check_or_raise()
        act = step.action

        if act == "switch":
            self.driver.press_key(str(step.target), hold_sec=0.05)
            safety.sleep(max(0.25, step.wait_after))
            return

        if act == "skill":
            self.driver.press_key("e", hold_sec=0.06)
            if step.wait_after > 0:
                safety.sleep(step.wait_after)
            return

        if act == "skill_hold":
            dur = step.duration if step.duration > 0 else 0.5
            self.driver.key_down("e")
            try:
                self._hold_with_optional_spin(dur, step.spin_deg, deadline, should_stop)
            finally:
                self.driver.key_up("e", bypass_stop_check=True)
            if step.wait_after > 0 and not safety.stop_event.is_set():
                safety.sleep(step.wait_after)
            return

        if act == "burst":
            self.driver.press_key("q", hold_sec=0.06)
            safety.sleep(max(0.35, step.wait_after))
            return

        if act == "attack":
            if step.duration > 0:
                end_at = min(deadline, time.perf_counter() + step.duration)
                while time.perf_counter() < end_at:
                    safety.check_or_raise()
                    if should_stop is not None and should_stop():
                        return
                    self.driver.mouse_down("left")
                    try:
                        safety.sleep(0.05)
                    finally:
                        self.driver.mouse_up("left", bypass_stop_check=True)
                    rem = end_at - time.perf_counter()
                    if rem > 0:
                        safety.sleep(min(0.15, rem))
            else:
                for i in range(max(1, step.count)):
                    safety.check_or_raise()
                    if should_stop is not None and should_stop():
                        return
                    self.driver.mouse_down("left")
                    try:
                        safety.sleep(0.05)
                    finally:
                        self.driver.mouse_up("left", bypass_stop_check=True)
                    if i < step.count - 1:
                        safety.sleep(0.16)
            if step.wait_after > 0 and not safety.stop_event.is_set():
                safety.sleep(step.wait_after)
            return

        if act == "charge":
            dur = step.duration if step.duration > 0 else 1.2
            self.driver.mouse_down("left")
            try:
                self._hold_with_optional_spin(dur, step.spin_deg, deadline, should_stop)
            finally:
                self.driver.mouse_up("left", bypass_stop_check=True)
            if step.wait_after > 0 and not safety.stop_event.is_set():
                safety.sleep(step.wait_after)
            return

        if act == "dash":
            self.driver.press_key("shift", hold_sec=0.06)
            if step.wait_after > 0:
                safety.sleep(step.wait_after)
            return

        if act == "jump":
            self.driver.press_key("space", hold_sec=0.06)
            if step.wait_after > 0:
                safety.sleep(step.wait_after)
            return

        if act == "wait":
            dur = max(0.0, min(step.duration, max(0.0, deadline - time.perf_counter())))
            if dur > 0:
                safety.sleep(dur)
            return

    def run_loop(
        self,
        profile_name: str,
        duration_sec: float = 12.0,
        should_stop: Callable[[], bool] | None = None,
    ) -> CombatRunResult:
        """Execute profile rotation repeatedly until duration_sec elapses or should_stop triggers."""
        profile = self.load_profile(profile_name)
        dur = max(0.2, float(duration_sec))
        t0 = time.perf_counter()
        deadline = t0 + dur

        cycles = 0
        steps_executed = 0
        stopped_reason = ""

        try:
            while True:
                self.driver.safety.check_or_raise()
                if should_stop is not None and should_stop():
                    stopped_reason = "should_stop"
                    break
                if time.perf_counter() >= deadline:
                    break

                completed_full_cycle = True
                for step in profile.rotation:
                    self.driver.safety.check_or_raise()
                    if should_stop is not None and should_stop():
                        stopped_reason = "should_stop"
                        completed_full_cycle = False
                        break
                    if time.perf_counter() >= deadline:
                        completed_full_cycle = False
                        break
                    self._execute_step(step, deadline=deadline, should_stop=should_stop)
                    steps_executed += 1

                if completed_full_cycle:
                    cycles += 1
                if stopped_reason:
                    break
        finally:
            self.driver.release_all()

        elapsed = time.perf_counter() - t0
        return CombatRunResult(
            profile_name=profile.name,
            elapsed_sec=elapsed,
            cycles_completed=cycles,
            steps_executed=steps_executed,
            stopped_early_reason=stopped_reason,
        )
