"""Online pure-NumPy WorldModelPolicy with Ensemble variance OOD fallback to VisualServo."""

from __future__ import annotations

import time
from pathlib import Path

from src.runtime.types import MotionIntent, Subgoal, WorldState
from src.world_model.dynamics import NumpyEnsemble, NumpyPolicy, load_numpy_checkpoint
from src.world_model.features import decode_action_to_intent, encode_world_state


class WorldModelPolicy:
    """Sub-millisecond S1 local motion policy gated by Ensemble uncertainty variance."""

    def __init__(
        self,
        ensemble: NumpyEnsemble,
        policy: NumpyPolicy,
        max_uncertainty: float = 0.08,
        max_yaw_dps: float = 180.0,
    ) -> None:
        self.ensemble = ensemble
        self.policy = policy
        self.max_uncertainty = float(max_uncertainty)
        self.max_yaw_dps = float(max_yaw_dps)
        self._prev_yaw_rate: float = 0.0
        self._prev_center_depth: float | None = None
        self.last_uncertainty: float = 0.0

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        max_uncertainty: float = 0.08,
        max_yaw_dps: float = 180.0,
    ) -> "WorldModelPolicy":
        ensemble, policy = load_numpy_checkpoint(Path(path))
        return cls(
            ensemble=ensemble,
            policy=policy,
            max_uncertainty=max_uncertainty,
            max_yaw_dps=max_yaw_dps,
        )

    def predict(
        self,
        state: WorldState,
        subgoal: Subgoal | None = None,
        now_mono: float | None = None,
    ) -> MotionIntent | None:
        """Return MotionIntent when confident, or None when OOD (caller falls back to heuristic)."""
        now = time.monotonic() if now_mono is None else now_mono
        bias_hint = 0.0
        if subgoal is not None:
            bias = str(subgoal.args.get("bias", "")).strip().lower()
            if bias == "left":
                bias_hint = -1.0
            elif bias == "right":
                bias_hint = 1.0

        s_vec = encode_world_state(
            state,
            prev_yaw_rate=self._prev_yaw_rate,
            bias_hint=bias_hint,
            prev_center_depth=self._prev_center_depth,
            max_yaw_dps=self.max_yaw_dps,
        )
        action = self.policy.act(s_vec)
        _pred_next, unc = self.ensemble.predict_mean_and_var(s_vec, action)
        self.last_uncertainty = unc
        if state.depth_sectors is not None and len(state.depth_sectors) >= 2:
            self._prev_center_depth = float(state.depth_sectors[1])

        if unc > self.max_uncertainty:
            return None

        intent = decode_action_to_intent(
            action,
            epoch_id=state.epoch_id,
            now_mono=now,
            max_yaw_dps=self.max_yaw_dps,
        )
        self._prev_yaw_rate = intent.yaw_rate_dps
        return intent
