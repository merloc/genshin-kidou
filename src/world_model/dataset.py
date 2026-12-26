"""Dataset loader and discontinuity filter for 10Hz physics transition logs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.world_model.features import ACTION_DIM, STATE_DIM


@dataclass
class TransitionBatch:
    states: np.ndarray       # (N, STATE_DIM) float32
    actions: np.ndarray      # (N, ACTION_DIM) float32
    next_states: np.ndarray  # (N, STATE_DIM) float32
    mean: np.ndarray         # (STATE_DIM,) float32
    std: np.ndarray          # (STATE_DIM,) float32

    def __len__(self) -> int:
        return int(self.states.shape[0])


def load_transitions_jsonl(
    path: Path,
    max_state_jump: float = 5.0,
) -> TransitionBatch:
    """Load wm_transitions.jsonl, dropping NaNs and large teleport/loading discontinuities."""
    s_list: list[np.ndarray] = []
    a_list: list[np.ndarray] = []
    sn_list: list[np.ndarray] = []

    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                s_raw, a_raw, sn_raw = rec.get("s"), rec.get("a"), rec.get("s_next")
                if not (isinstance(s_raw, list) and isinstance(a_raw, list) and isinstance(sn_raw, list)):
                    continue
                if len(s_raw) != STATE_DIM or len(a_raw) != ACTION_DIM or len(sn_raw) != STATE_DIM:
                    continue
                s = np.asarray(s_raw, dtype=np.float32)
                a = np.asarray(a_raw, dtype=np.float32)
                sn = np.asarray(sn_raw, dtype=np.float32)
                if not (np.all(np.isfinite(s)) and np.all(np.isfinite(a)) and np.all(np.isfinite(sn))):
                    continue
                if float(np.linalg.norm(sn - s)) > max_state_jump:
                    continue
                s_list.append(s)
                a_list.append(a)
                sn_list.append(sn)

    if not s_list:
        empty_s = np.zeros((0, STATE_DIM), dtype=np.float32)
        empty_a = np.zeros((0, ACTION_DIM), dtype=np.float32)
        return TransitionBatch(
            states=empty_s,
            actions=empty_a,
            next_states=empty_s.copy(),
            mean=np.zeros(STATE_DIM, dtype=np.float32),
            std=np.ones(STATE_DIM, dtype=np.float32),
        )

    states = np.stack(s_list, axis=0)
    actions = np.stack(a_list, axis=0)
    next_states = np.stack(sn_list, axis=0)
    mean = states.mean(axis=0).astype(np.float32)
    std = np.maximum(states.std(axis=0), 1e-3).astype(np.float32)
    return TransitionBatch(
        states=states,
        actions=actions,
        next_states=next_states,
        mean=mean,
        std=std,
    )


def save_transitions_npz(batch: TransitionBatch, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        states=batch.states,
        actions=batch.actions,
        next_states=batch.next_states,
        mean=batch.mean,
        std=batch.std,
    )
    return out_path


def load_transitions_npz(path: Path) -> TransitionBatch:
    data = np.load(str(path))
    return TransitionBatch(
        states=data["states"].astype(np.float32),
        actions=data["actions"].astype(np.float32),
        next_states=data["next_states"].astype(np.float32),
        mean=data["mean"].astype(np.float32),
        std=data["std"].astype(np.float32),
    )
