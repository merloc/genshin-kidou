"""Pure-NumPy runtime evaluator (<1ms, zero PyTorch dependency) + lazy-torch training builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.world_model.features import ACTION_DIM, STATE_DIM


def _silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-x_clip))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class NumpyMLP:
    """Simple dense MLP evaluated purely in NumPy for sub-millisecond online inference."""

    def __init__(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        if len(weights) != len(biases) or not weights:
            raise ValueError("weights and biases must be non-empty and same length")
        self.weights = [np.asarray(w, dtype=np.float32) for w in weights]
        self.biases = [np.asarray(b, dtype=np.float32) for b in biases]

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float32)
        last_idx = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < last_idx:
                h = _silu(h)
        return h


class NumpyEnsemble:
    """K residual dynamics MLPs s_{t+1} = s_t + f_k(norm(s_t), a_t) with variance estimation."""

    def __init__(
        self,
        models: list[NumpyMLP],
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        if not models:
            raise ValueError("NumpyEnsemble requires at least one model")
        self.models = models
        self.state_mean = (
            np.asarray(state_mean, dtype=np.float32)
            if state_mean is not None
            else np.zeros(STATE_DIM, dtype=np.float32)
        )
        self.state_std = (
            np.maximum(np.asarray(state_std, dtype=np.float32), 1e-3)
            if state_std is not None
            else np.ones(STATE_DIM, dtype=np.float32)
        )

    def predict_mean_and_var(self, state: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, float]:
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        s_norm = (s - self.state_mean) / self.state_std
        inp = np.concatenate([s_norm, a], axis=0)
        preds = np.stack([s + m.forward(inp) for m in self.models], axis=0)
        mean_pred = preds.mean(axis=0).astype(np.float32)
        var_scalar = float(preds.var(axis=0).mean())
        return mean_pred, var_scalar


class NumpyPolicy:
    """Lightweight continuous policy pi(norm(s)) -> 6-dim action vector."""

    def __init__(
        self,
        mlp: NumpyMLP,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        self.mlp = mlp
        self.state_mean = (
            np.asarray(state_mean, dtype=np.float32)
            if state_mean is not None
            else np.zeros(STATE_DIM, dtype=np.float32)
        )
        self.state_std = (
            np.maximum(np.asarray(state_std, dtype=np.float32), 1e-3)
            if state_std is not None
            else np.ones(STATE_DIM, dtype=np.float32)
        )

    def act(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        s_norm = (s - self.state_mean) / self.state_std
        raw = self.mlp.forward(s_norm)
        out = np.empty(ACTION_DIM, dtype=np.float32)
        out[0:3] = np.tanh(raw[0:3])
        out[3:6] = _sigmoid(raw[3:6])
        return out


def save_numpy_checkpoint(
    out_path: Path,
    ensemble: NumpyEnsemble,
    policy: NumpyPolicy,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "n_models": np.array([len(ensemble.models)], dtype=np.int32),
        "n_wm_layers": np.array([len(ensemble.models[0].weights)], dtype=np.int32),
        "n_pol_layers": np.array([len(policy.mlp.weights)], dtype=np.int32),
        "state_mean": ensemble.state_mean.astype(np.float32),
        "state_std": ensemble.state_std.astype(np.float32),
    }
    for k, m in enumerate(ensemble.models):
        for i, (w, b) in enumerate(zip(m.weights, m.biases)):
            arrays[f"wm_{k}_w_{i}"] = w.astype(np.float32)
            arrays[f"wm_{k}_b_{i}"] = b.astype(np.float32)
    for i, (w, b) in enumerate(zip(policy.mlp.weights, policy.mlp.biases)):
        arrays[f"pol_w_{i}"] = w.astype(np.float32)
        arrays[f"pol_b_{i}"] = b.astype(np.float32)
    np.savez_compressed(str(out_path), **arrays)
    return out_path


def load_numpy_checkpoint(path: Path) -> tuple[NumpyEnsemble, NumpyPolicy]:
    data = np.load(str(path))
    n_models = int(data["n_models"][0])
    n_wm_layers = int(data["n_wm_layers"][0])
    n_pol_layers = int(data["n_pol_layers"][0])
    mean = data["state_mean"].astype(np.float32)
    std = data["state_std"].astype(np.float32)

    models: list[NumpyMLP] = []
    for k in range(n_models):
        ws = [data[f"wm_{k}_w_{i}"] for i in range(n_wm_layers)]
        bs = [data[f"wm_{k}_b_{i}"] for i in range(n_wm_layers)]
        models.append(NumpyMLP(ws, bs))
    p_ws = [data[f"pol_w_{i}"] for i in range(n_pol_layers)]
    p_bs = [data[f"pol_b_{i}"] for i in range(n_pol_layers)]
    return NumpyEnsemble(models, mean, std), NumpyPolicy(NumpyMLP(p_ws, p_bs), mean, std)


def build_torch_ensemble(
    n_models: int = 5,
    state_dim: int = STATE_DIM,
    action_dim: int = ACTION_DIM,
    hidden_dim: int = 256,
) -> Any:
    """Lazily build PyTorch residual MLP ensemble for offline 4070 Ti training."""
    import torch.nn as nn  # type: ignore

    class _DynamicsNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, state_dim),
            )

        def forward(self, x: Any) -> Any:
            return self.net(x)

    return nn.ModuleList([_DynamicsNet() for _ in range(n_models)])


def build_torch_policy(
    state_dim: int = STATE_DIM,
    action_dim: int = ACTION_DIM,
    hidden_dim: int = 128,
) -> Any:
    """Lazily build PyTorch continuous local motion policy for offline BPTT training."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    class _PolicyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, action_dim),
            )

        def forward(self, s_norm: Any) -> Any:
            raw = self.net(s_norm)
            return torch.cat([torch.tanh(raw[..., :3]), torch.sigmoid(raw[..., 3:])], dim=-1)

    return _PolicyNet()
