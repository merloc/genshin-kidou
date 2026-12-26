"""Offline training script for the SuperMimic-inspired 5-model Ensemble WM + short-horizon BPTT policy."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from src.world_model.dataset import TransitionBatch, load_transitions_jsonl
from src.world_model.dynamics import (
    NumpyEnsemble,
    NumpyMLP,
    NumpyPolicy,
    build_torch_ensemble,
    build_torch_policy,
    save_numpy_checkpoint,
)


def _extract_mlp_from_sequential(seq_module: Any) -> NumpyMLP:
    import torch.nn as nn  # type: ignore

    ws: list[np.ndarray] = []
    bs: list[np.ndarray] = []
    for layer in seq_module:
        if isinstance(layer, nn.Linear):
            ws.append(layer.weight.detach().cpu().numpy().T.astype(np.float32))
            bs.append(layer.bias.detach().cpu().numpy().astype(np.float32))
    return NumpyMLP(ws, bs)


def export_numpy_checkpoint(
    ensemble_torch: Any,
    policy_torch: Any,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    out_path: Path,
) -> Path:
    """Convert trained PyTorch ensemble & policy into a zero-torch-dependency .npz artifact."""
    wm_models = [_extract_mlp_from_sequential(m.net) for m in ensemble_torch]
    pol_mlp = _extract_mlp_from_sequential(policy_torch.net)
    return save_numpy_checkpoint(
        out_path=out_path,
        ensemble=NumpyEnsemble(wm_models, state_mean, state_std),
        policy=NumpyPolicy(pol_mlp, state_mean, state_std),
    )


def train_world_model_ensemble(
    batch: TransitionBatch,
    n_models: int = 5,
    hidden_dim: int = 256,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Any:
    """Train K independent residual MLP dynamics models on normalized 10Hz real transitions."""
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    ensemble = build_torch_ensemble(n_models=n_models, hidden_dim=hidden_dim).to(device)
    mean_t = torch.from_numpy(batch.mean).to(device)
    std_t = torch.from_numpy(batch.std).to(device)
    s_all = torch.from_numpy(batch.states).to(device)
    a_all = torch.from_numpy(batch.actions).to(device)
    ds_all = torch.from_numpy(batch.next_states - batch.states).to(device)

    n = len(batch)
    if n == 0:
        raise ValueError("Cannot train world model on empty TransitionBatch")

    for model in ensemble:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(max(1, epochs)):
            perm = torch.randperm(n, device=device)
            for start in range(0, n, max(1, batch_size)):
                idx = perm[start : start + batch_size]
                s_norm = (s_all[idx] - mean_t) / std_t
                inp = torch.cat([s_norm, a_all[idx]], dim=-1)
                pred_ds = model(inp)
                loss = F.mse_loss(pred_ds, ds_all[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
    return ensemble


def train_policy_bptt(
    ensemble: Any,
    batch: TransitionBatch,
    horizon: int = 12,
    steps: int = 200,
    batch_size: int = 128,
    lr: float = 3e-4,
    gamma: float = 0.95,
    lambda_unc: float = 0.5,
    device: str = "cpu",
) -> Any:
    """Optimize local motion policy via short-horizon BPTT through the frozen WM ensemble."""
    import torch  # type: ignore

    for p in ensemble.parameters():
        p.requires_grad_(False)
    policy = build_torch_policy().to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    mean_t = torch.from_numpy(batch.mean).to(device)
    std_t = torch.from_numpy(batch.std).to(device)
    s_all = torch.from_numpy(batch.states).to(device)
    n = len(batch)
    if n == 0:
        raise ValueError("Cannot optimize policy on empty TransitionBatch")

    for _ in range(max(1, steps)):
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        s = s_all[idx]
        prev_a = None
        total_reward = torch.zeros(s.shape[0], device=device)
        discount = 1.0

        for _h in range(max(1, horizon)):
            s_norm = (s - mean_t) / std_t
            a = policy(s_norm)
            inp = torch.cat([s_norm, a], dim=-1)
            preds = torch.stack([s + m(inp) for m in ensemble], dim=0)
            s_next = preds.mean(dim=0)
            unc = preds.var(dim=0).mean(dim=-1)

            # Differentiable reward matching Section 4.3 of TEYVAT_SPECIALIZATION_PLAN.md
            d_progress = s[:, 0] - s_next[:, 0]
            c_safe = torch.clamp(s_next[:, 7] - 0.36, max=0.0)
            # Encourage glide when target is below (idx 5) and cliff is open (idx 9 low), penalize when above (idx 3)
            r_glide = s[:, 5] * a[:, 5] - s[:, 3] * a[:, 5]
            a_smooth = (
                torch.sum((a - prev_a) ** 2, dim=-1) if prev_a is not None else torch.zeros_like(unc)
            )
            step_r = d_progress + 0.8 * c_safe + 0.3 * r_glide - 0.05 * a_smooth - lambda_unc * unc
            total_reward = total_reward + discount * step_r
            discount *= gamma
            s = s_next
            prev_a = a

        loss = -total_reward.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    return policy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train SuperMimic WM ensemble + BPTT policy")
    parser.add_argument("--data", required=True, help="Path to wm_transitions.jsonl")
    parser.add_argument("--out", default="assets/models/wm_policy.npz", help="Output NumPy checkpoint path")
    parser.add_argument("--models", type=int, default=5)
    parser.add_argument("--wm-epochs", type=int, default=30)
    parser.add_argument("--bptt-steps", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--device", default="cuda" )
    args = parser.parse_args(argv)

    import torch  # type: ignore

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    batch = load_transitions_jsonl(Path(args.data))
    print(f"Loaded {len(batch)} clean transitions from {args.data} (device={device})")
    wm = train_world_model_ensemble(batch, n_models=args.models, epochs=args.wm_epochs, device=device)
    pol = train_policy_bptt(wm, batch, horizon=args.horizon, steps=args.bptt_steps, device=device)
    out = export_numpy_checkpoint(wm, pol, batch.mean, batch.std, Path(args.out))
    print(f"Exported pure-NumPy checkpoint to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
