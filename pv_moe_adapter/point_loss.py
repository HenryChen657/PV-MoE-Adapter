"""Numerically explicit masked losses and the corrected MoE balance objective."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


LOSS_NAMES = {"mse", "mae", "huber", "blend"}


def masked_pointwise_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    kind: str,
    *,
    huber_delta: float = 1.0,
    blend_mae_weight: float = 0.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return masked element losses and the boolean mask; invalid NaNs are zeroed first."""
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction, target and mask must have identical shapes")
    if kind not in LOSS_NAMES:
        raise ValueError(f"unknown point loss {kind!r}; expected one of {sorted(LOSS_NAMES)}")
    if huber_delta <= 0:
        raise ValueError("huber_delta must be positive")
    if not 0.0 <= blend_mae_weight <= 1.0:
        raise ValueError("blend_mae_weight must be in [0,1]")

    valid = mask.to(dtype=torch.bool)
    if not torch.isfinite(prediction[valid]).all():
        raise FloatingPointError("prediction is nonfinite at a valid target")
    if not torch.isfinite(target[valid]).all():
        raise FloatingPointError("target is nonfinite at a valid mask position")

    safe_prediction = torch.where(valid, prediction, torch.zeros_like(prediction))
    safe_target = torch.where(valid, target, torch.zeros_like(target))
    error = safe_prediction - safe_target
    absolute = error.abs()
    if kind == "mse":
        values = error.square()
    elif kind == "mae":
        values = absolute
    elif kind == "huber":
        quadratic = 0.5 * error.square()
        linear = huber_delta * (absolute - 0.5 * huber_delta)
        values = torch.where(absolute <= huber_delta, quadratic, linear)
    else:
        values = blend_mae_weight * absolute + (1.0 - blend_mae_weight) * error.square()
    return torch.where(valid, values, torch.zeros_like(values)), valid


def group_balanced_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    row_to_group: torch.Tensor,
    num_groups: int,
    kind: str,
    *,
    huber_delta: float = 1.0,
    blend_mae_weight: float = 0.8,
    return_details: bool = False,
) -> torch.Tensor | None | tuple[torch.Tensor | None, dict[str, Any]]:
    """Average horizon per row, rows per group, then average valid groups equally."""
    if prediction.ndim != 2:
        raise ValueError("group-balanced loss expects [variable_rows,horizon] tensors")
    if row_to_group.ndim != 1 or row_to_group.shape[0] != prediction.shape[0]:
        raise ValueError("row_to_group must map every variable row")
    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    if row_to_group.numel() and (
        int(row_to_group.min().item()) < 0 or int(row_to_group.max().item()) >= num_groups
    ):
        raise ValueError("row_to_group contains an out-of-range group id")

    values, valid = masked_pointwise_loss(
        prediction,
        target,
        mask,
        kind,
        huber_delta=huber_delta,
        blend_mae_weight=blend_mae_weight,
    )
    horizon_counts = valid.sum(dim=1)
    valid_rows = horizon_counts > 0
    details = {
        "valid_groups": 0,
        "valid_rows": int(valid_rows.sum().item()),
        "effective_targets": int(valid.sum().item()),
    }
    if not bool(valid_rows.any().item()):
        return (None, details) if return_details else None

    per_row = values.sum(dim=1) / horizon_counts.clamp_min(1).to(values.dtype)
    group_ids = row_to_group.to(device=prediction.device, dtype=torch.long)
    group_sum = values.new_zeros((num_groups,)).index_add_(
        0, group_ids[valid_rows], per_row[valid_rows],
    )
    group_count = values.new_zeros((num_groups,)).index_add_(
        0, group_ids[valid_rows], torch.ones_like(per_row[valid_rows]),
    )
    valid_groups = group_count > 0
    loss = (group_sum[valid_groups] / group_count[valid_groups]).mean()
    details["valid_groups"] = int(valid_groups.sum().item())
    return (loss, details) if return_details else loss


def load_balance_loss(
    logits: torch.Tensor, *, top_k: int = 2
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Switch-style balance term with importance/load both shaped [experts]."""
    if logits.ndim != 3:
        raise ValueError("router logits must have shape [variable_rows,patches,experts]")
    rows, patches, experts = logits.shape
    if rows == 0 or patches == 0 or experts < 2 or not 1 <= top_k <= experts:
        raise ValueError("router logits must be nonempty and top_k within expert count")
    if not torch.isfinite(logits).all():
        raise FloatingPointError("router logits must be finite")

    probabilities = logits.float().softmax(dim=-1)
    top_ids = logits.topk(k=top_k, dim=-1).indices
    importance = probabilities.mean(dim=(0, 1))
    onehot = F.one_hot(top_ids, num_classes=experts).float()
    load = onehot.mean(dim=(0, 1, 2))
    balance = experts * (importance * load.detach()).sum() - 1.0
    return balance, importance, load
