"""Reliability-aware, leave-one-out, same-group peer aggregation."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def safe_sqrt_variance(variance: torch.Tensor) -> torch.Tensor:
    """Population std with an explicit zero subgradient at zero variance.

    Guard the sqrt input itself: masking sqrt(0) only after evaluation leaves
    an infinite derivative that can poison an otherwise zero gradient.
    """
    if not torch.isfinite(variance).all().item():
        raise FloatingPointError("peer variance contains a nonfinite value")
    positive = variance > 0
    safe_input = torch.where(positive, variance, torch.ones_like(variance))
    return torch.where(positive, safe_input.sqrt(), torch.zeros_like(variance))


def reliability_from_q(q: torch.Tensor) -> torch.Tensor:
    """r=.1+.9*valid64*exp(-trailing_gap/64), where Q stores gap/256."""
    if q.ndim != 2 or q.shape[-1] != 6:
        raise ValueError("Q must have shape [variable_rows, 6]")
    if not torch.isfinite(q).all().item() or ((q < 0) | (q > 1)).any().item():
        raise ValueError("Q values must be finite and within [0,1]")
    trailing_steps = q[:, 3] * 256.0
    return 0.1 + 0.9 * q[:, 1] * torch.exp(-trailing_steps / 64.0)


class PeerGuidedAggregator(nn.Module):
    """Learn query-key peer weights for each group and future patch.

    Rows can interact only inside their group. The target row is always removed
    before normalization. A zero strength and all-one reliability produce the
    original uniform leave-one-out mean and population standard deviation.
    """

    def __init__(self, width: int, key_dim: int = 32, *, stable_accumulation: bool = True):
        super().__init__()
        if width <= 0 or key_dim <= 0:
            raise ValueError("width and key_dim must be positive")
        self.width = int(width)
        self.key_dim = int(key_dim)
        self.stable_accumulation = bool(stable_accumulation)
        self.query_projection = nn.Linear(width, key_dim)
        self.key_projection = nn.Linear(width, key_dim)
        self.strength = nn.Parameter(torch.zeros(()))

    def forward(self, late: torch.Tensor, group_ids: torch.Tensor, reliability: torch.Tensor):
        if late.ndim != 3 or late.shape[-1] != self.width:
            raise ValueError("late states must have shape [rows, patches, width]")
        if late.shape[0] == 0:
            raise ValueError("peer aggregation requires at least one row")
        if group_ids.ndim != 1 or group_ids.shape[0] != late.shape[0]:
            raise ValueError("group_ids must contain one id per row")
        if reliability.ndim != 1 or reliability.shape[0] != late.shape[0]:
            raise ValueError("reliability must contain one value per row")
        if not torch.isfinite(late).all().item():
            raise FloatingPointError("late states contain a nonfinite value")
        reliability = reliability.to(device=late.device, dtype=late.dtype)
        if not torch.isfinite(reliability).all().item() or (reliability <= 0).any().item():
            raise ValueError("reliability values must be finite and positive")

        groups = group_ids.to(device=late.device, dtype=torch.long)
        rows, patches, _ = late.shape
        q = F.normalize(
            self.query_projection(F.layer_norm(late, (self.width,), eps=1e-5)),
            p=2, dim=-1, eps=1e-6,
        )
        k = F.normalize(
            self.key_projection(F.layer_norm(late, (self.width,), eps=1e-5)),
            p=2, dim=-1, eps=1e-6,
        )
        weights = late.new_zeros((rows, rows, patches))
        peer_mean = late.new_zeros((rows, patches, self.width))
        peer_std = late.new_zeros((rows, patches, self.width))
        peer_count = torch.zeros(rows, dtype=torch.long, device=late.device)
        has_peer = torch.zeros(rows, dtype=torch.bool, device=late.device)

        for group in torch.unique(groups, sorted=True):
            indices = torch.nonzero(groups == group, as_tuple=False).flatten()
            n_peers = int(indices.numel()) - 1
            if n_peers <= 0:
                continue
            local_q, local_k = q.index_select(0, indices), k.index_select(0, indices)
            local_rel = reliability.index_select(0, indices)
            logits = torch.einsum("ipd,jpd->ijp", local_q, local_k)
            logits = 2.0 * torch.tanh(self.strength) * logits
            logits = logits + local_rel.log()[None, :, None]
            diagonal = torch.eye(indices.numel(), dtype=torch.bool, device=late.device)[:, :, None]
            logits = logits.masked_fill(diagonal, -torch.inf)
            local_weights = torch.softmax(logits, dim=1)
            weights[indices[:, None], indices[None, :], :] = local_weights

            values = late.index_select(0, indices)
            accumulation_dtype = torch.float64 if self.stable_accumulation else values.dtype
            stable_values = values.to(accumulation_dtype)
            stable_weights = local_weights.to(accumulation_dtype)
            mean = torch.einsum("ijp,jpd->ipd", stable_weights, stable_values)
            centered = stable_values[None, :, :, :] - mean[:, None, :, :]
            variance = torch.einsum("ijp,ijpd->ipd", stable_weights, centered.square()).clamp_min(0.0)
            peer_mean[indices] = mean.to(late.dtype)
            peer_std[indices] = safe_sqrt_variance(variance).to(late.dtype)
            peer_count[indices] = n_peers
            has_peer[indices] = True
        return peer_mean, peer_std, weights, has_peer, peer_count


def uniform_peer_weights(group_ids: torch.Tensor, *, patches: int, dtype: torch.dtype, device=None):
    """Construct same-group leave-one-out uniform weights for control variants."""
    if group_ids.ndim != 1 or group_ids.numel() == 0 or patches <= 0:
        raise ValueError("group_ids must be nonempty and patches must be positive")
    device = device or group_ids.device
    groups = group_ids.to(device=device, dtype=torch.long)
    rows = groups.numel()
    weights = torch.zeros((rows, rows, patches), device=device, dtype=dtype)
    peer_count = torch.zeros(rows, device=device, dtype=torch.long)
    for group in torch.unique(groups, sorted=True):
        indices = torch.nonzero(groups == group, as_tuple=False).flatten()
        count = int(indices.numel()) - 1
        if count <= 0:
            continue
        local = torch.ones((indices.numel(), indices.numel(), patches), device=device, dtype=dtype)
        diagonal = torch.eye(indices.numel(), dtype=torch.bool, device=device)[:, :, None]
        local = local.masked_fill(diagonal, 0.0)
        local /= count
        weights[indices[:, None], indices[None, :], :] = local
        peer_count[indices] = count
    return weights, peer_count > 0, peer_count


def aggregate_with_weights(values: torch.Tensor, weights: torch.Tensor, *, stable_accumulation=True):
    """Apply target-specific peer weights to any aligned [rows,patches,features] source."""
    if values.ndim != 3 or weights.shape != (values.shape[0], values.shape[0], values.shape[1]):
        raise ValueError("values/weights must align as [rows,patches,features] and [rows,rows,patches]")
    if not torch.isfinite(values).all().item() or not torch.isfinite(weights).all().item():
        raise FloatingPointError("peer source or weights contain a nonfinite value")
    if (weights < 0).any().item():
        raise ValueError("peer weights must be nonnegative")
    dtype = torch.float64 if stable_accumulation else values.dtype
    stable_values, stable_weights = values.to(dtype), weights.to(dtype)
    mean = torch.einsum("ijp,jpd->ipd", stable_weights, stable_values)
    centered = stable_values[None, :, :, :] - mean[:, None, :, :]
    variance = torch.einsum("ijp,ijpd->ipd", stable_weights, centered.square()).clamp_min(0.)
    has_peer = weights.sum(dim=1).sum(dim=-1) > 0
    mean = torch.where(has_peer[:, None, None], mean, torch.zeros_like(mean))
    std = torch.where(has_peer[:, None, None], safe_sqrt_variance(variance), torch.zeros_like(variance))
    return mean.to(values.dtype), std.to(values.dtype), has_peer


def uniform_peer_statistics(late: torch.Tensor, group_ids: torch.Tensor, *, stable_accumulation=True):
    """Uniform leave-one-out mean/std, matching the original peer contract."""
    if late.ndim != 3 or group_ids.ndim != 1 or group_ids.shape[0] != late.shape[0]:
        raise ValueError("late/group_ids must be [rows,patches,width] and [rows]")
    weights, has_peer, peer_count = uniform_peer_weights(
        group_ids, patches=late.shape[1], dtype=late.dtype, device=late.device,
    )
    mean, std, _ = aggregate_with_weights(late, weights, stable_accumulation=stable_accumulation)
    return mean, std, weights, has_peer, peer_count
