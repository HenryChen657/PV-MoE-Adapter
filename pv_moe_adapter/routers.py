"""Matched-information Top-2 routers for the registered C2-MoE comparisons."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


N_EXPERTS = 4
TOP_K = 2


def build_router_input(late, early, peer_mean, peer_std, q, t, has_peer, peer_count, *, peer_count_reference=8.):
    if late.ndim != 3:
        raise ValueError("late must have shape [rows, patches, width]")
    if any(value.shape != late.shape for value in (early, peer_mean, peer_std)):
        raise ValueError("late, early and peer state features must have equal shapes")
    rows, patches, _ = late.shape
    if q.shape != (rows, 6) or t.shape != (rows, 12):
        raise ValueError("Q and T must have shapes [rows,6] and [rows,12]")
    if has_peer.shape != (rows,) or has_peer.dtype != torch.bool:
        raise ValueError("has_peer must be a boolean vector with one entry per row")
    if peer_count.shape != (rows,) or not torch.isfinite(peer_count).all().item():
        raise ValueError("peer_count must be a finite vector with one entry per row")
    if (peer_count < 0).any().item() or (peer_count > rows-1).any().item():
        raise ValueError("peer_count must fit the actual row count, excluding the query row")
    if not math.isfinite(peer_count_reference) or peer_count_reference<=0:
        raise ValueError("peer_count_reference must be finite and positive")
    if not torch.equal(has_peer, peer_count > 0):
        raise ValueError("has_peer must agree with peer_count")
    features = [late, early, peer_mean, peer_std]
    for value in (q, t):
        features.append(value.to(device=late.device, dtype=late.dtype)[:, None, :].expand(-1, patches, -1))
    features.append(has_peer.to(device=late.device, dtype=late.dtype)[:, None, None].expand(-1, patches, 1))
    features.append((peer_count.to(device=late.device, dtype=late.dtype) / peer_count_reference)[:, None, None].expand(-1, patches, 1))
    combined = torch.cat(features, dim=-1)
    if not torch.isfinite(combined).all().item():
        raise FloatingPointError("router features contain a nonfinite value")
    return combined


def _combined_input(x, expert_hidden, expected_dim, expected_hidden):
    if x.ndim != 3 or x.shape[-1] != expected_dim:
        raise ValueError(f"router x must have shape [rows, patches, {expected_dim}]")
    if expert_hidden.shape != (*x.shape[:2], N_EXPERTS, expected_hidden):
        raise ValueError("expert hidden states must have shape [rows, patches, 4, hidden]")
    if not torch.isfinite(x).all().item() or not torch.isfinite(expert_hidden).all().item():
        raise FloatingPointError("router inputs contain a nonfinite value")
    return torch.cat((x, expert_hidden.reshape(*x.shape[:2], -1)), dim=-1)


class FullInputLinearRouter(nn.Module):
    """RI: linear gate over x and stop-gradient views of all expert hidden states."""

    def __init__(self, input_dim: int, expert_hidden_dim: int = 128):
        super().__init__()
        self.input_dim, self.expert_hidden_dim = int(input_dim), int(expert_hidden_dim)
        self.projection = nn.Linear(input_dim + N_EXPERTS * expert_hidden_dim, N_EXPERTS)

    def forward(self, x, expert_hidden):
        combined = _combined_input(x, expert_hidden.detach(), self.input_dim, self.expert_hidden_dim)
        return self.projection(combined)


class FullInputMLPRouter(nn.Module):
    """RM: nonlinear capacity control with the same information as RC."""

    def __init__(self, input_dim: int, expert_hidden_dim: int = 128, hidden_dim: int = 32):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.input_dim, self.expert_hidden_dim = int(input_dim), int(expert_hidden_dim)
        combined_dim = input_dim + N_EXPERTS * expert_hidden_dim
        self.network = nn.Sequential(nn.Linear(combined_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, N_EXPERTS))

    def forward(self, x, expert_hidden):
        combined = _combined_input(x, expert_hidden.detach(), self.input_dim, self.expert_hidden_dim)
        return self.network(combined)


class ContentMatchingRouter(nn.Module):
    """RC: query-key compatibility between each token and expert bottleneck state."""

    def __init__(self, input_dim: int, expert_hidden_dim: int = 128, key_dim: int = 32):
        super().__init__()
        if key_dim <= 0:
            raise ValueError("key_dim must be positive")
        self.input_dim, self.expert_hidden_dim, self.key_dim = int(input_dim), int(expert_hidden_dim), int(key_dim)
        self.query_projection = nn.Linear(input_dim, key_dim)
        self.key_projection = nn.Linear(expert_hidden_dim, key_dim)
        self.expert_embedding = nn.Parameter(torch.empty(N_EXPERTS, key_dim))
        self.expert_bias = nn.Parameter(torch.zeros(N_EXPERTS))
        nn.init.normal_(self.expert_embedding, mean=0.0, std=0.02)

    def forward(self, x, expert_hidden):
        _combined_input(x, expert_hidden.detach(), self.input_dim, self.expert_hidden_dim)
        query = F.gelu(self.query_projection(x))
        query = F.layer_norm(query, (self.key_dim,), eps=1e-5)
        query = F.normalize(query, p=2, dim=-1, eps=1e-6)
        keys = self.key_projection(expert_hidden.detach())
        keys = keys + self.expert_embedding.view(1, 1, N_EXPERTS, self.key_dim)
        keys = F.layer_norm(keys, (self.key_dim,), eps=1e-5)
        keys = F.normalize(keys, p=2, dim=-1, eps=1e-6)
        return (query.unsqueeze(-2) * keys).sum(-1) / math.sqrt(self.key_dim) + self.expert_bias


def route_top2(logits, expert_outputs):
    if logits.ndim != 3 or logits.shape[-1] != N_EXPERTS:
        raise ValueError("router logits must have shape [rows, patches, 4]")
    if expert_outputs.ndim != 4 or expert_outputs.shape[:3] != logits.shape:
        raise ValueError("expert outputs must have shape [rows, patches, 4, output_dim]")
    if not torch.isfinite(logits).all().item() or not torch.isfinite(expert_outputs).all().item():
        raise FloatingPointError("router logits or expert outputs are nonfinite")
    values, expert_ids = torch.topk(logits, TOP_K, dim=-1)
    weights = torch.softmax(values, dim=-1)
    selected = expert_outputs.gather(-2, expert_ids.unsqueeze(-1).expand(*expert_ids.shape, expert_outputs.shape[-1]))
    return (selected * weights.unsqueeze(-1)).sum(dim=-2), expert_ids, weights


def rc_parameter_count(input_dim: int, expert_hidden_dim: int = 128, key_dim: int = 32) -> int:
    return (input_dim + 1) * key_dim + (expert_hidden_dim + 1) * key_dim + N_EXPERTS * key_dim + N_EXPERTS


def rm_parameter_count(input_dim: int, hidden_dim: int) -> int:
    return (input_dim + 1) * hidden_dim + (hidden_dim + 1) * N_EXPERTS


def matched_rm_hidden_dim(input_dim: int, rc_parameters: int, *, expert_hidden_dim=128, key_dim=32,
                          tolerance=0.05, max_hidden=512) -> int:
    """Choose the smallest-error practical RM width against RC trainable parameters."""
    target = int(rc_parameters) if rc_parameters is not None else rc_parameter_count(input_dim, expert_hidden_dim, key_dim)
    if target <= 0 or tolerance <= 0:
        raise ValueError("target parameter count and tolerance must be positive")
    candidates = range(1, max_hidden + 1)
    hidden = min(candidates, key=lambda value: (abs(rm_parameter_count(input_dim, value) - target), value))
    relative_difference = abs(rm_parameter_count(input_dim, hidden) - target) / target
    if relative_difference > tolerance:
        raise ValueError(f"no RM width within {tolerance:.1%}: best relative parameter gap is {relative_difference:.1%}")
    return hidden
