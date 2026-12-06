"""Four shared-anchor expert views for peer-level correction."""
from __future__ import annotations

import torch
from torch import nn


class PeerViewBank(nn.Module):
    """Build [L,E,context] views using the same peer weights across sources."""

    def __init__(self, width: int, history_dim: int = 12):
        super().__init__()
        if width <= 0 or history_dim <= 0:
            raise ValueError("width and history_dim must be positive")
        self.width = int(width)
        self.history_dim = int(history_dim)
        self.history_projection = nn.Linear(history_dim, width)

    def forward(
        self,
        late: torch.Tensor,
        early: torch.Tensor,
        peer_late_mean: torch.Tensor,
        peer_late_std: torch.Tensor,
        peer_early_mean: torch.Tensor,
        peer_history: torch.Tensor,
        has_peer: torch.Tensor,
    ) -> list[torch.Tensor]:
        expected = late.shape
        if late.ndim != 3 or late.shape[-1] != self.width:
            raise ValueError("late states must have shape [rows, patches, width]")
        for name, value in (("early", early), ("peer_late_mean", peer_late_mean),
                            ("peer_late_std", peer_late_std), ("peer_early_mean", peer_early_mean)):
            if value.shape != expected:
                raise ValueError(f"{name} must have the same shape as late states")
        if peer_history.shape != (expected[0], expected[1], self.history_dim):
            raise ValueError("peer_history has an unexpected shape")
        if has_peer.ndim != 1 or has_peer.shape[0] != expected[0]:
            raise ValueError("has_peer must contain one boolean per variable row")
        if has_peer.dtype != torch.bool:
            raise ValueError("has_peer must be boolean")
        c_h = self.history_projection(peer_history)
        c_h = torch.where(has_peer[:, None, None], c_h, torch.zeros_like(c_h))
        anchor = (late, early)
        return [
            torch.cat((*anchor, peer_late_mean), dim=-1),
            torch.cat((*anchor, peer_late_std), dim=-1),
            torch.cat((*anchor, peer_early_mean), dim=-1),
            torch.cat((*anchor, c_h), dim=-1),
        ]
