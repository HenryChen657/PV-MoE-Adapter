"""C2-MoE adapter assembly for peer, view and routing ablations."""
from __future__ import annotations

from dataclasses import replace
import math

import torch
from torch import nn

from .peer import (
    PeerGuidedAggregator,
    aggregate_with_weights,
    reliability_from_q,
    uniform_peer_statistics,
)
from .routers import (
    ContentMatchingRouter,
    FullInputLinearRouter,
    FullInputMLPRouter,
    build_router_input,
    route_top2,
)
from .views import PeerViewBank


N_EXPERTS = 4
BOTTLENECK = 128


class ZeroInitMLP(nn.Module):
    def __init__(self, input_dim, output_dim, bottleneck=BOTTLENECK, dropout=0.0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, bottleneck), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(bottleneck, output_dim),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, value):
        return self.layers(value)


class C2MoEAdapter(nn.Module):
    """Frozen-backbone residual adapter with selectable registered components."""

    def __init__(self, width: int, *, peer_mode="uniform", view_mode="legacy", router_mode="legacy",
                 dropout=0.0, router_hidden_dim=32, router_key_dim=32, control_mode="top2", peer_count_reference=8.):
        super().__init__()
        if width <= 0 or peer_mode not in {"uniform", "PG"} or view_mode not in {"legacy", "VB"}:
            raise ValueError("invalid adapter width, peer mode or view mode")
        if router_mode not in {"legacy", "RI", "RM", "RC"} or not 0 <= dropout < 1:
            raise ValueError("invalid router mode or dropout")
        if control_mode not in {"top2", "uniform_all", "shared_only"}:
            raise ValueError("invalid control mode")
        if not math.isfinite(peer_count_reference) or peer_count_reference<=0:
            raise ValueError("invalid peer count normalization reference")
        self.width = int(width)
        self.control_mode = control_mode
        self.peer_count_reference = float(peer_count_reference)
        self._configuration = dict(width=int(width), peer_mode=peer_mode, view_mode=view_mode,
            router_mode=router_mode, dropout=float(dropout), router_hidden_dim=int(router_hidden_dim),
            router_key_dim=int(router_key_dim), control_mode=control_mode,
            peer_count_reference=float(peer_count_reference))
        self.peer_mode, self.view_mode, self.router_mode = peer_mode, view_mode, router_mode
        self.shared = ZeroInitMLP(2 * width, width, dropout=dropout)
        self.last_diagnostics = None
        self._q = self._t = None
        if control_mode == "shared_only":
            self.experts = nn.ModuleList()
            self.peer_aggregator = self.view_bank = self.router = None
            return
        self.experts = nn.ModuleList([ZeroInitMLP(3 * width, width, dropout=dropout) for _ in range(N_EXPERTS)])
        self.peer_aggregator = PeerGuidedAggregator(width) if peer_mode == "PG" else None
        self.view_bank = PeerViewBank(width, history_dim=12) if view_mode == "VB" else None
        if control_mode == "uniform_all":
            self.router = None
        elif router_mode == "legacy":
            self.router = nn.Linear(3 * width, N_EXPERTS)
        else:
            router_input_dim = 4 * width + 20  # [L,E,cL,sL,Q6,T12,has_peer,count/8]
            if router_mode == "RI":
                self.router = FullInputLinearRouter(router_input_dim, BOTTLENECK)
            elif router_mode == "RM":
                self.router = FullInputMLPRouter(router_input_dim, BOTTLENECK, router_hidden_dim)
            else:
                self.router = ContentMatchingRouter(router_input_dim, BOTTLENECK, router_key_dim)

    def model_config(self):
        return dict(self._configuration)

    def set_history_features(self, q: torch.Tensor, t: torch.Tensor):
        if q.ndim != 2 or q.shape[-1] != 6 or t.ndim != 2 or t.shape[-1] != 12 or q.shape[0] != t.shape[0]:
            raise ValueError("batch Q/T features must have shapes [rows,6] and [rows,12]")
        if not torch.isfinite(q).all().item() or not torch.isfinite(t).all().item():
            raise FloatingPointError("batch Q/T features are nonfinite")
        self._q, self._t = q, t

    def forward(self, late, early, group_ids, q=None, t=None):
        if late.ndim != 3 or late.shape != early.shape or late.shape[-1] != self.width:
            raise ValueError("late and early states must share shape [rows,patches,width]")
        rows, patches, _ = late.shape
        if group_ids.ndim != 1 or group_ids.shape[0] != rows:
            raise ValueError("group_ids must contain one id per variable row")
        if self.control_mode == "shared_only":
            if not torch.isfinite(late).all().item() or not torch.isfinite(early).all().item():
                raise FloatingPointError("shared-only inputs contain a nonfinite value")
            shared = self.shared(torch.cat((late, early), dim=-1))
            self.last_diagnostics = {
                "shared_output": shared.detach(), "mixed_output": torch.zeros_like(shared),
                "route_ids": torch.empty((rows, patches, 0), dtype=torch.long, device=late.device),
                "route_weights": late.new_empty((rows, patches, 0)),
                "has_peer": torch.zeros(rows, dtype=torch.bool, device=late.device),
                "peer_count": torch.zeros(rows, dtype=torch.long, device=late.device),
            }
            return shared
        q = self._q if q is None else q
        t = self._t if t is None else t
        if q is None or t is None or q.shape != (rows, 6) or t.shape != (rows, 12):
            raise ValueError("the current batch must provide aligned Q and T history features")
        q = q.to(device=late.device, dtype=late.dtype)
        t = t.to(device=late.device, dtype=late.dtype)

        if self.peer_mode == "PG":
            reliability = reliability_from_q(q)
            peer_mean, peer_std, peer_weights, has_peer, peer_count = self.peer_aggregator(
                late, group_ids, reliability,
            )
        else:
            peer_mean, peer_std, peer_weights, has_peer, peer_count = uniform_peer_statistics(late, group_ids)
        peer_early, _, _ = aggregate_with_weights(early, peer_weights)
        history_values = t[:, None, :].expand(-1, patches, -1)
        peer_history, _, _ = aggregate_with_weights(history_values, peer_weights)

        if self.view_mode == "legacy":
            views = [
                torch.cat((late, early, peer_mean), dim=-1),
                torch.cat((late, early, peer_std), dim=-1),
                torch.cat((late, early, late - peer_mean), dim=-1),
                torch.cat((late, early, peer_mean - early), dim=-1),
            ]
        else:
            views = self.view_bank(late, early, peer_mean, peer_std, peer_early, peer_history, has_peer)

        expert_hidden, expert_outputs = [], []
        for expert, view in zip(self.experts, views):
            hidden = expert.layers[1](expert.layers[0](view))
            expert_hidden.append(hidden)
            expert_outputs.append(expert(view))
        expert_hidden = torch.stack(expert_hidden, dim=-2)
        expert_outputs = torch.stack(expert_outputs, dim=-2)
        if self.control_mode == "uniform_all":
            logits = None
            route_ids = torch.arange(N_EXPERTS, device=late.device).view(1, 1, -1).expand(rows, patches, -1)
            route_weights = late.new_full((rows, patches, N_EXPERTS), 1.0 / N_EXPERTS)
            mixed = expert_outputs.mean(dim=-2)
        elif self.router_mode == "legacy":
            logits = self.router(views[0])
        else:
            router_input = build_router_input(late, early, peer_mean, peer_std, q, t, has_peer, peer_count,
                                             peer_count_reference=self.peer_count_reference)
            logits = self.router(router_input, expert_hidden)
        if self.control_mode == "top2":
            mixed, route_ids, route_weights = route_top2(logits, expert_outputs)
        shared = self.shared(torch.cat((late, early), dim=-1))
        self.last_diagnostics = {
            "peer_weights": peer_weights.detach(),
            "peer_mean": peer_mean.detach(),
            "peer_std": peer_std.detach(),
            "has_peer": has_peer.detach(),
            "peer_count": peer_count.detach(),
            "expert_hidden": expert_hidden.detach(),
            "expert_outputs": expert_outputs.detach(),
            "router_logits": None if logits is None else logits.detach(),
            "route_ids": route_ids.detach(),
            "route_weights": route_weights.detach(),
            "shared_output": shared.detach(),
            "mixed_output": mixed.detach(),
        }
        return shared + mixed


class C2MoEHooks:
    """Attach batch metadata and inject residual corrections at Chronos block 6."""

    def __init__(self, model: nn.Module, bundle: C2MoEAdapter):
        self.model, self.bundle = model, bundle
        self.group_ids = None
        self.num_output_patches = 1
        self.early = None
        self.handles = []

    def install(self):
        def capture_inputs(_module, args, kwargs):
            self.group_ids = kwargs.get("group_ids")
            if self.group_ids is None and len(args) > 2:
                self.group_ids = args[2]
            count = kwargs.get("num_output_patches")
            if count is None:
                count = args[5] if len(args) > 5 else 1
            self.num_output_patches = int(count)

        def reset(*_args):
            self.early = None
            self.bundle.last_diagnostics = None

        def capture_early(_module, _inputs, output):
            self.early = output.hidden_states[:, -self.num_output_patches:]
            return output

        def adapt_late(_module, _inputs, output):
            if self.group_ids is None or self.early is None:
                raise RuntimeError("C2-MoE v4 did not receive query/group metadata")
            hidden = output.hidden_states
            n = self.num_output_patches
            late = hidden[:, -n:]
            early = self.early
            if early.shape != late.shape:
                raise RuntimeError(f"early/late hidden mismatch: {early.shape} vs {late.shape}")
            correction = self.bundle(late, early, self.group_ids.to(device=late.device))
            return replace(output, hidden_states=torch.cat((hidden[:, :-n], late + correction), dim=1))

        if not hasattr(self.model, "encoder") or len(self.model.encoder.block) < 7:
            raise ValueError("Chronos-2 must expose encoder.block[2] and encoder.block[6]")
        self.handles = [
            self.model.register_forward_pre_hook(capture_inputs, with_kwargs=True),
            self.model.encoder.register_forward_pre_hook(reset),
            self.model.encoder.block[2].register_forward_hook(capture_early),
            self.model.encoder.block[6].register_forward_hook(adapt_late),
        ]

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def attach_adapter(model, *, peer_mode="uniform", view_mode="legacy", router_mode="legacy", dropout=0.0,
                   router_hidden_dim=32, router_key_dim=32, control_mode="top2", peer_count_reference=8.):
    if hasattr(model, "c2moe_adapter") or hasattr(model, "a40_adapter"):
        raise RuntimeError("remove existing C2-MoE adapter before attaching v3")
    bundle = C2MoEAdapter(
        int(model.model_dim), peer_mode=peer_mode, view_mode=view_mode,
        router_mode=router_mode, dropout=dropout, router_hidden_dim=router_hidden_dim,
        router_key_dim=router_key_dim,
        control_mode=control_mode,
        peer_count_reference=peer_count_reference,
    ).to(next(model.parameters()).device)
    model.add_module("c2moe_adapter", bundle)
    hooks = C2MoEHooks(model, bundle)
    hooks.install()
    return bundle, hooks


def detach_adapter(model, hooks):
    hooks.remove()
    if hasattr(model, "c2moe_adapter"):
        delattr(model, "c2moe_adapter")
