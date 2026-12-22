"""Inference-only port of the released NeDO network to plain CPU PyTorch.

Ported from zhojyu/nedo (Apache-2.0), file nedo/nn/network.py and the History class of nedo/state.py, as of
2026-12-07. Module and parameter names are kept so the official checkpoint loads with strict=True.
Changes: the neighbour mean uses index_add instead of embedding_bag; no CUDA/Warp code.
"""
import math
from dataclasses import dataclass

import torch
from torch import nn

MIN_LOG_SCALE = -20.0


def soft_clip(value):
    return 10.0 * torch.tanh(value / 10.0)


def free_rms(value, pinned):
    """RMS over the free vertices of a (1, V, 3) tensor whose pinned rows are already zero."""
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


@dataclass
class History:
    last_gradient: torch.Tensor   # (1, V, 3)
    last_update: torch.Tensor     # (1, V, 3)
    log_scale: torch.Tensor       # (1, 1, 3): one step scale per axis, carried across iterations and time steps

    @classmethod
    def zeros(cls, like, initial_scale=1e-4):
        return cls(torch.zeros_like(like), torch.zeros_like(like),
                   like.new_full((*like.shape[:-2], 1, 3), math.log(initial_scale)))

    def clone(self):
        return History(self.last_gradient.clone(), self.last_update.clone(), self.log_scale.clone())


class MeshGraph:
    """Undirected edges plus a self loop per vertex; the block averages over this neighbourhood."""

    def __init__(self, edges, vertices):
        edges = torch.as_tensor(edges, dtype=torch.long).reshape(-1, 2)
        loops = torch.arange(vertices)
        self.sources = torch.cat((edges[:, 0], edges[:, 1], loops))
        self.destinations = torch.cat((edges[:, 1], edges[:, 0], loops))
        self.degree = torch.bincount(self.destinations, minlength=vertices).clamp_min(1)

    def neighbor_mean(self, values):
        total = torch.zeros_like(values)
        total.index_add_(0, self.destinations, values[self.sources])
        return total / self.degree[:, None].to(values.dtype)


class MeanGraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, graph):
        x = x + self.projection(graph.neighbor_mean(self.norm1(x)))
        return x + self.mlp(self.norm2(x))


class LearnedOptimizer(nn.Module):
    def __init__(self, width=96, depth=1, initial_scale=1e-4):
        super().__init__()
        self.initial_scale = initial_scale
        self.input_encoder = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(MeanGraphBlock(width) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))

    @torch.no_grad()
    def forward(self, gradient, history, pinned, graph):
        """gradient: (1, V, 3). Returns the proposed update (1, V, 3) and the new history."""
        mask = pinned[None, :, None]
        raw = gradient.masked_fill(mask, 0)
        rms = free_rms(raw, pinned)
        tiny = torch.finfo(history.last_update.dtype).tiny
        update_scale = history.log_scale.exp().clamp_min(tiny)
        features = torch.cat((
            soft_clip(raw / rms),
            soft_clip(history.last_gradient.masked_fill(mask, 0) / rms),
            soft_clip(history.last_update.masked_fill(mask, 0) / update_scale),
        ), dim=-1)
        hidden = self.input_encoder(features[0].float())
        for block in self.blocks:
            hidden = block(hidden, graph)
        hidden = self.output_norm(hidden)
        direction = torch.tanh(self.direction_head(hidden))[None]
        controller = 2.0 * torch.tanh(self.scale_head(hidden.mean(dim=0, keepdim=True)[None]) / 2.0) - 1.0
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * direction.to(log_scale.dtype)
        return update, History(raw, update, log_scale)


class NaturalOptimizer(LearnedOptimizer):
    """My variant (2026-12-11), not part of the released model: the step scale is dimensionless.

    update = exp(log_scale) * RMS(gradient) * unit * direction, with unit = dt^2 / mass per vertex, so a scale of 1 is
    the step that would be exact if only inertia mattered. The caller sets `unit` (broadcastable to (1, V, 1)) before
    each solve and stores the applied move divided by `last_factor` as the history's last update."""
    natural = True
    LOG_MIN, LOG_MAX = -9.0, 2.0
    CONTROL = 1.5          # the scale may change by at most exp(+-1.5) per update

    def __init__(self, width=96, depth=1, initial_scale=1.0):
        super().__init__(width, depth, initial_scale)
        self.unit = None
        self.last_factor = None

    @torch.no_grad()
    def forward(self, gradient, history, pinned, graph):
        mask = pinned[None, :, None]
        raw = gradient.masked_fill(mask, 0)
        rms = free_rms(raw, pinned)
        features = torch.cat((soft_clip(raw / rms), soft_clip(history.last_gradient.masked_fill(mask, 0) / rms),
                              soft_clip(history.last_update.masked_fill(mask, 0))), dim=-1)
        hidden = self.input_encoder(features[0].float())
        for block in self.blocks:
            hidden = block(hidden, graph)
        hidden = self.output_norm(hidden)
        direction = torch.tanh(self.direction_head(hidden))[None].to(raw.dtype)
        controller = self.CONTROL * torch.tanh(self.scale_head(hidden.mean(dim=0, keepdim=True)[None]) / self.CONTROL)
        log_scale = (history.log_scale + controller.to(history.log_scale.dtype)).clamp(self.LOG_MIN, self.LOG_MAX)
        self.last_factor = log_scale.exp() * rms * self.unit
        return self.last_factor * direction, History(raw, direction, log_scale)


def load_official(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]["network"]
    kind = NaturalOptimizer if config.get("natural") else LearnedOptimizer
    network = kind(config["width"], config["depth"], config["initial_scale"])
    network.load_state_dict(checkpoint["network"], strict=True)
    return network.eval()
