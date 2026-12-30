"""Conditional Transformer and clean-state DDPM."""

import math

import torch
from torch import nn

from ..config import DAYS, DIM


class Diffusion(nn.Module):
    """Causal Transformer predicting the clean day from a noisy one and the past."""

    def __init__(self, width=256, depth=8, steps=200):
        super().__init__()
        self.steps = steps
        self.value = nn.Linear(DIM, width)
        self.kind = nn.Embedding(2, width)
        self.position = nn.Parameter(torch.randn(DAYS, width))
        freq = torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2 - 1))
        phase = torch.arange(steps)[:, None] * freq
        self.register_buffer("time", torch.cat([phase.sin(), phase.cos()], -1))
        self.embed = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.dropout = nn.Dropout(0.1)
        layer = nn.TransformerEncoderLayer(
            width, 4, width * 2, 0.1, "gelu", norm_first=True, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.output = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, DIM),
        )
        self.register_buffer("future", torch.ones(DAYS, DAYS, dtype=torch.bool).triu(1))
        t = torch.arange(steps + 1, dtype=torch.double) / steps
        curve = torch.cos((t + 10) / 11 * math.pi / 2).square()
        beta = (1 - curve[1:] / curve[:-1]).clamp(0, 0.999)
        abar = (1 - beta).cumprod(0)
        prev = torch.cat([torch.ones(1), abar[:-1]])
        self.register_buffer("signal", abar.sqrt().float())
        self.register_buffer("sigma", (1 - abar).sqrt().float())
        self.register_buffer("c0", (beta * prev.sqrt() / (1 - abar)).float())
        self.register_buffer("ct", ((1 - prev) * (1 - beta).sqrt() / (1 - abar)).float())
        self.register_buffer("std", (beta * (1 - prev) / (1 - abar)).sqrt().float())

    def forward(self, sequence, pos, noise_step, noisy):
        """Clean day predicted at position pos of each sequence."""
        batch = torch.arange(len(sequence), device=sequence.device)
        target = torch.arange(sequence.size(1), device=sequence.device)[None] == pos[:, None]
        x = self.value(torch.where(target[..., None], noisy[:, None], sequence))
        x = x + self.position[: sequence.size(1)] + self.kind(target.long())
        x = x + target[..., None] * self.embed(self.time[noise_step])[:, None]
        mask = self.future[: sequence.size(1), : sequence.size(1)]
        hidden = self.encoder(self.dropout(x), mask=mask)
        return self.output(hidden[batch, pos])

    def loss(self, x):
        """Signal-to-noise weighted error at a random day and noise step."""
        pos = torch.randint(DAYS, (len(x),), device=x.device)
        step = torch.randint(self.steps, (len(x),), device=x.device)
        clean = x[torch.arange(len(x), device=x.device), pos]
        a, b = self.signal[step, None], self.sigma[step, None]
        pred = self(x, pos, step, a * clean + b * torch.randn_like(clean))
        return (((pred - clean) * a / b) ** 2).mean()
