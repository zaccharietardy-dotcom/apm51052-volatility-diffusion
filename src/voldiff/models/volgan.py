"""Conditional VolGAN of Vuletić and Cont."""

import math

import torch
from torch import nn

from ..market.surface import M_GRID, N_GRID, N_M, N_TAU, TAU_GRID

ANNUAL = math.sqrt(252)


CONTEXT = N_GRID + 3


OUTPUT = N_GRID + 1


LATENT = 32


def condition(data, today):
    """Two annualised returns, monthly realised volatility and the last surface."""
    r = data[:, N_GRID] * ANNUAL
    month = r[today[:, None] - torch.arange(1, 22)]
    rv = month.square().mean(1).sqrt()
    return torch.column_stack((r[today], r[today - 1], rv, data[today, :N_GRID]))


def generator():
    return nn.Sequential(
        nn.Linear(CONTEXT + LATENT, 16),
        nn.Softplus(),
        nn.Linear(16, 32),
        nn.Softplus(),
        nn.Linear(32, OUTPUT),
    )


def generate(net, c):
    """Next annualised return and log-IV changes."""
    z = torch.randn(len(c), LATENT)
    return net(torch.cat([z, c], dim=1))


def roughness(surface):
    """Mean squared slopes along moneyness and maturity."""
    z = surface.view(-1, N_TAU, N_M)
    dm = torch.as_tensor(M_GRID, dtype=z.dtype).diff()
    dt = torch.as_tensor(TAU_GRID, dtype=z.dtype).diff()
    return (torch.diff(z, dim=2) / dm).square().mean(), (
        torch.diff(z, dim=1) / dt[:, None]
    ).square().mean()


@torch.no_grad()
def scenarios(net, data, today, n):
    """n next days per date: returns and log-IV surfaces."""
    c = condition(data, today).repeat_interleave(n, 0)
    y = generate(net, c)
    return (y[:, 0] / ANNUAL).view(-1, n).numpy(), (c[:, 3:] + y[:, 1:]).view(-1, n, N_GRID).numpy()
