"""Adversarial training of VolGAN."""

import time

import torch
from torch import nn
from torch.nn.functional import softplus

from ..market.surface import N_GRID
from ..models.volgan import ANNUAL, CONTEXT, OUTPUT, condition, generate, generator, roughness
from .checkpoint import load, save


def gradient_norm(net, loss):
    grad = torch.autograd.grad(loss, tuple(net.parameters()), retain_graph=True)
    return torch.stack([x.square().sum() for x in grad]).sum().sqrt()


def train_volgan(cfg, out, repeat=0):
    torch.set_num_threads(1)
    seed = 127 + 100_000 * repeat
    torch.manual_seed(seed)
    data = load(out / "base.pt")["data"]
    days = torch.arange(21, len(data) - 1)
    cond = condition(data, days)
    truth = torch.column_stack(
        (data[days + 1, N_GRID] * ANNUAL, data[days + 1, :N_GRID] - data[days, :N_GRID])
    )
    gen = generator()
    disc = nn.Sequential(nn.Linear(CONTEXT + OUTPUT, 16), nn.Softplus(), nn.Linear(16, 1))
    optim_g = torch.optim.RMSprop(gen.parameters(), lr=1e-4)
    optim_d = torch.optim.RMSprop(disc.parameters(), lr=1e-4)
    warm, epochs = cfg.gan_warm, cfg.gan_epochs
    path = out / "volgan.pt"
    start, weights = 0, torch.zeros(2)
    if path.exists():
        ck = load(path)
        start, weights = ck["epoch"], ck["weights"]
        for net, name in [(gen, "gen"), (disc, "disc"), (optim_g, "optim_g"), (optim_d, "optim_d")]:
            net.load_state_dict(ck[name])
    ratios = []
    then = time.monotonic()
    for epoch in range(start + 1, warm + epochs + 1):
        torch.manual_seed(seed + epoch)
        for ix in torch.randperm(len(days)).split(100):
            c = cond[ix]
            real = disc(torch.cat([c, truth[ix]], 1))
            fake = disc(torch.cat([c, generate(gen, c).detach()], 1))
            dloss = (softplus(-real) + softplus(fake)).mean() / 2
            optim_d.zero_grad()
            dloss.backward()
            optim_d.step()
            sample = generate(gen, c)
            bce = softplus(-disc(torch.cat([c, sample], 1))).mean()
            pm, pt = roughness(c[:, 3:] + sample[:, 1:])
            if epoch <= warm:
                size = [gradient_norm(gen, x) for x in (bce, pm, pt)]
                ratios.append(size[0] / torch.stack(size[1:]).clamp_min(1e-12))
            loss = bce + weights[0] * pm + weights[1] * pt
            optim_g.zero_grad()
            loss.backward()
            optim_g.step()
        if epoch == warm:
            weights = torch.stack(ratios).mean(0)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite GAN loss")
        if epoch in (1, warm, warm + epochs) or epoch % 250 == 0:
            print(
                f"epoch {epoch}/{warm + epochs} G={loss.item():.4f} D={dloss.item():.4f} "
                f"{(time.monotonic() - then) / (epoch - start):.3f} s/epoch",
                flush=True,
            )
            if epoch >= warm:
                save(
                    {
                        "epoch": epoch,
                        "weights": weights,
                        "gen": gen.state_dict(),
                        "disc": disc.state_dict(),
                        "optim_g": optim_g.state_dict(),
                        "optim_d": optim_d.state_dict(),
                    },
                    path,
                )
