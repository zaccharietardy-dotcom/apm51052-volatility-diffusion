"""Pretrain the diffusion on 22-day windows."""

import math
import time

import numpy as np
import torch

from ..config import TRAIN_SEED
from ..market.quotes import market, windows
from ..models.diffusion import Diffusion
from .checkpoint import DEVICE, load, save


def pretrain(cfg, out, repeat=0):
    out.mkdir(exist_ok=True, parents=True)
    spec, epochs, batch = cfg.network, cfg.epochs, cfg.batch
    seed = TRAIN_SEED + 100_000 * repeat
    torch.manual_seed(seed)
    data, _ = market(*cfg.train_market)
    x = torch.from_numpy(windows(data))
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-8)
    x = ((x - mu) / sd).to(DEVICE)
    model = Diffusion(**spec).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=7e-5, betas=(0.9, 0.99), weight_decay=0.01)
    path = out / "base.pt"
    start = 0
    if path.exists():
        ck = load(path)
        if ck["spec"] != spec or not np.array_equal(ck["data"].numpy(), data):
            raise ValueError("Incompatible checkpoint. Use a fresh output directory.")
        start = ck["epoch"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
    warm = max(1, round(epochs * 1600 / 3000))
    print(
        f"{DEVICE} {spec}, {len(x)} windows, {len(x) // batch} batches/epoch, resume {start}",
        flush=True,
    )
    then = time.monotonic()
    for epoch in range(start + 1, epochs + 1):
        torch.manual_seed(seed + epoch)
        phase = max(epoch - warm, 0) / (epochs - warm)
        lr = 1e-6 + (7e-5 - 1e-6) * (1 + math.cos(math.pi * phase)) / 2
        if epoch <= warm:
            lr = 7e-5 * epoch / warm
        opt.param_groups[0]["lr"] = lr
        total = 0.0
        for ids in torch.randperm(len(x)).split(batch):
            if len(ids) != batch:
                break
            opt.zero_grad(set_to_none=True)
            loss = model.loss(x[ids.to(DEVICE)])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total = total + loss.detach()
        avg = total.item() / (len(x) // batch)
        if not math.isfinite(avg):
            raise ValueError("Nonfinite training loss")
        if epoch <= 3 or epoch % 10 == 0:
            dt = (time.monotonic() - then) / (epoch - start)
            print(f"epoch {epoch}/{epochs} loss {avg:.6f} lr {lr:.3g} {dt:.2f} s/epoch", flush=True)
        if epoch in (1, epochs) or epoch % 25 == 0:
            save(
                {
                    "spec": spec,
                    "epoch": epoch,
                    "data": torch.from_numpy(data),
                    "mean": mu,
                    "sd": sd,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                },
                path,
            )
