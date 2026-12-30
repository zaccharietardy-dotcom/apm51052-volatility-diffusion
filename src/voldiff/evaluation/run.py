"""Same test path and dates for every hedge."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import HISTORY, N_DAYS
from ..hedging.backtest import Backtest
from ..market.arbitrage import penalties
from ..market.quotes import market, states
from ..market.surface import N_GRID
from ..models import volgan
from ..models.diffusion import Diffusion
from ..models.sampling import sample
from ..training.checkpoint import DEVICE, load
from .metrics import coverage, frame, statistics


def episode_starts(count):
    return HISTORY + np.arange(count) * N_DAYS


def test_path(cfg):
    """Test market, episode starts and crisis flags."""
    starts = episode_starts(cfg.episodes)
    data, true = market(*cfg.test_market)
    number = np.arange(cfg.episodes) + 1
    first, last = cfg.crisis
    return data, true, starts, (number >= first) & (number <= last)


def trajectory(net, ck, path):
    """Three recursive days."""
    history = path[:HISTORY].clone()
    for _ in range(3):
        ret, iv = sample(net, ck, history[None, -HISTORY:], 1)
        history = torch.cat([history, torch.from_numpy(states(ret[0], iv[0]))])
    return history[-3:].numpy()


def scenario_source(cfg, name, net, ck, path, starts, repeat=0):
    """Cached scenario draws of one generator, with surfaces and coverage."""
    is_gan = name == "VolGAN"
    cache, surfaces, inside = {}, [], []

    def scenarios(j, role):
        if (j, role) in cache:
            return cache[j, role]
        torch.manual_seed(
            91000 + 100_000 * repeat + 3 * j + ["fit", "validation", "trade"].index(role)
        )
        n = cfg.gan_draws if is_gan and role != "validation" else cfg.draws
        today = starts + j
        if is_gan:
            pair = volgan.scenarios(net, path, torch.from_numpy(today), n)
        else:
            history = path[today[:, None] - np.arange(HISTORY - 1, -1, -1)]
            pair = sample(net, ck, history, n)
        if not all(np.isfinite(a).all() for a in pair):
            raise ValueError(f"Invalid draw for {name} on day {j}")
        if role == "trade":
            surfaces.append(pair[1][:, : cfg.draws].reshape(-1, N_GRID))
            inside.append(coverage(*pair, path.numpy(), today))
        if name == "AD-Seq-Vol":
            cache[j, role] = pair
        return pair

    return scenarios, surfaces, inside


def evaluate(cfg, repeat=0):
    """Run every hedge on the test path and save tables, errors and surfaces."""
    torch.set_num_threads(1)
    root, dest = (Path(top) / cfg.name / f"seed{repeat}" for top in ("runs", "results"))
    dest.mkdir(parents=True, exist_ok=True)
    ck = load(root / "base.pt")
    gan = load(root / "volgan.pt")
    if ck["epoch"] != cfg.epochs or gan["epoch"] != cfg.gan_warm + cfg.gan_epochs:
        raise ValueError("Models are not fully trained")
    data, true, starts, stressed = test_path(cfg)
    path = torch.from_numpy(data)
    backtest = Backtest(data[:, -1], data[:, :N_GRID], true, starts)
    results, viol, cover = [], {}, {}

    def add(name, result):
        results.append(frame(name, result, starts, stressed))

    def record(name, x):
        v = penalties(x)
        viol[name] = np.stack([v["l1"], v["l2"], v["l3"]], axis=1)

    add("Unhedged", backtest.run_unhedged())
    add("Delta", backtest.run_greeks(False))
    add("Delta-vega", backtest.run_greeks(True))
    record("Training", ck["data"][:, :N_GRID].numpy())
    for name in ["VolGAN", "AD-Seq-Vol", "AD-Seq-Vol-FT"]:
        is_gan = name == "VolGAN"
        if is_gan:
            net = volgan.generator().eval()
            net.load_state_dict(gan["gen"])
        else:
            net = Diffusion(**ck["spec"]).eval()
            net.load_state_dict(ck["model"] if name == "AD-Seq-Vol" else load(root / "ft.pt"))
            net.to(DEVICE)
            if name == "AD-Seq-Vol":
                torch.manual_seed(364)
                three = trajectory(net, ck, path)
        print(f"Evaluating {name}", flush=True)
        scenarios, surfaces, inside = scenario_source(cfg, name, net, ck, path, starts, repeat)
        add(name, backtest.run_generator(scenarios))
        record(name, np.concatenate(surfaces))
        cover["cover_" + name] = np.stack(inside, 1)
        if name == "AD-Seq-Vol":
            add("Reweighted", backtest.run_generator(scenarios, reweight=True))

    errors = pd.concat(results, ignore_index=True)
    daily, cumulative = [statistics(errors, k) for k in ("daily", "cumulative")]
    errors.to_csv(dest / "errors.csv", index=False)
    cumulative[cumulative.strike == "pooled"].to_csv(dest / "table1.csv", index=False)
    cumulative[cumulative.strike != "pooled"].to_csv(dest / "table2.csv", index=False)
    daily.to_csv(dest / "daily.csv", index=False)
    np.savez_compressed(dest / "surfaces.npz", path=data, trajectory=three, **viol, **cover)
    print(cumulative[cumulative.strike == "pooled"].round(4).to_string(index=False))
