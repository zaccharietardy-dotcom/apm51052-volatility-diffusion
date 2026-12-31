"""Run the authors' backtest with one draw per date shared by the six strikes.

Usage: backtest.py <folder of volgan.pt | -> <surfaces.npz> <arguments of backtest_diffusion.py>
"""

import functools
import sys
from pathlib import Path

import hedging.hedging as H
import numpy as np
import pandas as pd
import torch
from scripts.hedging import backtest_diffusion as B


@functools.lru_cache(None)
def read_once(path, columns):
    """Same columns as the authors' reader, kept in memory."""
    options = {
        "usecols": list(columns),
        "parse_dates": [c for c in columns if c in ("date", "exdate")],
    }
    return pd.read_csv(path, **options)


def read_all(paths, usecols=None, parse_dates=None):
    """Yearly files joined."""
    frames = [read_once(p, tuple(usecols)) for p in paths if p.exists()]
    if not frames:
        raise FileNotFoundError(f"None of {paths}")
    return pd.concat(frames, ignore_index=True)


gan, dest = sys.argv[1], Path(sys.argv[2])
draw, cache, count, surfaces = B.sample_diffusion_scenarios, {}, {}, {}

if gan != "-":
    from volgan_real import observed

    from voldiff.models import volgan
    from voldiff.training.checkpoint import load

    net = volgan.generator().eval()
    net.load_state_dict(load(Path(gan) / "volgan.pt")["gen"])
    path = torch.from_numpy(observed(Path("data/surf_test")).copy())

    def draw(ctx, date, spot, n, batch):
        """VolGAN scenarios in the format of the authors' sampler."""
        ret, iv = volgan.scenarios(net, path, torch.tensor([ctx.date_to_idx[date]]), n)
        return spot * np.exp(ret[0]), np.exp(iv[0].reshape(n, 9, 11).transpose(0, 2, 1))


def shared(ctx, date, spot, n, batch):
    """Calls per window: fit, validation, then one per day. Same draws for every strike."""
    key = (B.CURRENT, count.setdefault(B.CURRENT, 0))
    count[B.CURRENT] += 1
    if key not in cache:
        pair = draw(ctx, date, spot, n, batch)
        cache[key] = pair
        if key[1] >= 2 and pair is not None:
            surfaces[date] = np.log(pair[1][:100].transpose(0, 2, 1).reshape(-1, 99)).astype("f")
    return cache[key]


one = B.run_one_window


def window(panel, *args):
    """One episode, with its draws counted from zero."""
    B.CURRENT = panel.start_date
    count[B.CURRENT] = 0
    return one(panel, *args)


H._read_existing_csvs = read_all
B.sample_diffusion_scenarios, B.run_one_window = shared, window
torch.manual_seed(91000)
sys.argv = ["backtest"] + sys.argv[3:]
B.main()
days = sorted(surfaces)
np.savez_compressed(
    dest,
    dates=np.array([str(d.date()) for d in days]),
    log_iv=np.stack([surfaces[d] for d in days]),
)
