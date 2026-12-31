"""Fine-tune the authors' network with our faster equivalent loop. Usage: finetune_real.py <repetition> <run folder>"""

import sys
from pathlib import Path

import numpy as np
import torch
from equivalence import to_ours, to_theirs

from voldiff.config import FULL
from voldiff.market import arbitrage
from voldiff.training.checkpoint import load, save
from voldiff.training.finetune import finetune

arbitrage.TAU_GRID = np.r_[1 / 365, arbitrage.TAU_GRID[1:]]
k, run = int(sys.argv[1]), Path(sys.argv[2])
base = torch.load(run / "base.pt", map_location="cpu", weights_only=False)["model"]
out = run / "finetune"
out.mkdir(exist_ok=True)
save(
    {"spec": FULL.network, "epoch": FULL.epochs, "model": to_ours(base).state_dict()},
    out / "base.pt",
)
finetune(FULL, out, k)
torch.save(
    {"model": to_theirs({n: v.cpu() for n, v in load(out / "ft.pt").items()}, base)}, run / "ft.pt"
)
