"""Fine-tune the authors' network with our faster equivalent loop. Usage: finetune_real.py <repetition> <run folder>"""

import sys
from pathlib import Path

import numpy as np
import torch

from voldiff.config import FULL
from voldiff.market import arbitrage
from voldiff.models.diffusion import Diffusion
from voldiff.training.checkpoint import load, save
from voldiff.training.finetune import finetune

BUFFERS = {"time", "future", "signal", "sigma", "c0", "ct", "std"}


def pairs(theirs):
    """(our name, their name) for every weight. Both networks declare them in the same order."""
    ours = [k for k in Diffusion().state_dict() if k.split(".")[0] not in BUFFERS]
    other = [k for k in theirs if k.startswith("model.") and k != "model.causal_mask"]
    order = ["position", "value.weight", "value.bias", "kind.weight"]
    ours = order + [k for k in ours if k not in order]
    head = ["pos_emb", "value_proj.weight", "value_proj.bias", "indicator_embed.weight"]
    head = ["model." + k for k in head]
    other = head + [k for k in other if k not in head]
    return list(zip(ours, other, strict=True))


def to_ours(theirs):
    """Our network with the authors' weights."""
    net = Diffusion()
    state = net.state_dict()
    for a, b in pairs(theirs):
        state[a] = theirs[b].clone()
    net.load_state_dict(state)
    return net


def to_theirs(ours, template):
    """The authors' state with our weights."""
    out = dict(template)
    for a, b in pairs(template):
        assert out[b].shape == ours[a].shape
        out[b] = ours[a].clone()
    return out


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
