"""Train our VolGAN on the real training surfaces. Usage: volgan_real.py <repetition> <run folder>"""

import sys
from pathlib import Path

import numpy as np
import torch

from voldiff.config import FULL
from voldiff.market.quotes import states
from voldiff.training.checkpoint import save
from voldiff.training.volgan import train_volgan


def observed(folder):
    """Standard states of our package from the authors' surface file."""
    z = np.load(folder / "surface_tensor.npz")
    iv = z["log_iv"].transpose(0, 2, 1).reshape(len(z["log_iv"]), -1)
    return states(z["log_return"], iv)


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    save({"data": torch.from_numpy(observed(Path("data/surf_train")).copy())}, out / "base.pt")
    train_volgan(FULL, out, int(sys.argv[1]))
