"""Device choice and checkpoints."""

import torch

DEVICE = (
    "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
)


def save(obj, dest):
    """Atomic checkpoint write."""
    tmp = dest.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(dest)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)
