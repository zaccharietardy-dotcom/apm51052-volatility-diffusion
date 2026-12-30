"""Low-rank corrections of a frozen network."""

import math
from copy import deepcopy

from torch import nn
from torch.nn.utils import parametrize


class LowRank(nn.Module):
    """Weight correction 2BA of rank 8."""

    def __init__(self, layer, rank=8):
        super().__init__()
        self.a = nn.Parameter(layer.weight.new_empty(rank, layer.in_features))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = nn.Parameter(layer.weight.new_zeros(layer.out_features, rank))

    def forward(self, weight):
        """Clean day predicted at position pos of each sequence."""
        return weight + 2 * (self.b @ self.a)


def adapt(model):
    """Frozen copy of the model with trainable low-rank corrections."""
    model = deepcopy(model).eval().requires_grad_(False)
    for layer in list(model.modules()):
        if isinstance(layer, nn.Linear):
            parametrize.register_parametrization(layer, "weight", LowRank(layer))
    return model


def folded(model):
    """State dict with the corrections merged into the weights."""
    state = {k: v for k, v in model.state_dict().items() if ".parametrizations." not in k}
    for name, layer in model.named_modules():
        if parametrize.is_parametrized(layer, "weight"):
            state[name + ".weight"] = layer.weight.detach()
    return state
