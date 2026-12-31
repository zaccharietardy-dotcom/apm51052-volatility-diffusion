"""Same weights, same inputs: authors' network and fine-tuning gradients against ours."""

import copy

import torch
from adapted_sequential_diffusion.fine_tuning import (
    LoRALinear,
    OnlineDDPMLoRAFineTuner,
    make_arbitrage_reward_fn_iv,
)
from scripts.hedging.backtest_diffusion import _build_model

from voldiff.models.diffusion import Diffusion
from voldiff.models.lora import adapt

BUFFERS = {"time", "future", "signal", "sigma", "c0", "ct", "std"}


def pairs(theirs):
    """(our name, their name) for every weight. Both networks declare them in the same order."""
    ours = [k for k in Diffusion().state_dict() if k.split(".")[0] not in BUFFERS]
    other = [k for k in theirs if k.startswith("model.") and k != "model.causal_mask"]
    order = ["position", "value.weight", "value.bias", "kind.weight"]
    ours = order + [k for k in ours if k not in order]
    head = [
        "model.pos_emb",
        "model.value_proj.weight",
        "model.value_proj.bias",
        "model.indicator_embed.weight",
    ]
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


if __name__ == "__main__":
    import numpy as np

    from voldiff.market import arbitrage
    from voldiff.training import finetune as F

    arbitrage.TAU_GRID = np.r_[1 / 365, arbitrage.TAU_GRID[1:]]
    F.DEVICE = "cpu"
    torch.manual_seed(0)
    theirs = _build_model(22, (2, 9, 11)).eval()
    ours = to_ours(theirs.state_dict()).eval()
    x, noisy = torch.randn(4, 22, 198), torch.randn(4, 198)
    pos, t = torch.tensor([0, 5, 13, 21]), torch.tensor([3, 50, 120, 199])
    ctx, pad = theirs.build_context(x.view(4, 22, 2, 9, 11), pos, noisy.view(4, 2, 9, 11))
    with torch.no_grad():
        a = theirs.model(ctx, pos, t, pad).flatten(1)
        b = ours(x, pos, t, noisy)
    print("network output, largest gap", float((a - b).abs().max()), "scale", float(a.abs().max()))
    for u, v in (
        ("signal", "sqrt_alphas_cumprod"),
        ("sigma", "sqrt_one_minus_alphas_cumprod"),
        ("c0", "posterior_mean_coef1"),
        ("ct", "posterior_mean_coef2"),
    ):
        print("schedule", u, float((getattr(ours, u) - getattr(theirs, v)).abs().max()))
    ref = copy.deepcopy(ours).requires_grad_(False)
    tuner = OnlineDDPMLoRAFineTuner(
        theirs,
        reward_fn=make_arbitrage_reward_fn_iv(),
        kl_weight=0.1,
        lora_rank=8,
        max_grad_norm=1.0,
        transition_chunk_size=50,
        normalize_rewards=False,
        device=torch.device("cpu"),
    )
    model = adapt(ref)
    lora = [m for m in theirs.model.modules() if isinstance(m, LoRALinear)]
    mine = [m.parametrizations.weight[0] for m in model.modules() if hasattr(m, "parametrizations")]
    print("adapted layers", len(lora), len(mine))
    with torch.no_grad():
        for p, q in zip(
            sorted(lora, key=lambda m: tuple(m.base.weight.shape)),
            sorted(mine, key=lambda m: (len(m.b), m.a.shape[1])),
            strict=True,
        ):
            q.a.copy_(p.lora_A)
            p.lora_B.normal_(0, 1e-3)
            q.b.copy_(p.lora_B)
    index = {
        id(p): q
        for p, q in zip(
            sorted(lora, key=lambda m: tuple(m.base.weight.shape)),
            sorted(mine, key=lambda m: (len(m.b), m.a.shape[1])),
            strict=True,
        )
    }
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    torch.manual_seed(5)
    stats = tuner.step(1)
    torch.manual_seed(5)
    print("authors", stats.policy_loss, stats.kl_loss, "ours", F.update(model, ref, opt, 1))
    top = max(float(m.lora_B.grad.abs().max()) for m in lora)
    gap = max(float((m.lora_B.grad - index[id(m)].b.grad).abs().max()) for m in lora)
    print("clipped gradient, largest", top, "largest gap", gap)
