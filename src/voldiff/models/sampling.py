"""DDPM sampling with a cached history."""

import torch
from torch.nn import functional as F

from ..config import DIM
from ..market.surface import N_GRID


def heads(x):
    return x.unflatten(-1, (4, -1)).transpose(1, 2)


def encode(model, past):
    """Keys and values of the observed days, shared by all candidates."""
    if model.training:
        raise ValueError("Cache requires dropout disabled")
    n = past.size(1)
    if n == 0:
        return []
    x = model.value(past) + model.kind.weight[0] + model.position[:n]
    cache = []
    for layer in model.encoder.layers:
        attn = layer.self_attn
        q, k, v = map(
            heads, F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1)
        )
        cache.append((k, v))
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + attn.out_proj(h.transpose(1, 2).flatten(2))
        x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
    return cache


def predict(model, cache, x, time_embedding):
    """Clean day predicted for independent candidates (axis 1)."""
    pos = cache[0][0].size(2) if cache else 0
    x = model.value(x) + model.position[pos] + model.kind.weight[1] + time_embedding
    for i, layer in enumerate(model.encoder.layers):
        attn = layer.self_attn
        q, k, v = map(
            heads, F.linear(layer.norm1(x), attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1)
        )
        if cache:
            kp, vp = cache[i]
            scores = torch.cat([q @ kp.transpose(2, 3), (q * k).sum(-1, keepdim=True)], -1)
            w = (scores * q.size(-1) ** -0.5).softmax(-1)
            v = w[..., :-1] @ vp + w[..., -1:] * v
        x = x + attn.out_proj(v.transpose(1, 2).flatten(2))
        x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
    return model.output(x)


def reverse(model, past, n=1, record=False):
    """Run the 200 reverse steps. record keeps the noisy states."""
    cache = encode(model, past)
    emb = model.embed(model.time)
    x = torch.randn(len(past), n, DIM, device=past.device)
    path = []
    for i in reversed(range(model.steps)):
        if record:
            path.append(x.detach())
        clean = predict(model, cache, x, emb[i])
        if i:
            x = model.c0[i] * clean + model.ct[i] * x + model.std[i] * torch.randn_like(x)
    return clean, path


@torch.no_grad()
def sample(model, ck, past, n):
    """n next days per history: returns and log-IV surfaces."""
    device = model.position.device
    x = (past - ck["mean"][:-1]) / ck["sd"][:-1]
    z = reverse(model, x.to(device), n)[0].cpu()
    raw = z * ck["sd"][-1] + ck["mean"][-1]
    return raw[..., N_GRID:].mean(-1).numpy(), raw[..., :N_GRID].numpy()
