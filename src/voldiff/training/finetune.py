"""Online LoRA fine-tuning against static arbitrage."""

import time

import torch
from torch.nn.utils import parametrize

from ..config import DAYS, DIM
from ..market.arbitrage import penalty_torch
from ..market.surface import N_GRID
from ..models.diffusion import Diffusion
from ..models.lora import adapt, folded
from ..models.sampling import encode, predict, reverse
from .checkpoint import DEVICE, load, save


def divergence(model, ref, past, trajectory):
    """Squared gap in predicted noise between the tuned and reference networks."""
    noisy = torch.cat(trajectory[::-1], 1)
    with torch.no_grad():
        target = predict(ref, encode(ref, past), noisy, ref.embed(ref.time))
    current = predict(model, encode(model, past), noisy, model.embed(model.time))
    return (((current - target) * (model.signal / model.sigma)[:, None]) ** 2).mean(-1).sum()


def update(model, ref, opt, batch):
    """One fine-tuning step on fresh 22-day paths, one day at a time."""
    device = model.position.device
    history = torch.empty(batch, 0, DIM, device=device)
    opt.zero_grad(set_to_none=True)
    total = torch.zeros(2, device=device)
    for _ in range(DAYS):
        with parametrize.cached():
            day, path = reverse(model, history, record=True)
            penalty = penalty_torch(day[..., :N_GRID]).mean() / DAYS
            kl = divergence(model, ref, history, path)
            (penalty + 0.1 * kl).backward()
        total += torch.stack([penalty, kl]).detach()
        history = torch.cat([history, day.detach()], 1)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return total.tolist()


def finetune(cfg, out, repeat=0):
    ck = load(out / "base.pt")
    if ck["epoch"] != cfg.epochs:
        raise ValueError("Pretraining still incomplete")
    seed = 881 + 100_000 * repeat
    torch.manual_seed(seed)
    ref = Diffusion(**ck["spec"])
    ref.load_state_dict(ck["model"])
    ref = ref.eval().requires_grad_(False).to(DEVICE)
    model = adapt(ref)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    path = out / "lora.pt"
    start = 0
    if path.exists():
        state = load(path)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["step"]
    steps = cfg.tune_steps
    print(f"{DEVICE} {ck['spec']} start {start} training steps {steps}", flush=True)
    for step in range(start + 1, steps + 1):
        torch.manual_seed(seed + step)
        begin = time.monotonic()
        loss, kl = update(model, ref, opt, cfg.tune_batch)
        print(
            f"step {step}/{steps} L={loss:.6g} KL={kl:.6g} {time.monotonic() - begin:.2f} s",
            flush=True,
        )
        if step == 1 or step % 5 == 0 or step == steps:
            save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, path)
    save(folded(model), out / "ft.pt")
