import torch

from voldiff.config import DAYS, DIM
from voldiff.models.diffusion import Diffusion
from voldiff.models.lora import adapt, folded
from voldiff.models.sampling import encode, predict
from voldiff.training.finetune import divergence, update


def test_cached_predictions_and_causality():
    torch.manual_seed(1)
    net = Diffusion(32, 2, 8).eval()
    x = torch.randn(4, DAYS, DIM)
    noise = torch.randn(4, 3, DIM)
    steps = torch.tensor([2, 5, 1])
    for n in (0, 7, 21):
        pos = torch.full((len(x),), n)
        fast = predict(net, encode(net, x[:, :n]), noise, net.embed(net.time[steps]))
        for j in range(3):
            naive = net(x, pos, steps[j].expand(len(x)), noise[:, j])
            torch.testing.assert_close(fast[:, j], naive, atol=2e-6, rtol=2e-5)
        x[:, n:] += 5
        torch.testing.assert_close(net(x, pos, steps[-1].expand(len(x)), noise[:, -1]), naive)


def test_lora_changes_only_adapters():
    torch.manual_seed(2)
    ref = Diffusion(32, 1, 3).eval().requires_grad_(False)
    model = adapt(ref)
    past = torch.randn(3, 5, DIM)
    trajectory = [torch.randn(3, 1, DIM) for _ in range(3)]
    assert divergence(model, ref, past, trajectory).item() == 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss, kl = update(model, ref, opt, 3)
    assert loss > 0 and kl == 0
    assert divergence(model, ref, past, trajectory).item() > 0
    merged = Diffusion(32, 1, 3).eval()
    merged.load_state_dict(folded(model))
    obs = torch.randn(3, 1, DIM)

    def forward(net):
        return predict(net, encode(net, past), obs, net.embed(net.time[0]))

    torch.testing.assert_close(forward(merged), forward(model))
