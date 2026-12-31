# Diffusion models for volatility surfaces and option hedging

MAP552 project 3b, École polytechnique. Yasser Oufqir, Zaccharie Tardy, Eva Tu.

A diffusion model draws 100 possible market days. A regression turns them into a hedge for a
straddle. We reproduce [Han et al. (2026)](https://arxiv.org/abs/2609.13402v4) twice: with their
code on real S&P 500 options, and with our code on a synthetic market.

## Run

Python 3.12 and [uv](https://docs.astral.sh/uv/). The synthetic study needs no download. For real
options see [real/README.md](real/README.md).

```sh
uv sync --frozen && source .venv/bin/activate
make test      # unit tests
make fast      # whole chain with tiny networks
make full      # three training repetitions, about 5 hours on an M4 Max
make report slides supplement   # needs Tectonic
```

`make figures` rebuilds the tables and figures from saved results. `make calibrate` refits the
market and needs a connection. Interrupted training resumes from `runs/`.

## Layout

```
src/voldiff/
  config.py      every setting, full and fast presets
  market/        simulated index, option prices, surfaces, arbitrage, calibration
  models/        diffusion, sampling, LoRA, VolGAN
  training/      pretraining, fine-tuning, VolGAN
  hedging/       Lasso, backtest, reweighting
  evaluation/    test run, metrics, tables, figures
real/            study on real options: conversion, authors' code, comparison
tests/           pricing, causality, accounting, optimality
docs/            protocol, source of every parameter, citations
report/ slides/  LaTeX sources
results/         saved tables and figures
```

## Read

- [Protocol](docs/PROTOCOL.md): the rules, written before training.
- [Protocol on real data](docs/PROTOCOL_REAL.md): its rules, and one correction made after a first run.
- [Parameters](docs/PARAMETERS.md): paper, authors' code, data or our choice.
- [Citations](docs/CITATIONS.md).
