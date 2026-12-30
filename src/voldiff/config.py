"""Settings shared across the study. Sources in docs/PARAMETERS.md."""

from dataclasses import dataclass

import numpy as np

DAYS, HISTORY = 22, 21
DIM = 198

QUOTES, QUOTE_NOISE = 50, 0.02
TRAIN_SEED, TEST_SEED = 20260623, 552304
TRAIN_EVENT = (2190, -0.0947, 80.86)
TEST_EVENT = (445, -0.1277, 82.69)

S0, N_DAYS = 3000.0, 21
M0S = (0.75, 0.8, 0.9, 1.1, 1.2, 1.25)
HEDGE_K = np.array([0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1])
HEDGE_CALL = np.array([False, False, False, True, True, True, True])
ALPHAS = np.round(np.arange(0.01, 0.201, 0.01), 2)
MIN_MOVE, ETA = 0.01, 0.05


@dataclass(frozen=True)
class Preset:
    """Size of a run."""

    name: str
    network: dict
    epochs: int
    batch: int
    tune_steps: int
    tune_batch: int
    gan_warm: int
    gan_epochs: int
    train_market: tuple
    test_market: tuple
    episodes: int
    crisis: tuple
    draws: int
    gan_draws: int


FULL = Preset(
    name="full",
    network={"width": 256, "depth": 8, "steps": 200},
    epochs=1000,
    batch=256,
    tune_steps=200,
    tune_batch=32,
    gan_warm=25,
    gan_epochs=10_000,
    train_market=(4600, TRAIN_SEED, TRAIN_EVENT),
    test_market=(1200, TEST_SEED, TEST_EVENT),
    episodes=56,
    crisis=(21, 25),
    draws=100,
    gan_draws=1000,
)
FAST = Preset(
    name="fast",
    network={"width": 32, "depth": 1, "steps": 8},
    epochs=2,
    batch=32,
    tune_steps=1,
    tune_batch=3,
    gan_warm=1,
    gan_epochs=2,
    train_market=(160, 11, (80, -0.08, 60)),
    test_market=(90, 3, (46, -0.08, 60)),
    episodes=3,
    crisis=(2, 2),
    draws=20,
    gan_draws=20,
)
