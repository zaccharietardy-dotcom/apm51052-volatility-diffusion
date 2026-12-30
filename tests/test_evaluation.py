import numpy as np
import pandas as pd
import pytest
import torch

from voldiff.config import FAST
from voldiff.evaluation.compare import interval
from voldiff.evaluation.metrics import frame, statistics
from voldiff.evaluation.run import episode_starts, scenario_source
from voldiff.hedging.reweight import entropic_weights
from voldiff.models.volgan import generator


def test_pooled_observations_and_var_sign():
    starts = episode_starts(56)
    stress = np.zeros(56, dtype=bool)
    stress[20:25] = True
    x = np.arange(56 * 6 * 21).reshape(56 * 6, 21) - 900
    df = frame("test", {"daily": x, "cumulative": x}, starts, stress)
    assert not df.duplicated(["day", "strike"]).any()
    assert df.loc[df.stress, "episode"].unique().tolist() == [21, 22, 23, 24, 25]
    stats = statistics(df, "daily")
    assert list(stats.n) == [7056, 1176, 1176, 6426, 1071, 1071]
    assert stats.var1.iloc[0] == -np.quantile(x, 0.01)
    assert stats["std"].iloc[3] == np.std(x.reshape(56, -1)[~stress])


def test_nonfinite_values_are_detected():

    bad = pd.DataFrame({"method": ["AD"], "stress": [False], "daily": [np.nan], "strike": [0.9]})
    with pytest.raises(ValueError):
        statistics(bad, "daily")


def test_scenario_reuse_and_disjoint_selection():

    x = torch.zeros(90, 198)
    generate, surfaces, inside = scenario_source(
        FAST, "VolGAN", generator(), None, x, episode_starts(3)
    )
    ret, iv = generate(0, "trade")
    assert iv.shape == (3, 20, 99)
    assert len(surfaces) == 1 and inside[0].shape == (3, 2)
    assert not np.array_equal(ret, generate(0, "fit")[0])
    assert not np.array_equal(ret, generate(0, "validation")[0])


def test_reweighting_shrinks_one_step_drift():

    sample = np.random.default_rng(42).normal(0.2, 1, (5, 100, 8))
    w, _ = entropic_weights(sample, 0.05)
    np.testing.assert_allclose(w.sum(1), 1.0)
    assert (w > 0).all()
    drift = np.einsum("bn,bnd->bd", w, sample)
    assert np.linalg.norm(drift) < np.linalg.norm(sample.mean(1))


def test_interval_of_identical_and_shifted_errors():
    x = np.random.default_rng(0).normal(size=(3, 56, 126))
    gap, ends = interval(x, x, np.std, draws=50)
    assert not gap.any() and not ends.any()
    gap, ends = interval(x, 2 * x, np.std, draws=50)
    assert (gap < 0).all() and ends[1] < 0
