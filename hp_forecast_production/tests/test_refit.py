import numpy as np
import pandas as pd
import pytest
import torch

from src.models import baseline
from src.optimization.dispatch import load_site


@pytest.mark.parametrize("hp", [2,3,4])
def test_refit_causal_and_reference_available(hp):
    grid = pd.date_range("2026-12-01", periods=96, freq="15min", tz="Europe/Athens")
    hist = pd.Series(.25, index=pd.date_range(end=grid[-1], periods=384, freq="15min"))
    power, stats = baseline.predict(hp, hist, grid, np.full(96, 4.))
    hist.loc[grid] = 100.
    np.testing.assert_array_equal(baseline.predict(hp, hist, grid, np.full(96, 4.))[0], power)
    assert np.isfinite(power).all() and (power >= 0).all() and stats["intervals"] == 1536
    ref = baseline.ROOT/"reference_v15"
    if ref.exists():
        assert load_site(hp)[0] == load_site(hp,ref/"dispatch.json")[0]
        old = baseline.predict(hp, hist, grid, np.full(96, 4.), root=ref)[0]
        assert not np.allclose(old, power)
    model = torch.load(baseline.ROOT/f"baseline_hp{hp}.pt", map_location="cpu", weights_only=True)
    assert model["tuning"]["end_exclusive"] == stats["holdout_start"]
    assert 0 < model["blend"] < 1


def test_rolling_load_level_requires_recent_history_only():
    t = pd.Timestamp("2026-12-01",tz="UTC")
    index = pd.date_range(end=t-baseline.STEP,periods=288,freq=baseline.STEP)
    series = pd.Series(1., index=index)
    series.iloc[-96:] = 2.
    assert baseline.level(series, t) == pytest.approx((2 + 4/3)/2)
    assert baseline.level(series.iloc[-16:], t) == 2.
    series.iloc[-1] = np.nan
    with pytest.raises(ValueError):
        baseline.level(series, t)
