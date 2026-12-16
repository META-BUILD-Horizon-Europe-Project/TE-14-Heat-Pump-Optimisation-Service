import numpy as np
import pandas as pd
import pytest

from scripts import calibrate_bayesian as bayes
from src.data.api_client import APIClient
from src.data.history import HistoryProvider, POWER_COL, SP_COL
from src.optimization.setpoint import SetpointModel


def test_shelly_selection_and_duplicate_timestamps(monkeypatch):
    client = APIClient()
    calls = []

    def fetch(path, *args):
        if path.startswith("/devices/"):
            return {"shelly_devices": [
                {"id": 1, "building_id": 3, "model_type": "switchboard"},
                {"id": 2, "building_id": 3, "model_type": "heatpump"},
                {"id": 3, "building_id": 3},
                {"id": 4, "building_id": 7, "model_type": "heatpump"},
            ]}
        calls.append(path)
        return {"data": [{"timestamp": "04-03-2026 10:00", "avgPower": -123}]*2}

    monkeypatch.setattr(client, "get_json", fetch)
    df = client.fetch_shelly(3, "2026-03-04", "2026-03-05")
    assert calls == ["/shelly/data/shellyid/2"]
    assert df.avgPower.tolist() == [-123]
    assert df.timestamp.iloc[0] == pd.Timestamp("2026-03-04 10:00")
    with pytest.raises(ValueError):
        client.fetch_shelly(6, "2026-03-04", "2026-03-05")
    client.device_map()["shelly"][5] = 3
    with pytest.raises(ValueError):
        client.fetch_shelly(3, "2026-03-04", "2026-03-05")


def test_signed_audit_separate_from_forecast(monkeypatch):
    c = APIClient()
    monkeypatch.setattr(c, "fetch_netatmo", lambda *a: None)
    monkeypatch.setattr(c, "fetch_sensory", lambda *a: None)
    monkeypatch.setattr(c, "fetch_shelly", lambda *a: pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=3, freq="15min"),
        "avgPower": [100, -200, 300],
    }))
    provider = HistoryProvider(c)
    args = (2, 3, "2026-01-01", "2026-01-02")
    raw = provider.frame(*args, signed_power=True)
    assert raw[POWER_COL].min() == -.2
    assert pd.isna(provider.frame(*args)[POWER_COL].iloc[1])
    with pytest.raises(ValueError, match="Negative"):
        bayes.samples(raw, *args[2:], "thermal")


def test_no_thermal_pairs_across_gaps_or_split():
    idx = pd.date_range("2026-01-01", periods=96, freq="15min").delete(5)
    frame = pd.DataFrame({bayes.TIN: 20., bayes.TOUT: 8., POWER_COL: .5}, index=idx)
    data = bayes.samples(frame, "2026-01-01", "2026-01-02", "thermal")
    assert idx[4] not in data.index
    assert data.index.max() < pd.Timestamp("2026-01-01 23:00")


def test_pair_fit_and_intervals():
    rng = np.random.default_rng(42)
    f = pd.DataFrame({bayes.TIN: rng.uniform(18, 24, 900),
                      bayes.TOUT: rng.uniform(-5, 18, 900),
                      SP_COL: rng.uniform(28, 48, 900)})
    f[POWER_COL] = SetpointModel().power(f[SP_COL], f[bayes.TOUT], f[bayes.TIN]) + rng.normal(0, .03, 900)
    target = f.copy()
    target[POWER_COL] += .2
    result = bayes.fit(f[:700], target[:700], target[700:], "setpoint")
    assert result["passes_validation"]
    assert result["holdout"]["mae"] < .05
    for name, value in result["parameters"].items():
        lo, hi = result["approximate_95_percent_intervals"][name]
        assert 0 < lo < value < hi


def test_compressor_predictions_are_monotone_and_do_not_read_test_power(tmp_path):
    rng = np.random.default_rng(99)
    data = pd.DataFrame({bayes.TIN: rng.uniform(19, 23, 1000),
                         bayes.TOUT: rng.uniform(1, 16, 1000),
                         SP_COL: rng.uniform(25, 45, 1000)})
    data[POWER_COL] = np.where(data[SP_COL] > 35, .9, .1)
    fits = {"setpoint": {"parameters": {}}, "active_setpoint": {"parameters": {}}}
    train, test = data[:800], data[800:]
    result = bayes.compressor_fit(train, test, fits)
    changed = bayes.compressor_fit(train, test.assign(hp_power_kw=1.-test[POWER_COL]), fits)
    assert result["parameters"] == changed["parameters"]
    assert result["predicted_on_fraction"] == changed["predicted_on_fraction"]
    assert result["brier_score"] < result["constant_brier_score"]
    model = SetpointModel(bayes.SetpointModelParams(**result["parameters"]))
    path = tmp_path / "model.json"
    model.save(path)
    loaded = SetpointModel.load(path)
    sp = np.linspace(25, 45, 50)
    power = loaded.power(sp, 8., 21.)
    assert np.all(np.diff(power) >= 0)
    recovered = loaded.invert(power, 8., 21., 25., 45.)
    np.testing.assert_allclose(loaded.power(recovered, 8., 21.), power, atol=1e-8)


def test_hp3_single_site_uses_each_observation_once():
    rng = np.random.default_rng(8)
    f = pd.DataFrame({bayes.TIN: rng.uniform(18, 24, 900),
                      bayes.TOUT: rng.uniform(-5, 18, 900),
                      SP_COL: rng.uniform(28, 48, 900)})
    f[POWER_COL] = SetpointModel().power(f[SP_COL], f[bayes.TOUT], f[bayes.TIN]) + rng.normal(0, .03, 900)
    result = bayes.fit(None, f[:700], f[700:], "setpoint")
    assert result["reference_n"] == 0
    assert result["train_n"] == 700
    assert result["holdout"]["reference_mae"] is None
    assert result["passes_validation"]
