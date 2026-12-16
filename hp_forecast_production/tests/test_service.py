"""Mamba model, data providers (fallbacks) and the HTTP API - all offline."""
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.config import settings
from src.data.api_client import APIError
from src.data.history import DEFAULT_FEATURES, build_feature_frame, window_from_frame
from src.data.prices import PriceProvider, PriceUnavailable
from src.data.weather import WeatherProvider, WeatherUnavailable
from src.models.mamba_model import MambaBlock, MambaForecastModel, ModelInference


# ------------------------------------------------------------------ Mamba model
def _reference_block(block: MambaBlock, x: torch.Tensor) -> np.ndarray:
    """Independent, loop-based numpy re-implementation of the selective SSM block."""
    x = x.detach().numpy().astype(np.float64)[0]  # (L, d_model)
    w = {k: v.detach().numpy().astype(np.float64) for k, v in block.state_dict().items()}
    silu = lambda v: v / (1.0 + np.exp(-v))  # noqa: E731
    xz = x @ w["in_proj.weight"].T
    xin, z = np.split(xz, 2, axis=-1)
    L, d_inner = xin.shape
    k = w["conv1d.weight"].shape[-1]
    padded = np.vstack([np.zeros((k - 1, d_inner)), xin])
    conv = np.stack([(padded[t:t + k] * w["conv1d.weight"][:, 0, :].T).sum(0) for t in range(L)]) + w["conv1d.bias"]
    u = silu(conv)
    dbc = u @ w["x_proj.weight"].T
    r, n = block.dt_rank, block.d_state
    dt, B, C = dbc[:, :r], dbc[:, r:r + n], dbc[:, r + n:]
    delta = np.log1p(np.exp(dt @ w["dt_proj.weight"].T + w["dt_proj.bias"]))
    A = -np.exp(w["A_log"])
    h, ys = np.zeros((d_inner, n)), []
    for t in range(L):
        h = np.exp(delta[t][:, None] * A) * h + delta[t][:, None] * B[t][None, :] * u[t][:, None]
        ys.append(h @ C[t] + w["D"] * u[t])
    y = np.stack(ys) * silu(z)
    return y @ w["out_proj.weight"].T


class TestMamba:
    def test_block_matches_independent_reference(self):
        torch.manual_seed(0)
        block = MambaBlock(d_model=16, d_state=4, d_conv=4, expand=2).eval()
        x = torch.randn(1, 24, 16)
        np.testing.assert_allclose(block(x).detach().numpy()[0], _reference_block(block, x), atol=1e-4, rtol=1e-4)

    def test_block_is_causal_and_uses_state(self):
        torch.manual_seed(1)
        block = MambaBlock(d_model=16, d_state=4).eval()
        x = torch.randn(1, 24, 16)
        x2 = x.clone()
        x2[:, 12:] += 1.0
        a, b = block(x), block(x2)
        assert torch.allclose(a[:, :12], b[:, :12], atol=1e-6)  # future cannot change the past
        assert not torch.allclose(a[:, 12:], b[:, 12:])  # but the past drives the future

    def test_checkpoint_loads_strictly_and_predicts_physical_range(self):
        inf = ModelInference(device="cpu")
        inf.load_model()
        assert inf.model.input_dim == 9 and inf.seq_len == 96
        y = inf.predict(np.zeros((1, 96, 9)))  # scaled space: zeros == an "average" day
        assert y.shape == (1,) and np.isfinite(y).all() and -0.5 < y[0] < 3.0

    def test_non_finite_output_is_rejected_not_returned(self):
        inf = ModelInference(device="cpu")
        inf.load_model()
        with open(settings.scaler_path, "rb") as f:
            raw_means = pickle.load(f).mean_
        with pytest.raises(FloatingPointError):  # unscaled inputs blow the state up
            inf.predict(np.tile(raw_means * 50, (1, 96, 1)))

    def test_predict_refuses_silent_feature_padding(self):
        inf = ModelInference(device="cpu")
        inf.load_model()
        with pytest.raises(ValueError, match="features"):
            inf.predict(np.zeros((1, 96, 5)))
        with pytest.raises(ValueError, match="NaN"):
            inf.predict(np.full((1, 96, 9), np.nan))

    def test_forward_returns_one_value_per_window(self):
        out = MambaForecastModel(input_dim=9, hidden_dim=32, num_layers=1)(torch.randn(3, 10, 9))
        assert out.shape == (3,)


# ------------------------------------------------------------------- features
class TestHistory:
    def _frames(self):
        idx = pd.date_range("2026-12-01 00:00", periods=400, freq="15min")  # raw API stamps (UTC)
        net = pd.DataFrame({"timestamp": idx, "temperature": 21.0, "humidity": 45.0, "co2": 500.0})
        sns = pd.DataFrame({"timestamp": idx[::4], "set_temperature": 80.0, "outside_temperature": 5.0})
        shl = pd.DataFrame({"timestamp": idx, "avgPower": 1000.0})
        return net, sns, shl

    def test_feature_frame_matches_training_layout(self):
        net, sns, shl = self._frames()
        df = build_feature_frame(net, sns, shl, DEFAULT_FEATURES)
        assert list(df.columns) == DEFAULT_FEATURES
        assert df["hp_power_kw"].dropna().eq(1.0).all()  # W -> kW
        assert df["supply_water_sp_c"].max() == 70.0  # clipped to the physical range
        assert df.index[0].hour == 2  # UTC -> Europe/Athens (+2 h in December), as in the notebook

    def test_window_persists_last_values_and_reports_gap(self):
        net, sns, shl = self._frames()
        df = build_feature_frame(net, sns, shl, DEFAULT_FEATURES)
        day_start = df.index[-1].normalize() + pd.Timedelta(days=1)
        hw = window_from_frame(df, day_start, 96)
        assert len(hw.window) == 96 and not hw.window.isna().any().any()
        assert hw.gap_hours > 0
        assert hw.real_fraction < 1.0

    def test_missing_sensor_is_imputed_and_flagged(self):
        net, sns, shl = self._frames()
        df = build_feature_frame(None, sns, shl, DEFAULT_FEATURES)
        hw = window_from_frame(df, df.index[-1] + pd.Timedelta("15min"), 96, {"temperature": 24.3, "humidity": 52.0, "co2": 650.0})
        assert {"temperature", "humidity", "co2"} <= set(hw.imputed_features)
        assert (hw.window["temperature"] == 24.3).all()

    def test_empty_history_is_reported(self):
        df = build_feature_frame(None, None, None, DEFAULT_FEATURES)
        hw = window_from_frame(df, pd.Timestamp("2026-12-05"), 96)
        assert hw.last_observation is None


# --------------------------------------------------------------------- prices
class FakeClient:
    def __init__(self, frame=None, fail=False):
        self.frame, self.fail, self.calls = frame, fail, 0

    def fetch_dam_predictions(self, start, end, username=None, password=None):
        self.calls += 1
        if self.fail:
            raise APIError("down")
        if self.frame is None:
            return pd.DataFrame(columns=["timestamp", "price_eur_per_kwh"])
        f = self.frame
        return f[(f["timestamp"] >= start) & (f["timestamp"] <= end)]


def _dam(days, value=0.2):
    idx = pd.date_range(days[0], periods=96 * len(days), freq="15min")
    return pd.DataFrame({"timestamp": idx, "price_eur_per_kwh": value})


class TestPrices:
    def test_published_day_is_used_as_is(self):
        provider = PriceProvider(FakeClient(_dam(["2026-12-05"], 0.15)))
        r = provider.get("2026-12-05")
        assert r.source == "dam_api" and r.coverage == 1.0 and (r.series == 0.15).all() and len(r.series) == 96

    def test_short_gaps_are_interpolated_and_flagged(self):
        frame = _dam(["2026-12-05"]).drop(index=range(10, 14))
        r = PriceProvider(FakeClient(frame)).get("2026-12-05")
        assert r.source == "dam_api" and not r.series.isna().any() and r.warnings

    def test_unpublished_day_falls_back_to_recent_profile(self):
        history = _dam(pd.date_range("2026-11-20", periods=10).strftime("%Y-%m-%d").tolist(), 0.3)
        r = PriceProvider(FakeClient(history)).get("2026-12-05")
        assert r.source == "dam_recent_profile" and r.warnings and np.allclose(r.series, 0.3)

    def test_no_history_uses_static_profile_when_api_is_down(self):
        r = PriceProvider(FakeClient(fail=True)).get("2026-12-05")
        assert r.source == "static_profile" and len(r.series) == 96
        assert (r.series.values.reshape(24, 4) == r.series.values.reshape(24, 4)[:, :1]).all()  # hourly steps

    def test_strict_mode_refuses_to_invent_prices(self):
        with pytest.raises(PriceUnavailable):
            PriceProvider(FakeClient(None)).get("2026-12-05", allow_fallback=False)

    def test_negative_prices_are_preserved(self):
        r = PriceProvider(FakeClient(_dam(["2026-12-05"], -0.05))).get("2026-12-05")
        assert (r.series < 0).all()


# -------------------------------------------------------------------- weather
class TestWeather:
    def test_climatology_fallback_is_flagged_and_plausible(self, monkeypatch):
        provider = WeatherProvider()
        monkeypatch.setattr(provider, "_fetch_hourly", lambda *a, **k: (_ for _ in ()).throw(WeatherUnavailable("offline")))
        r = provider.get(40.64, 22.94, "2026-12-05")
        assert r.source == "climatology_fallback" and r.warnings and len(r.series) == 96
        assert 0 < r.series.mean() < 15

    def test_strict_mode_raises(self, monkeypatch):
        provider = WeatherProvider()
        monkeypatch.setattr(provider, "_fetch_hourly", lambda *a, **k: (_ for _ in ()).throw(WeatherUnavailable("offline")))
        with pytest.raises(WeatherUnavailable):
            provider.get(40.64, 22.94, "2026-12-05", allow_fallback=False)

    def test_hourly_data_is_interpolated_to_15_minutes(self, monkeypatch):
        provider = WeatherProvider()
        hours = pd.date_range("2026-12-05", periods=49, freq="h")
        hourly = pd.Series(np.arange(49, dtype=float), index=hours)
        monkeypatch.setattr(provider, "_fetch_hourly", lambda *a, **k: (hourly, "open_meteo_forecast"))
        s = provider.get(40.64, 22.94, "2026-12-05").series
        assert len(s) == 96 and s.iloc[0] == 0.0 and s.iloc[1] == pytest.approx(0.25) and s.iloc[-1] == pytest.approx(23.75)


# ------------------------------------------------------------------------ API
@pytest.fixture
def client(monkeypatch, winter_day):
    from fastapi.testclient import TestClient

    from src.api import main
    from src.data.prices import PriceResult
    from src.data.weather import WeatherResult

    index, price, tout = winter_day
    monkeypatch.setattr(main.service, "get_prices", lambda day, allow_fallback=True: PriceResult(pd.Series(price, index=index), "dam_api"))
    monkeypatch.setattr(main.service, "get_weather", lambda lat, lon, day, allow_fallback=True: WeatherResult(pd.Series(tout, index=index), "open_meteo_forecast"))
    monkeypatch.setattr(main.service, "initial_indoor_temperature", lambda site, day, requested: (21.0, "request"))
    return TestClient(main.app, raise_server_exceptions=False)


class TestAPI:
    def test_health_and_root(self, client):
        health = client.get("/health").json()
        assert health["status"] == "healthy" and "model_loaded" in health
        assert client.get("/").json()["service"]

    def test_optimize_returns_complete_verified_schedule(self, client):
        r = client.post("/optimize", json={"target_date": "2026-12-05", "heatpump_id": 3})
        assert r.status_code == 200
        body = r.json()
        for key in ("timestamps", "baseline_power_kw", "optimized_power_kw", "optimized_setpoint_c", "indoor_temperature_c"):
            assert len(body[key]) == 96
        k = body["kpis"]
        assert k["comfort_violations"] == 0 and k["baseline_source"] == "heating_curve"
        assert k["cost_saving_eur"] == pytest.approx(k["baseline_cost_eur"] - k["forecasted_cost_eur"], abs=1e-3)
        assert min(body["optimized_setpoint_c"]) >= settings.supply_sp_min_c
        assert max(body["optimized_setpoint_c"]) <= settings.supply_sp_max_c
        assert body["metadata"]["data_sources"]["prices"] == "dam_api"

    def test_optimize_csv_export(self, client):
        r = client.post("/optimize?format=csv", json={"target_date": "2026-12-05"})
        assert r.status_code == 200 and r.text.splitlines()[0].startswith("timestamp,setpoint_celsius")
        assert len(r.text.strip().splitlines()) == 97

    def test_custom_comfort_band_is_respected(self, client):
        body = client.post("/optimize", json={"target_date": "2026-12-05", "comfort_min_c": 19.0, "comfort_max_c": 21.0}).json()
        tin = np.array(body["indoor_temperature_c"])
        assert body["metadata"]["comfort_band_c"] == [19.0, 21.0]
        assert body["kpis"]["comfort_violations"] == 0
        assert tin.max() <= 21.0 + 0.05 and tin.min() >= 19.0 - 0.05

    def test_infeasible_band_is_reported_not_hidden(self, client):
        # The heat pump cannot deliver the ~2.7 kW needed to hold 20.5 degC on a 4 degC day.
        body = client.post("/optimize", json={"target_date": "2026-12-05", "comfort_min_c": 20.5, "comfort_max_c": 22.0}).json()
        assert body["kpis"]["comfort_violations"] > 0
        assert any("comfort band" in w for w in body["metadata"]["warnings"])

    @pytest.mark.parametrize("payload,status", [
        ({"heatpump_id": 9}, 400),
        ({"target_date": "2031-01-01"}, 400),
        ({"target_date": "05/12/2026"}, 422),
        ({"tin_initial": 99}, 422),
        ({"comfort_min_c": 24, "comfort_max_c": 20, "target_date": "2026-12-05"}, 400),
        ({"baseline": "magic"}, 422),
    ])
    def test_invalid_input_is_rejected_cleanly(self, client, payload, status):
        r = client.post("/optimize", json=payload)
        assert r.status_code == status and "detail" in r.json()

    def test_unexpected_errors_do_not_leak_details(self, client, monkeypatch):
        from src.api import main

        def boom(*a, **k):
            raise RuntimeError("secret internal detail")

        monkeypatch.setattr(main.service, "optimise_day", boom)
        r = client.post("/optimize", json={"target_date": "2026-12-05"})
        assert r.status_code == 500 and "secret" not in r.text

    def test_prices_endpoint(self, client):
        body = client.post("/prices", json={"target_date": "2026-12-05"}).json()
        assert len(body["prices_eur_per_kwh"]) == 96 and body["metadata"]["source"] == "dam_api"
