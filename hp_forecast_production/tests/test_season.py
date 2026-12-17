import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.weather import WeatherResult
from src.optimization.season import replay
from src.optimization.setpoint import SetpointModel


def _inputs(days, tout=3.):
    hours = np.arange(96)/4
    price = .15+.25*((hours >= 18) & (hours < 22))
    return ({d: price for d in days}, {d: np.full(96, tout) for d in days})


def test_replay_carries_state_and_restarts_after_a_gap():
    days = list(pd.date_range("2026-12-01", periods=4))
    price, weather = _inputs(days)
    del price[days[2]]
    rows, failed = replay(3, days, price, weather, 21., SetpointModel.load_for(3)[0], baseline="heating_curve")
    assert [r["date"] for r in rows] == [days[0], days[1], days[3]] and not failed
    first = rows[0]
    assert first["opt_eur"] > 0 and first["base_eur"] > 0
    assert first["opt_cold_h"] == first["opt_hot_h"] == 0.
    assert 0 <= first["starts"] <= 8 and first["reserve_shortfall_kwh_th"] == pytest.approx(0, abs=1e-5)
    # The day after a gap starts again from the same initial state, so it repeats day one.
    assert rows[2]["opt_eur"] == pytest.approx(first["opt_eur"]) and rows[2]["starts"] == first["starts"]


def test_replay_reports_a_solver_failure_and_continues():
    days = list(pd.date_range("2026-12-01", periods=2))
    price, weather = _inputs(days)
    price[days[0]] = np.full(96, np.nan)
    rows, failed = replay(3, days, price, weather, 21., SetpointModel.load_for(3)[0], baseline="heating_curve")
    assert [r["date"] for r in rows] == [days[1]] and list(failed) == ["2026-12-01#hp3"]


def test_winter_season_endpoint(monkeypatch):
    from src.api.main import app, service
    days = list(pd.date_range("2026-12-01", periods=2))
    price, weather = _inputs(days)
    seen = []
    monkeypatch.setattr(service.client, "fetch_netatmo", lambda *args: pd.DataFrame(
        {"timestamp": ["2026-11-30T22:00:00Z"], "temperature": [18.]}))
    history = pd.Series(1., index=pd.date_range("2026-11-30", periods=300, freq="15min", tz="UTC"))
    monkeypatch.setattr("src.mpc.power_history", lambda *args: history)
    def forecast(hp, past, grid, outdoor):
        assert hp == 3 and past.index.max() < grid[0] and len(grid) == 96
        assert grid[0].tz_convert("Europe/Athens").hour == 0
        return np.full(96, 2.), {}
    monkeypatch.setattr("src.optimization.season.predict", forecast)
    def prices(chosen, zenith, failed):
        seen.append(zenith)
        return price
    monkeypatch.setattr(service, "_season_prices", prices)
    monkeypatch.setattr(service.weather, "get", lambda *a, **k: WeatherResult(
        pd.Series(np.full(192, 3.), index=pd.date_range("2026-12-01", periods=192, freq="15min")), "test"))
    client = TestClient(app)
    body = {"start_date": "2026-12-01", "end_date": "2026-12-02", "heatpump_ids": [3],
            "include_daily": True, "zenith": True}
    out = client.post("/optimize/winter-season", json=body).json()
    assert seen == [True, False] and out["buildings"]["heatpump_ids"] == [3]
    assert out["period"]["total_days_analyzed"] == 2 and len(out["daily"]) == 2
    assert out["metadata"]["price_source"] == "ZENITH predictions"
    val = out["validation"]
    assert val["measured"]["energy_kwh"] == 48
    assert val["measured"]["netatmo"]["cold_hours"] == 1.25
    assert val["mamba_validation"] == dict(intervals=192, mae_kw=1., rmse_kw=1., bias_kw=1., r2=None)
    assert val["three_way"]["intervals"] == 192
    assert val["three_way"]["measured"]["cost_eur"] == pytest.approx(sum(price[days[0]])/2)
    assert out["metadata"]["baseline"] == "mamba"
    assert out["energy_totals"]["baseline_total_kwh"] == 96
    assert out["cost_totals"]["baseline_total_eur"] == pytest.approx(sum(price[days[0]]))
    monkeypatch.setattr("src.mpc.power_history", lambda *args: None)
    assert client.post("/optimize/winter-season", json=body).status_code == 503
    curve = client.post("/optimize/winter-season", json=dict(body, baseline="heating_curve")).json()
    assert curve["metadata"]["baseline"] == "heating_curve"
    assert client.post("/optimize/winter-season", json=dict(body, baseline="auto")).status_code == 422
    assert client.post("/optimize/winter-season", json=dict(body, heatpump_ids=[1])).status_code == 422
    assert client.post("/optimize/winter-season", json=dict(body, power_mode="free")).status_code == 422
    assert client.post("/optimize/winter-season", json=dict(body, comfort_min_c=17)).status_code == 400
    assert client.post("/optimize/winter-season", json={"start_date": "2026-10-01", "end_date": "2027-04-30"}).status_code == 400


def test_pending_only_never_fetches_forecasts(monkeypatch):
    from src.api.main import app, service
    monkeypatch.setattr(service, "_season_prices", lambda *args: pytest.fail("No future price fetch"))
    response = TestClient(app).post("/optimize/winter-season", json={
        "start_date": "2099-12-01", "end_date": "2099-12-01"})
    assert response.status_code == 200
    period = response.json()["period"]
    assert period["pending_days"] == {"2099-12-01": "future"}
    assert period["pending_pump_days"] == 3 and not period["total_days_failed"]


def test_validation_masks_are_independent():
    from src.optimization.validation import observations, summarize, grid_for
    day = pd.Timestamp("2026-12-01")
    grid = grid_for(day)
    meter = pd.Series([1., 3., -2., 2.], index=grid[:4])
    f = observations([day], meter, None, {day: np.full(96, .4)})[day]
    f.loc[grid[:3], "mamba"] = [2., 2., 4.]
    f.loc[grid[1:4], "optimized"] = 1.
    v = summarize(f)
    assert v["measured"]["intervals"] == 3
    assert v["measured"]["netatmo"]["hot_hours"] is None
    assert v["measured"]["cost_eur"] == pytest.approx(.6)
    assert v["three_way"]["intervals"] == 1
    assert v["three_way"]["measured"]["cost_eur"] == pytest.approx(.3)
    assert v["three_way"]["savings_vs_measured_pct"] == pytest.approx(66.67)
    assert v["mamba_validation"] == dict(intervals=2, mae_kw=1., rmse_kw=1., bias_kw=0., r2=0.)


def test_incomplete_history_distinguished_from_model_errors():
    from src.optimization.validation import observations, forecast, grid_for
    day = pd.Timestamp("2026-12-01")
    history = pd.Series(1., index=pd.date_range(end=grid_for(day)[0], periods=17, freq="15min"))
    frame = observations([day], history, None, {})[day]
    def missing(*args):
        raise FileNotFoundError()
    assert forecast(3, history.iloc[1:], frame, np.ones(96), missing).startswith("incomplete_history (15/16")
    assert forecast(3, history, frame, np.ones(96), missing) == "model_missing"
    assert frame.mamba.isna().all()


@pytest.mark.parametrize("day, slots", [("2026-03-29", 92), ("2026-10-25", 100)])
def test_clock_change_preserves_meter_coverage(day, slots):
    from src.optimization.validation import grid_for, observations, forecast
    d = pd.Timestamp(day)
    g = grid_for(d)
    assert len(g) == slots and g.is_unique
    f = observations([d], pd.Series(1., index=g), None, {})[d]
    assert forecast(3, None, f, None, None) == "clock_change_day"
    assert f.meter.count() == slots
