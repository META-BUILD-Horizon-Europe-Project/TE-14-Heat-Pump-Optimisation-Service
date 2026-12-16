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
    rows, failed = replay(3, days, price, weather, 21., SetpointModel.load_for(3)[0])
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
    rows, failed = replay(3, days, price, weather, 21., SetpointModel.load_for(3)[0])
    assert [r["date"] for r in rows] == [days[1]] and list(failed) == ["2026-12-01#hp3"]


def test_winter_season_endpoint(monkeypatch):
    from src.api.main import app, service
    days = list(pd.date_range("2026-12-01", periods=2))
    price, weather = _inputs(days)
    seen = []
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
    assert seen == [True] and out["buildings"]["heatpump_ids"] == [3]
    assert out["period"]["total_days_analyzed"] == 2 and len(out["daily"]) == 2
    assert out["metadata"]["price_source"] == "ZENITH predictions"
    assert out["cost_totals"]["baseline_total_eur"] > 0
    assert client.post("/optimize/winter-season", json=dict(body, heatpump_ids=[1])).status_code == 422
    assert client.post("/optimize/winter-season", json=dict(body, power_mode="free")).status_code == 422
    assert client.post("/optimize/winter-season", json=dict(body, comfort_min_c=17)).status_code == 400
    assert client.post("/optimize/winter-season", json={"start_date": "2026-10-01", "end_date": "2027-04-30"}).status_code == 400
