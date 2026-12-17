import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import actuator, mpc
from src.advisory_schedule import grouped_schedule
from src.api.main import app

URL = "/optimize/schedule"
AUTH = {"X-MPC-Key": "example"}
START = pd.Timestamp("2026-12-01 22:30", tz="Europe/Athens")


def plan(hp, now):
    grid = mpc.horizon(now)
    return dict(
        heatpump_id=hp,
        advisory_only=True,
        valid_until=(grid[0] + mpc.STEP).isoformat(),
        timestamps=grid.tz_convert("Europe/Athens").astype(str).tolist(),
        compressor_on=[0] * len(grid),
        supply_c=[36] * len(grid),
        warnings=["check"],
        air_c=[21.0] * len(grid),
        outdoor_c=[5.0] * len(grid),
        power_kw=[0.12] * len(grid),
        price_eur_per_kwh=[0.2] * len(grid),
        target_mean_c=20.0,
        hot_hours=0,
        cold_hours=0,
        shortfall_kwh_th=0.0,
        initial=dict(air=21.0, mass=21.0, on=False, elapsed=8),
        summary={
            "status": "experimental",
            "optimized_energy_kwh": 0.03 * len(grid),
            "optimized_cost_eur": 0.006 * len(grid),
        },
        price_source="HEnEx MCP",
    )


def test_groups_without_losing_temperature_changes():
    raw = plan(3, START)
    raw.update(compressor_on=[0, 0, 1, 1, 1, 0], supply_c=[33, 34, 36, 36, 35, 35])
    result = grouped_schedule(3, raw, START)
    periods = result["periods"]
    assert [p["label"] for p in periods] == [
        "22:30–23:00 · OFF",
        "23:00–23:30 · ON · 36 °C",
        "23:30–23:45 · ON · 35 °C",
        "23:45–00:00 · OFF",
    ]
    assert [p["duration_minutes"] for p in periods] == [30, 30, 15, 15]
    assert [p["supply_c"] for p in periods] == [None, 36, 35, None]
    assert result["valid_until"] == "2026-12-01T22:45:00+02:00"
    assert periods[-1]["end"] == "2026-12-02T00:00:00+02:00"
    assert raw["supply_c"][0] == 33


@pytest.mark.parametrize("date,minutes", [("2026-03-29", 1380), ("2026-10-25", 1500)])
def test_clock_change(date, minutes):
    start = pd.Timestamp(date, tz="Europe/Athens")
    periods = grouped_schedule(2, plan(2, start), start)["periods"]
    assert len(periods) == 1 and periods[0]["duration_minutes"] == minutes
    assert "+0200" in periods[0]["label"] and "+0300" in periods[0]["label"]


@pytest.mark.parametrize("bad", ["gap", "missing", "temperature", "wrong_pump", "expired"])
def test_bad_plan_is_rejected(bad):
    raw = plan(4, START)
    if bad == "gap":
        raw["timestamps"][1] = raw["timestamps"][0]
    elif bad == "missing":
        raw["supply_c"].pop()
    elif bad == "temperature":
        raw["compressor_on"][0] = 1
        raw["supply_c"][0] = float("nan")
    elif bad == "wrong_pump":
        raw["heatpump_id"] = 2
    else:
        raw["valid_until"] = START.isoformat()
    with pytest.raises(mpc.Unavailable):
        grouped_schedule(4, raw, START)


def test_api_is_read_only_and_tolerates_missing_pump(monkeypatch, tmp_path):
    monkeypatch.setenv("MPC_API_KEY", "example")
    monkeypatch.setattr(mpc, "ROOT", tmp_path)
    monkeypatch.setattr(actuator, "run", lambda *a, **k: pytest.fail("No control"))
    monkeypatch.setattr(mpc, "compute", lambda *a, **k: pytest.fail("Cache only"))
    client = TestClient(app)
    assert client.get(URL).status_code == 401
    assert client.get(URL + "/3", headers={"X-MPC-Key": "invalid"}).status_code == 401
    assert client.get(URL + "/1", headers=AUTH).status_code == 400
    assert client.get(URL, headers=AUTH).status_code == 503
    assert client.get(URL + "/2", headers=AUTH).status_code == 503
    available = {2, 3, 4}

    def latest(hp):
        if hp not in available:
            raise mpc.Unavailable("Expired MPC result")
        return plan(hp, pd.Timestamp.now(tz="UTC"))

    monkeypatch.setattr(mpc, "latest", latest)
    for hp in sorted(available):
        res = client.get(f"{URL}/{hp}", headers=AUTH)
        assert res.status_code == 200 and res.headers["cache-control"] == "no-store"
        item = res.json()
        assert item["heatpump_id"] == hp and item["advisory_only"] and "check" in item["warnings"]
        assert item["periods"][0]["supply_c"] is None
    assert len(client.get(URL, headers=AUTH).json()["schedules"]) == 3
    available.remove(2)
    result = client.get(URL, headers=AUTH).json()
    assert [p["heatpump_id"] for p in result["schedules"]] == [3, 4]
    assert result["unavailable"] == [{"heatpump_id": 2, "reason": "Expired MPC result"}]


@pytest.mark.parametrize("hp", [2, 3, 4])
def test_interval_financials_and_actions(hp):
    raw = plan(hp, START)
    raw.update(
        compressor_on=[0, 0, 1, 1, 1, 1],
        supply_c=[30, 35, 36, 36, 35, 35],
        power_kw=[0.1, 0.1, 1, 1, 0.85, 0.85],
        price_eur_per_kwh=[0.2, 0.2, -0.1, 0.3, 0.2, 0.4],
    )
    raw["summary"].update(
        optimized_energy_kwh=sum(raw["power_kw"]) / 4,
        optimized_cost_eur=sum(p * c / 4 for p, c in zip(raw["power_kw"], raw["price_eur_per_kwh"])),
    )
    view = grouped_schedule(hp, raw, START)
    slots = view["intervals"]
    assert len(slots) == 6 and len(view["periods"]) == 3
    assert [s["supply_c"] for s in slots] == [None, None, 36, 36, 35, 35]
    assert slots[2]["cost_eur"] == pytest.approx(-0.025)
    assert slots[0]["energy_kwh"] == pytest.approx(0.025)
    assert sum(s["cost_eur"] for s in slots) == pytest.approx(
        sum(p * c / 4 for p, c in zip(raw["power_kw"], raw["price_eur_per_kwh"]))
    )
    assert all(s["reason"] and s["outdoor_c"] == 5 and s["indoor_end_c"] == 21 for s in slots)
    assert "Minimum running" in slots[3]["reason"]
    assert all(a["end"] == b["start"] for a, b in zip(slots, slots[1:]))
    assert not view["analysis"]["all_off"]


def test_overheating_is_disclosed_and_missing_forecasts_fail_closed():
    raw = plan(2, START)
    raw["air_c"] = [23.9] * 6
    raw["hot_hours"] = 1.5
    output = grouped_schedule(2, raw, START)
    assert output["analysis"]["hot_hours"] == 1.5
    assert "cannot cool" in output["intervals"][0]["reason"]
    assert any("overheating" in s for s in output["warnings"])
    raw["outdoor_c"].pop()
    with pytest.raises(mpc.Unavailable):
        grouped_schedule(2, raw, START)


def test_room_query_keeps_cache_untouched(monkeypatch, tmp_path):
    monkeypatch.setenv("MPC_API_KEY", "example")
    monkeypatch.setattr(mpc, "ROOT", tmp_path)
    monkeypatch.setattr(actuator, "run", lambda *a, **k: pytest.fail("No control"))
    monkeypatch.setattr(mpc, "latest", lambda *a: pytest.fail("No cached plans"))

    def calculate(hp, *, room_aware):
        assert room_aware
        p = plan(hp, pd.Timestamp.now(tz="UTC"))
        n = len(p["air_c"])
        p.update(room_control=dict(cold_offsets_c=[-2.5]*n, hot_offsets_c=[2.5]*n,
                                   margins_c=[0.35]*n, room_count=2, conflicting_slots=n))
        return p

    monkeypatch.setattr(mpc, "compute", calculate)
    client = TestClient(app)
    assert client.get(URL+"?controller=rooms").status_code == 401
    assert client.get(URL+"?controller=unknown", headers=AUTH).status_code == 422
    response = client.get(URL+"?controller=rooms", headers=AUTH)
    assert response.status_code == 200
    items = response.json()["schedules"]
    assert len(items) == 3
    for item in items:
        assert item["controller"] == "rooms" and item["advisory_only"]
        assert item["analysis"]["rooms"]["room_count"] == 2
        assert item["intervals"][0]["coldest_room_c"] == 18.5
        assert item["intervals"][0]["warmest_room_c"] == 23.5
        assert item["intervals"][0]["comfort_margin_c"] == .35
    assert not list(tmp_path.iterdir())
