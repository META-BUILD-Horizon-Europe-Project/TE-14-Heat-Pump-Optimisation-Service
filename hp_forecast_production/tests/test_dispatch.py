"""MILP command, handover, thermal and API invariants."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.config import settings
from src.optimization.dispatch import State, carry, load_site, schedule, simulate


def test_idle_billed_but_no_compressor_heat():
    site = load_site(3)
    el, rc = site
    x = State(21., 20., False, 4)
    power, temp = simulate(site, x, [5.], np.array([40.]), [0])
    a, b = rc.matrices()
    np.testing.assert_allclose(temp[1], a @ [21., 20.] + b @ [5., 0., 1.])
    assert power[0] == pytest.approx(el.idle)
    assert el.active(40., 5.) > el.idle > 0


@pytest.mark.parametrize("initially_on", [True, False])
def test_command_boundaries_and_daily_starts(monkeypatch, initially_on):
    monkeypatch.setattr(settings, "min_on_time", 7)
    monkeypatch.setattr(settings, "min_off_time", 5)
    monkeypatch.setattr(settings, "max_cycles_per_day", 2)
    site = load_site(4)
    state = State(20., 20., initially_on, 1)
    for _ in range(2):
        price = np.tile(np.repeat([-.1, .5], 4), 12)
        plan = schedule(site, state, np.full(96, 7.), price)
        assert plan["starts"] <= 2
        on, age = state.on, state.elapsed
        for bit in plan["compressor_on"]:
            if bit != on:
                assert age >= (7 if on else 5)
                age = 0
            on, age = bit, age+1
        state = State(**plan["end_state"])
        assert (state.on, state.elapsed) == (on, age)
        assert plan["cost_eur"] == pytest.approx(.25 * price @ plan["power_kw"])


def test_storage_constraint_and_impossible_target():
    site = load_site(3)
    x = State(21., 21., False, 4)
    weather = np.full(96, 6.)
    price = np.full(96, .3)
    free = schedule(site, x, weather, price, reserve=False)
    guarded = schedule(site, x, weather, price)
    assert free["shortfall_kwh_th"] > .01
    assert guarded["shortfall_kwh_th"] < 1e-5
    cold = schedule(site, x, np.full(96, -15.), price)
    assert cold["shortfall_kwh_th"] > 0
    assert sum(cold["compressor_on"]) == 96


def test_realised_state_handover_overrides_forecast():
    site = load_site(3)
    state = State(20., 20., True, 12)
    plan = schedule(site, state, np.full(96, 5.), np.full(96, .1))
    commands = plan["compressor_on"]
    _, trajectory = simulate(site, state, np.zeros(96), plan["supply_c"], commands)
    nxt = carry(state, commands, trajectory[-1])
    assert nxt.air < plan["end_state"]["air"]
    assert nxt.mass < plan["end_state"]["mass"]
    assert nxt.elapsed == plan["end_state"]["elapsed"]


@pytest.mark.parametrize("hp", [2,3,4])
def test_advisory_dispatch_api(hp):
    from src.api.main import app
    client = TestClient(app)
    req = dict(heatpump_id=hp, initial=dict(air=21.,mass=21.,on=False,elapsed=4),
               outdoor_c=[5.]*96, price_eur_per_kwh=[.1]*96)
    response = client.post("/optimize/dispatch", json=req)
    assert response.status_code == 200
    data = response.json()
    assert data["advisory_only"] and len(data["compressor_on"]) == 96
    assert data["reserve_enabled"] and data["heatpump_id"] == hp
    req["outdoor_c"].pop()
    assert client.post("/optimize/dispatch", json=req).status_code == 422
