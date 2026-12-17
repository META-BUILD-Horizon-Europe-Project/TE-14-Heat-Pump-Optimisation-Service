import numpy as np
import pandas as pd
import pytest
from src import actuator, mpc, advisory_schedule
from src.optimization.room_control import meter_state, room_limits
from src.optimization.dispatch import State, load_site, schedule


@pytest.mark.parametrize("hp", [2, 3, 4])
def test_room_envelope(hp):
    site = load_site(hp)
    init = State(21.0, 21.0, False, 5)
    state, kwargs, info = room_limits(hp, site[1], init, [17, 25, 20], [0, 30, 91], 8)
    assert state.air == 21 and info["missing_rooms"] == 1
    assert info["conflicting_slots"] and info["margins_c"][-1] > info["margin_c"]
    assert info["cold_offsets_c"][0] < info["cold_offsets_c"][-1] < 0
    result = schedule(site, state, np.full(8, 5.0), np.full(8, 0.2), rolling=True, target_c=20, **kwargs)
    assert len(result["air_c"]) == 8
    with pytest.raises(ValueError):
        room_limits(hp, site[1], init, [20, 24], [91, -5], 8)


def test_hysteresis():
    el, _ = load_site(2)
    times = pd.date_range("2026-12-01", periods=6, freq="15min", tz="UTC")
    s = pd.Series([el.idle, el.threshold + 1, el.idle, el.threshold + 1, el.idle, el.idle], index=times)
    on, _, _, info = meter_state(el, s.iloc[:3], times[0])
    assert on and info["status"] == "uncertain"
    on, age, starts, info = meter_state(el, s, times[0])
    assert not on and age == 1 and starts == 1 and info["status"] == "inactive"
    with pytest.raises(ValueError):
        meter_state(el, s * float("nan"), times[0])


def test_manual_only(monkeypatch):
    def calculate(hp, room_aware):
        assert room_aware
        return {"room_control": {}, "heatpump_id": hp}

    monkeypatch.setattr(mpc, "compute", calculate)
    monkeypatch.setattr(advisory_schedule, "grouped_schedule", lambda hp, plan, now: plan)
    results, errors = advisory_schedule.read_schedules([2, 3, 4], "rooms")
    assert not errors and len(results) == 3
    assert all("advice only" in actuator.usable(x, x["heatpump_id"]) for x in results)
