import json

import numpy as np
import pandas as pd
import pytest

from scripts.calibrate_rc2 import prepare, windows, rollout
from src.optimization.rc2 import RC2Params
from src.optimization.thermal import ThermalModel, load_thermal_params, thermal_params_dict
from src.optimization.planner import plan_day, realise
from src.optimization.setpoint import SetpointModel

P = RC2Params(6., 1., 2., 15., .6)


def test_rc2_equilibrium_stability_and_positive_response():
    model = ThermalModel(P)
    assert np.max(np.abs(np.linalg.eigvals(P.matrices()[0]))) < 1
    assert np.all(model.G >= 0)
    np.testing.assert_array_equal(np.triu(model.G, 1), 0.)
    # Constant equilibrium at outdoor + R_out * (heat + internal gains).
    expected = 8. + P.r_out*(.5*P.cop + P.gains_kw)
    np.testing.assert_allclose(model.simulate(np.full(96, .5), expected, np.full(96, 8.)), expected)
    with pytest.raises(ValueError):
        ThermalModel(RC2Params(0., 1., 2., 15., .6))


def test_rc2_planner_matches_recursion_and_batch(tmp_path):
    path = tmp_path / "params.json"
    path.write_text(json.dumps({"3": thermal_params_dict(P)}))
    assert load_thermal_params(3, path) == P
    idx = pd.date_range("2026-01-01", periods=96, freq="15min")
    out = np.linspace(2., 12., 96)
    model = SetpointModel()
    plan = plan_day(idx, np.linspace(100., 40., 96), out, 21., P, model, force_optimisation=True)
    power, air = realise(plan.setpoint, 21., out, P, model)
    np.testing.assert_allclose(power, plan.power)
    np.testing.assert_allclose(air, ThermalModel(P).simulate(power, 21., out))
    batch = dict(power=power[None, :], outdoor=out[None, :], initial=np.array([21.]))
    np.testing.assert_allclose(air[1:], rollout(P, batch)[0])


def test_window_has_real_endpoint_no_power_gaps_and_no_future_initial_reading():
    grid = pd.date_range("2026-01-01", periods=97, freq="15min")
    net = pd.DataFrame(dict(timestamp=grid[::4], temperature=20.))
    sensor = pd.DataFrame(dict(timestamp=grid[::4], outside_temperature=5.))
    meter = pd.DataFrame(dict(timestamp=grid[:-1], avgPower=500.))
    frame = prepare(net, sensor, meter)
    days = windows(frame, "2026-01-01", "2026-01-03")
    assert days["target"].shape == (1, 96)
    assert np.isfinite(days["target"]).sum() == 24
    for pos, col in [(96, "air"), (1, "kw")]:
        broken = frame.copy()
        broken.loc[frame.index[pos], col] = np.nan
        with pytest.raises(ValueError):
            windows(broken, "2026-01-01", "2026-01-03")
    net.loc[0, "timestamp"] += pd.Timedelta(minutes=1)
    assert pd.isna(prepare(net, sensor, meter).air.iloc[0])
