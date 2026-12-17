"""Chronological season replay: Mamba or weather-compensation curve against binary dispatch with a heat reserve."""
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from ..models.baseline import predict
from ..config import settings
from .validation import observations, forecast
from .dispatch import State, carry, load_site, schedule, simulate

STEP = .25


def _discomfort(air):
    tol = settings.comfort_tolerance_c
    return (STEP*float(np.sum(air < settings.t_comfort_min-tol)),
            STEP*float(np.sum(air > settings.t_comfort_max+tol)))


def replay(hp: int, days, price: Dict[pd.Timestamp, np.ndarray], weather: Dict[pd.Timestamp, np.ndarray],
           tin0: float, setpoint_model=None, site=None, *, baseline="mamba", history=None, frames=None, issues=None, predictor=None) -> Tuple[list, dict]:
    """Replay consecutive days with each policy carrying its own indoor and compressor state.

    A day with missing inputs or a solver failure restarts both policies from the initial temperature.
    Plan and evaluation share the same outdoor series, so results are model comparisons, not measured savings.
    """
    site = site or load_site(hp)
    fresh = lambda: State(tin0, tin0, False, settings.min_off_time)
    base_state = dispatch_state = None
    previous = None
    rows, failed = [], {}
    if frames is None:
        frames = observations(days, history, None, price)
    if issues is None:
        issues = {}
    for day in days:
        frame = frames[day]
        error = forecast(hp, history, frame, weather[day], predictor or predict) if day in weather else "weather_unavailable"
        if error:
            issues[str(day.date())] = error
        if day not in price or day not in weather:
            base_state = dispatch_state = previous = None
            continue
        if previous is None or day != previous+pd.Timedelta(days=1) or base_state is None:
            base_state, dispatch_state = fresh(), fresh()
        out, cost = weather[day], price[day]
        if baseline == "heating_curve":
            supply = setpoint_model.quantise(setpoint_model.heating_curve(out), settings.supply_sp_step_c,
                                             settings.supply_sp_min_c, settings.supply_sp_max_c)
            base_power, base_traj = simulate(site, base_state, out, supply)
        elif baseline == "mamba":
            if error:
                failed[f"{day.date()}#hp{hp}"] = error
                base_state = dispatch_state = previous = None
                continue
            base_power = frame.mamba.to_numpy()
            el, thermal = site
            a, b = thermal.matrices()
            base_traj = np.empty((97, 2))
            base_traj[0] = base_state.air, base_state.mass
            for i, t in enumerate(out):
                base_traj[i+1] = a @ base_traj[i] + b @ [t, max(0., base_power[i]-el.idle), 1.]
        else:
            raise ValueError("Unknown seasonal baseline")
        try:
            plan = schedule(site, dispatch_state, out, cost, reserve=True)
        except (RuntimeError, ValueError) as exc:
            failed[f"{day.date()}#hp{hp}"] = f"dispatch failed: {exc}"
            base_state = dispatch_state = previous = None
            continue
        commands = np.array(plan["compressor_on"])
        power, traj = simulate(site, dispatch_state, out, np.array(plan["supply_c"]), commands)
        frame["optimized"], frame["air"], frame["baseline_air"] = power, traj[1:, 0], base_traj[1:, 0]
        base_cold, base_hot = _discomfort(base_traj[1:, 0])
        cold, hot = _discomfort(traj[1:, 0])
        rows.append(dict(
            date=day, tout_avg_c=float(np.mean(out)),
            base_eur=STEP*float(cost @ base_power), opt_eur=STEP*float(cost @ power),
            base_kwh=STEP*float(base_power.sum()), opt_kwh=STEP*float(power.sum()),
            base_cold_h=base_cold, base_hot_h=base_hot, opt_cold_h=cold, opt_hot_h=hot,
            starts=plan["starts"], on_h=STEP*float(commands.sum()),
            reserve_shortfall_kwh_th=plan["shortfall_kwh_th"], optimal=plan["solver_status"] == 0))
        base_state = State(float(base_traj[-1, 0]), float(base_traj[-1, 1]), False, settings.min_off_time)
        dispatch_state = carry(dispatch_state, commands, traj[-1])
        previous = day
    return rows, failed
