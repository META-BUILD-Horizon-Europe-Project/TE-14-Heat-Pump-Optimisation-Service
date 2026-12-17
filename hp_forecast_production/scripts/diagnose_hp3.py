"""Read-only HP 3 capacity sensitivity. Run as python -m scripts.diagnose_hp3."""
from dataclasses import replace
import json

import numpy as np
import pandas as pd

from src.api.main import service
from src.config import settings
from src.data.weather import day_grid
from src.mpc import power_history
from src.optimization.dispatch import load_site, State, schedule


def diagnose(start="2026-12-01", end="2026-12-16"):
    days = pd.date_range(start, end)
    prices = service._season_prices(days, False, {})
    if len(prices) != len(days):
        raise ValueError("Requires complete HEnEx coverage and 96-slot days")
    weather = service.weather.get(settings.default_latitude, settings.default_longitude, days[0],
                                  days=len(days), allow_fallback=False).series
    outside = [weather.reindex(day_grid(day)).to_numpy() for day in days]
    el, thermal = load_site(3)
    first, last = days[0].tz_localize(settings.timezone), days[-1].tz_localize(settings.timezone)
    meter = power_history(service.client, service.site(3), first, last).reindex(
        pd.date_range(first, periods=len(days)*96, freq="15min"))
    if not np.isfinite(meter).all() or (meter < 0).any():
        raise ValueError("Incomplete meter history")
    active = meter[meter > el.threshold]
    modeled = np.concatenate([el.active(el.supply(t), t) for t in outside])
    result = dict(start=start, end=end, measured_on_hours=len(active)/4, measured_active_kw=active.mean(),
                  measured_idle_kw=meter[meter <= el.threshold].mean(), modeled_active_kw=modeled.mean(),
                  modeled_idle_kw=el.idle, assumed_cop=thermal.cop,
                  modeled_active_heat_kw=(modeled.mean()-el.idle)*thermal.cop,
                  steady_heat_at_21c_kw=(21-np.mean(outside))/thermal.r_out-thermal.gains_kw)
    # Sensitivities are isolated counterfactuals, never persisted to the calibration.
    for name, reserve, factor in [("default", True, 1.), ("no_reserve", False, 1.),
                                  ("plus_20pct_heat", True, 1.2)]:
        state = State(21., 21., False, settings.min_off_time)
        plans = []
        for day, t in zip(days, outside):
            plan = schedule((el, replace(thermal, cop=thermal.cop*factor)), state, t, prices[day], reserve)
            state = State(**plan["end_state"])
            plans.append(plan)
        result[name] = dict(on_hours=sum(sum(p["compressor_on"]) for p in plans)/4,
                            end_mass_c=state.mass, end_air_c=state.air,
                            cost_eur=sum(p["cost_eur"] for p in plans),
                            cold_hours=sum(p["cold_hours"] for p in plans),
                            reserve_shortfall_days=[str(d.date()) for d, p in zip(days, plans)
                                                    if reserve and p["shortfall_kwh_th"] > 1e-5])
    return result


if __name__ == "__main__":
    print(json.dumps(diagnose(), indent=2))
