"""Read-only view of the current quarter-hour MPC plans."""

import math

import numpy as np
import pandas as pd

from . import mpc
from .config import settings
from .optimization.dispatch import State, load_site, simulate

PUMPS = (2, 3, 4)


def _explain(plan, i, lock, air, without_heat, minimum, reserve_ok, prices, starts):
    """Describe the actual plan and constraints, without claiming unique solver motives."""
    on = bool(plan["compressor_on"][i])
    if lock:
        return "Minimum running time still applies." if on else "Minimum rest time still applies."
    if not on:
        if starts >= settings.max_cycles_per_day:
            return "The daily compressor start budget has been exhausted."
        if air[i] > settings.t_comfort_max:
            return "Above the comfort band. Heating would add heat and cannot cool the building."
        if air[i] < settings.t_comfort_min:
            return "Below the comfort band despite the schedule. Check lockouts, start limits and heating capacity."
        if minimum >= settings.t_comfort_min and reserve_ok:
            return "No heating needed to meet the modelled lower limit and midnight reserve."
        if prices[i] > np.median(prices):
            return "Temperature stays in range this interval. OFF avoids heating at an above-median price."
        return "Temperature stays in range this interval without active heating."
    if air[i] < settings.t_comfort_min:
        return "Heating is needed. The predicted temperature remains below the comfort band."
    if without_heat[i] < settings.t_comfort_min:
        return "Continuous OFF from the start would put this interval below the lower comfort limit."
    if minimum < settings.t_comfort_min:
        if prices[i] < np.median(prices):
            return "Heating at a below-median price before the continuous OFF forecast drops below the comfort limit."
        return "The continuous OFF forecast falls below the lower limit during this plan."
    if not reserve_ok:
        return "Continuous OFF would miss the midnight heat reserve."
    return "Heating selected in the cost and comfort optimisation with cycling constraints."


def _details(hp, plan, local, periods):
    n = len(local)
    arrays = {}
    for key in ("air_c", "outdoor_c", "power_kw", "price_eur_per_kwh"):
        arr = np.asarray(plan[key], dtype=float)
        if arr.shape != (n,) or not np.isfinite(arr).all():
            raise mpc.Unavailable("Incomplete temperature, power or price forecast")
        arrays[key] = arr
    air, outdoor = arrays["air_c"], arrays["outdoor_c"]
    power, prices = arrays["power_kw"], arrays["price_eur_per_kwh"]
    if not math.isclose(
        float(power.sum() * 0.25), plan["summary"]["optimized_energy_kwh"], abs_tol=1e-6
    ) or not math.isclose(float(power @ prices * 0.25), plan["summary"]["optimized_cost_eur"], abs_tol=1e-6):
        raise mpc.Unavailable("Schedule totals disagree with interval estimates")
    if (power < 0).any():
        raise mpc.Unavailable("Invalid power forecast")
    initial = State(**plan["initial"])
    site = load_site(hp)
    rc = site[1]
    _, no_heat = simulate(site, initial, outdoor, np.zeros(n), np.zeros(n))
    free = no_heat[1:, 0]
    target = float(plan["target_mean_c"])
    weighted = float(no_heat[-1] @ [rc.c_air, rc.c_mass] / (rc.c_air + rc.c_mass))
    if not np.isfinite([target, weighted, initial.air, initial.mass]).all():
        raise mpc.Unavailable("Invalid thermal state")
    reserve_ok = weighted >= target - 1e-6
    minimum = float(free.min())
    all_off = not any(plan["compressor_on"])
    warnings = list(plan["warnings"])
    if plan.get("mass_history_gap"):
        analysis_note = "Mass estimated across a gap in measured history."
    else:
        analysis_note = "Mass estimated from prior indoor measurements."
    if "indoor_spread_c" in plan:
        warnings.append(
            "Check individual room temperatures before following this building-level recommendation."
        )
    if any(p["state"] == "OFF" and p["duration_minutes"] >= 240 for p in periods):
        warnings.append(
            "Long OFF forecast. Room temperatures may differ from the model. Recheck at valid_until."
        )
    if (air > settings.t_comfort_max + settings.comfort_tolerance_c).any():
        warnings.append("Predicted overheating. Turning heating OFF does not provide active cooling.")
    if (air < settings.t_comfort_min - settings.comfort_tolerance_c).any():
        warnings.append("Predicted temperature below the comfort band. Review this plan.")
    analysis = dict(
        all_off=all_off,
        mass_note=analysis_note,
        initial_air_c=initial.air,
        initial_mass_c=initial.mass,
        indoor_spread_c=plan.get("indoor_spread_c"),
        comfort_band_c=[settings.t_comfort_min, settings.t_comfort_max],
        predicted_final_air_c=float(air[-1]),
        min_air_c=float(air.min()),
        max_air_c=float(air.max()),
        continuous_off_min_air_c=minimum,
        continuous_off_final_air_c=float(free[-1]),
        continuous_off_cooling_c_per_hour=float((initial.air - free[-1]) / (n * 0.25)),
        continuous_off_final_weighted_c=weighted,
        reserve_target_c=target,
        continuous_off_meets_reserve=bool(reserve_ok),
        cold_hours=plan["cold_hours"],
        hot_hours=plan["hot_hours"],
        reserve_shortfall_kwh_th=plan["shortfall_kwh_th"],
    )
    rooms = plan.get("room_control")
    if rooms:
        low = air + np.asarray(rooms["cold_offsets_c"])
        high = air + np.asarray(rooms["hot_offsets_c"])
        margins = np.asarray(rooms["margins_c"])
        analysis.update(
            rooms={
                k: v
                for k, v in rooms.items()
                if not isinstance(v, list) or k in ("temperatures_c", "ages_minutes")
            },
            meter_state=plan.get("meter_state"),
            room_cold_hours=float(np.sum(low < settings.t_comfort_min) * 0.25),
            room_hot_hours=float(np.sum(high > settings.t_comfort_max) * 0.25),
        )
        if analysis["room_cold_hours"] or analysis["room_hot_hours"]:
            warnings.append("At least one monitored room may fall outside the comfort band.")
        analysis["explanation"] = (
            "Room estimates share one heating command. The controller penalises the worst "
            "margin violation each interval and keeps the terminal reserve constraint."
        )
    elif all_off and minimum >= settings.t_comfort_min and reserve_ok and prices.min() >= 0:
        analysis["explanation"] = (
            f"With heating OFF, predicted air stays at or above {minimum:.2f} °C and the weighted "
            f"midnight temperature is {weighted:.2f} °C against a {target:.2f} °C target. "
            "Heating would increase consumption at non-negative prices. Standby still uses electricity."
        )
    else:
        analysis["explanation"] = (
            "The plan balances electricity cost, temperature, heat reserve and compressor limits. "
            "Continuous OFF is a thermal comparison and may violate equipment constraints."
        )
    if all_off and analysis["hot_hours"]:
        analysis[
            "explanation"
        ] += " Air is forecast above the upper limit for part or all of the plan. Heating cannot cool it."
    intervals = []
    previous, elapsed = initial.on, initial.elapsed
    starts = plan.get("starts_used", 0)
    for i, t in enumerate(local):
        on = bool(plan["compressor_on"][i])
        lock = on == previous and elapsed < (settings.min_on_time if on else settings.min_off_time)
        reason = _explain(plan, i, lock, air, free, minimum, reserve_ok, prices, starts)
        starts += int(on and not previous)
        elapsed = elapsed + 1 if on == previous else 1
        previous = on
        energy = float(power[i]) * 0.25
        intervals.append(
            dict(
                start=t.isoformat(),
                end=(t + mpc.STEP).isoformat(),
                state="ON" if on else "OFF",
                supply_c=plan["supply_c"][i] if on else None,
                indoor_end_c=float(air[i]),
                outdoor_c=float(outdoor[i]),
                price_eur_per_kwh=float(prices[i]),
                power_kw=float(power[i]),
                energy_kwh=energy,
                cost_eur=energy * float(prices[i]),
                reason=reason,
            )
        )
    if rooms:
        for i, row in enumerate(intervals):
            row.update(
                coldest_room_c=float(low[i]),
                warmest_room_c=float(high[i]),
                comfort_margin_c=float(margins[i]),
            )
            if low[i] < settings.t_comfort_min + margins[i] or high[i] > settings.t_comfort_max - margins[i]:
                row["reason"] = (
                    "Room limits or uncertainty allowance cannot all be met in this interval. Check individual rooms."
                )
            elif row["state"] == "ON":
                row["reason"] = "Heating scheduled with room margins, start limits and midnight reserve."
            else:
                row["reason"] = (
                    "Estimated rooms stay inside the buffered comfort band this interval without heating."
                )
    return dict(
        controller="rooms" if rooms else "current",
        intervals=intervals,
        analysis=analysis,
        warnings=warnings,
        indoor_observed_at=plan.get("indoor_observed_at"),
    )


def grouped_schedule(hp, plan, now):
    """Keep the original actions and supply targets, including across clock changes."""
    grid = mpc.horizon(now)
    expiry = grid[0] + mpc.STEP
    if (
        plan["heatpump_id"] != hp
        or plan["advisory_only"] is not True
        or pd.Timestamp(plan["valid_until"]) != expiry
    ):
        raise mpc.Unavailable("No matching plan for this quarter-hour")
    stamps, commands, supplies = (plan[k] for k in ("timestamps", "compressor_on", "supply_c"))
    if not len(stamps) == len(commands) == len(supplies) == len(grid):
        raise mpc.Unavailable("Incomplete schedule")

    periods = []
    previous = None
    local = grid.tz_convert(settings.timezone)
    for t, stamp, command, supply in zip(local, stamps, commands, supplies):
        if pd.Timestamp(stamp) != t or command not in (0, 1):
            raise mpc.Unavailable("Invalid schedule interval")
        if command:
            if (
                type(supply) not in (int, float)
                or not math.isfinite(supply)
                or not settings.supply_sp_min_c <= supply <= settings.supply_sp_max_c
            ):
                raise mpc.Unavailable("Invalid supply temperature")
        else:
            supply = None  # The solver also emits unused curve targets while OFF.
        action = ("ON" if command else "OFF", supply)
        if action != previous:
            periods.append(dict(start=t.isoformat(), state=action[0], supply_c=supply, duration_minutes=0))
            previous = action
        periods[-1]["end"] = (t + mpc.STEP).isoformat()
        periods[-1]["duration_minutes"] += 15

    # Disambiguate repeated local times when daylight saving ends.
    fmt = "%H:%M %z" if local[0].utcoffset() != local[-1].utcoffset() else "%H:%M"
    for period in periods:
        start, end = (pd.Timestamp(period[k]) for k in ("start", "end"))
        label = f"{start:{fmt}}–{end:{fmt}} · {period['state']}"
        if period["supply_c"] is not None:
            label += f" · {period['supply_c']:g} °C"
        period["label"] = label

    return dict(
        heatpump_id=hp,
        advisory_only=True,
        timezone=settings.timezone,
        valid_until=expiry.tz_convert(settings.timezone).isoformat(),
        price_source=plan["price_source"],
        summary=plan["summary"],
        periods=periods,
        **_details(hp, plan, local, periods),
    )


def read_schedules(pumps, controller="current"):
    now = pd.Timestamp.now(tz="UTC")
    schedules, unavailable = [], []
    for hp in pumps:
        try:
            plan = mpc.compute(hp, room_aware=True) if controller == "rooms" else mpc.latest(hp)
            schedules.append(grouped_schedule(hp, plan, now))
        except mpc.Unavailable as exc:
            unavailable.append(dict(heatpump_id=hp, reason=str(exc)))
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
            unavailable.append(dict(heatpump_id=hp, reason="MPC inputs, solver or schedule unavailable"))
    if pd.Timestamp.now(tz="UTC") >= now.floor("15min") + mpc.STEP:
        raise mpc.Unavailable("Quarter-hour changed while reading. Retry.")
    return schedules, unavailable
