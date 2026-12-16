"""
Day-ahead planner: baseline -> optimise -> power-to-setpoint -> closed-loop verification.

The schedule that is *returned* (and costed) is the one the heat pump will actually run:
the setpoints are quantised to the controller resolution and pushed back through the
physical setpoint model and the thermal model, so cost, energy and comfort KPIs describe
the realised plan, not the idealised power profile.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import settings
from ..utils.logger import get_logger
from .optimizer import N_STEPS, HeatPumpOptimizer, PowerPlan
from .setpoint import SetpointModel
from .thermal import advance, STEP_H, ThermalParams

logger = get_logger(__name__)

HEATING_MONTHS = {10, 11, 12, 1, 2, 3, 4}
BOUND_ITERATIONS = 3
REPAIR_MAX_ITER = 300
REPAIR_WINDOW_BLOCKS = 2  # blocks before a violation that may be adjusted


@dataclass
class DayPlan:
    index: pd.DatetimeIndex
    price: np.ndarray
    outdoor_temp: np.ndarray
    baseline_power: np.ndarray
    baseline_setpoint: Optional[np.ndarray]
    baseline_tin: np.ndarray  # N+1
    planned_power: np.ndarray  # optimiser output
    power: np.ndarray  # realised through setpoints
    setpoint: np.ndarray  # quantised supply-water setpoints
    tin: np.ndarray  # N+1, realised
    kpis: Dict = field(default_factory=dict)
    diagnostics: Dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


def realise(
    setpoint: np.ndarray, tin0: float, tout: np.ndarray, thermal: ThermalParams, model: SetpointModel
):
    """Closed-loop forward simulation: setpoint -> power (depends on Tin) -> Tin."""
    n = len(setpoint)
    tin = np.empty(n + 1)
    tin[0] = tin0
    mass = tin0
    power = np.empty(n)
    for t in range(n):
        power[t] = float(model.power(setpoint[t], tout[t], tin[t]))
        tin[t + 1], mass = advance(thermal, tin[t], mass, tout[t], power[t])
    return power, tin


def heating_curve_baseline(tin0, tout, thermal: ThermalParams, model: SetpointModel):
    """What the existing weather-compensated controller would do (the 'no demand-response' reference)."""
    sp = SetpointModel.quantise(
        model.heating_curve(tout), settings.supply_sp_step_c, settings.supply_sp_min_c, settings.supply_sp_max_c
    )
    power, tin = realise(sp, tin0, tout, thermal, model)
    return sp, power, tin


def _block_mean(values: np.ndarray, hold: int) -> np.ndarray:
    m = int(np.ceil(len(values) / hold))
    pad = m * hold - len(values)
    padded = np.concatenate([values, np.full(pad, values[-1])]) if pad else values
    return padded.reshape(m, hold).mean(axis=1)


def _expand(per_block: np.ndarray, hold: int, n: int) -> np.ndarray:
    return np.repeat(per_block, hold)[:n]


def _repair(sp_b, hold, tin0, tout, price, optimizer, thermal, model, unavoidable_high=None):
    """Greedy comfort repair of the quantised block setpoints (raise the cheapest / lower the dearest block)."""
    step, lo, hi = settings.supply_sp_step_c, settings.supply_sp_min_c, settings.supply_sp_max_c
    n = len(tout)
    price_b = _block_mean(price, hold)
    sp_b = sp_b.copy()
    adjustments = 0
    for _ in range(REPAIR_MAX_ITER):
        _, tin = realise(_expand(sp_b, hold, n), tin0, tout, thermal, model)
        t = tin[1:]
        too_high = t > optimizer.T_MAX + optimizer.tol
        if unavoidable_high is not None:
            too_high &= ~unavoidable_high
        low = np.where(t < optimizer.T_MIN - optimizer.tol)[0]
        high = np.where(too_high)[0]
        if len(low):
            j = int(low[0]) // hold
            window = [k for k in range(max(0, j - REPAIR_WINDOW_BLOCKS), j + 1) if sp_b[k] + step <= hi + 1e-9]
            if not window:
                break
            sp_b[min(window, key=lambda b: price_b[b])] += step
        elif len(high):
            j = int(high[0]) // hold
            window = [k for k in range(max(0, j - REPAIR_WINDOW_BLOCKS), j + 1) if sp_b[k] - step >= lo - 1e-9]
            if not window:
                break
            sp_b[max(window, key=lambda b: price_b[b])] -= step
        else:
            break
        adjustments += 1
    return sp_b, adjustments


def _waking_mask(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((index.hour >= settings.waking_hour_start) & (index.hour < settings.waking_hour_end))


def plan_day(
    index: pd.DatetimeIndex,
    price: np.ndarray,
    tout: np.ndarray,
    tin0: float,
    thermal: ThermalParams,
    setpoint_model: SetpointModel,
    baseline_power: Optional[np.ndarray] = None,
    baseline_source: str = "heating_curve",
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
    power_mode: str = "achievable",
    p_max_kw: Optional[float] = None,
    force_optimisation: bool = False,
    hold_intervals: Optional[int] = None,
) -> DayPlan:
    """Optimise one day (96 x 15 min) and return the realised, verified plan."""
    n = len(index)
    if n != N_STEPS:
        raise ValueError(f"Expected {N_STEPS} 15-min intervals, got {n}")
    price, tout = np.asarray(price, float), np.asarray(tout, float)
    if not (np.all(np.isfinite(price)) and np.all(np.isfinite(tout))):
        raise ValueError("Price and outdoor-temperature series must be finite")
    if not np.isfinite(tin0):
        raise ValueError("Initial indoor temperature must be finite")

    optimizer = HeatPumpOptimizer(thermal, t_min, t_max, n)
    sp_lo, sp_hi, step = settings.supply_sp_min_c, settings.supply_sp_max_c, settings.supply_sp_step_c
    warnings: List[str] = []

    # ---- baseline ---------------------------------------------------------
    hc_sp, hc_power, hc_tin = heating_curve_baseline(tin0, tout, thermal, setpoint_model)
    if baseline_power is None:
        baseline_power, baseline_tin, baseline_sp = hc_power, hc_tin, hc_sp
        baseline_source = "heating_curve"
    else:
        baseline_power = np.clip(np.asarray(baseline_power, float), 0.0, None)
        baseline_tin = optimizer.simulate_temperature(baseline_power, tin0, tout)
        baseline_sp = None

    # ---- heating-season guard --------------------------------------------
    month = int(index[0].month)
    bypass = (month not in HEATING_MONTHS) and not force_optimisation
    if bypass:
        planned = baseline_power.copy()
        sp_out = baseline_sp if baseline_sp is not None else hc_sp
        power, tin = realise(sp_out, tin0, tout, thermal, setpoint_model)
        plan = PowerPlan(planned, baseline_tin, float(STEP_H * price @ planned), float(STEP_H * planned.sum()),
                         0, 0.0, "bypassed_non_heating_season")
        mode = f"bypassed (non-heating season, month={month})"
        adjustments = 0
        warnings.append("Non-heating season: the schedule follows the existing heating curve and comfort is not "
                        "evaluated (the thermal model covers heating only).")
    else:
        # ---- bounds: what the HP can deliver through its setpoint ----------
        hold = settings.setpoint_hold_intervals if hold_intervals is None else max(1, int(hold_intervals))
        if power_mode == "free":
            lo, hi = np.zeros(n), np.full(n, p_max_kw or settings.p_max_kw)
            plan = optimizer.plan(tin0, tout, price, baseline_power, lo, hi, hold)
        else:
            tin_nom = np.full(n, 0.5 * (optimizer.T_MIN + optimizer.T_MAX))
            plan = None
            for _ in range(BOUND_ITERATIONS):
                lo, hi = setpoint_model.power_range(tout, tin_nom, sp_lo, sp_hi)
                plan = optimizer.plan(tin0, tout, price, baseline_power, lo, hi, hold)
                new_nom = plan.tin[:-1]
                converged = np.max(np.abs(new_nom - tin_nom)) < 0.05
                tin_nom = new_nom
                if converged:
                    break
        planned = plan.power

        # ---- power -> setpoint (per block), quantise, verify, repair ---------
        q_b = _block_mean(planned, hold)
        sp_cont_b = setpoint_model.invert(q_b, _block_mean(tout, hold), _block_mean(plan.tin[:-1], hold), sp_lo, sp_hi)
        sp_b = setpoint_model.quantise(sp_cont_b, step, sp_lo, sp_hi)
        sp_b, adjustments = _repair(sp_b, hold, tin0, tout, price, optimizer, thermal, setpoint_model,
                                    plan.unavoidable_high)
        sp_out = _expand(sp_b, hold, n)
        power, tin = realise(sp_out, tin0, tout, thermal, setpoint_model)
        mode = "full"
        warnings.extend(plan.warnings)

    # ---- KPIs on the realised schedule -------------------------------------
    cost = float(STEP_H * price @ power)
    base_cost = float(STEP_H * price @ baseline_power)
    base_energy, energy = float(STEP_H * baseline_power.sum()), float(STEP_H * power.sum())
    savings = base_cost - cost
    if bypass:  # heating-only thermal model: comfort is not evaluated outside the heating season
        viol, worst, base_viol, viol_waking, overheat = 0, 0.0, 0, 0, 0
    else:
        mask = plan.unavoidable_high
        viol, worst = optimizer.comfort_stats(tin, mask)
        base_viol, _ = optimizer.comfort_stats(baseline_tin, mask)
        high = np.maximum(tin[1:] - optimizer.T_MAX, 0.0)
        high = np.where(mask, 0.0, high) if mask is not None else high
        excess = np.maximum(optimizer.T_MIN - tin[1:], 0.0) + high
        viol_waking = int(np.sum((excess > optimizer.tol) & _waking_mask(index)))
        overheat = int(mask.sum()) if mask is not None else 0

    p_reach_lo, p_reach_hi = setpoint_model.power_range(tout, tin[:-1], sp_lo, sp_hi)
    kpis = {
        "optimization_mode": mode,
        "baseline_source": baseline_source,
        "baseline_avg_kw": float(baseline_power.mean()),
        "forecasted_cost_eur": cost,
        "baseline_cost_eur": base_cost,
        "cost_saving_eur": savings,
        "cost_saving_pct": float(100.0 * savings / base_cost) if base_cost > 1e-9 else 0.0,
        "energy_kwh": energy,
        "baseline_energy_kwh": base_energy,
        "energy_change_pct": float(100.0 * (energy - base_energy) / base_energy) if base_energy > 1e-9 else 0.0,
        "avg_price_paid_eur_per_kwh": float(cost / energy) if energy > 1e-9 else 0.0,
        "baseline_avg_price_paid_eur_per_kwh": float(base_cost / base_energy) if base_energy > 1e-9 else 0.0,
        "comfort_violations": viol,
        "comfort_violations_waking_hours": viol_waking,
        "baseline_comfort_violations": base_viol,
        "unavoidable_overheating_intervals": overheat,
        "max_comfort_excursion_c": worst,
        "setpoint_changes": int(np.sum(np.abs(np.diff(sp_out)) > 1e-9)),
    }
    diagnostics = {
        "optimizer": plan.method,
        "optimality_gap_pct": plan.optimality_gap_pct,
        "lbfgsb_cost_eur": plan.lbfgsb_cost_eur,
        "lp_cost_eur": plan.lp_cost_eur,
        "energy_floor_kwh": plan.energy_floor_kwh,
        "power_mode": power_mode,
        "setpoint_hold_intervals": plan.hold,
        "setpoint_repair_adjustments": int(adjustments),
        "max_power_realisation_error_kw": float(np.abs(power - planned).max()),
        "slots_at_setpoint_limit": int(np.sum((sp_out <= sp_lo + 1e-9) | (sp_out >= sp_hi - 1e-9))),
        "reachable_power_kw": [float(p_reach_lo.min()), float(p_reach_hi.max())],
        "candidates": plan.candidates,
    }
    if viol:
        warnings.append(f"{viol} interval(s) outside the comfort band (worst {worst:.2f} K).")
    if overheat:
        warnings.append(f"{overheat} interval(s) above the comfort band cannot be avoided: the modelled house is "
                        "warmer than the band even at the heat pump's minimum power (shoulder-season weather).")
    if baseline_source == "heating_curve":
        warnings.append("Baseline is the weather-compensated heating curve simulated with the calibrated models.")
    return DayPlan(index, price, tout, baseline_power, baseline_sp, baseline_tin, planned, power, sp_out, tin,
                   kpis, diagnostics, warnings)
