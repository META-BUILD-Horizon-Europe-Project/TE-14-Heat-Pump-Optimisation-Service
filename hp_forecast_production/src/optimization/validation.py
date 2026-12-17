"""Independent, time-aligned historical validation. All timestamps are interval starts in UTC."""
import pickle

import numpy as np
import pandas as pd

from ..config import settings
from ..models.baseline import LOOKBACK, STEP


def grid_for(day):
    return pd.date_range(day.tz_localize(settings.timezone),
                         (day + pd.Timedelta(days=1)).tz_localize(settings.timezone),
                         inclusive="left", freq=STEP).tz_convert("UTC")


def indoor_series(net):
    # Netatmo is usually hourly. Use only a preceding reading no older than 75 minutes.
    values = pd.to_numeric(net.temperature, errors="coerce")
    temp = pd.Series(values.to_numpy(), index=pd.to_datetime(net.timestamp, utc=True, errors="coerce"))
    temp = temp[temp.index.notna()].groupby(level=0).mean().sort_index()
    return temp.where(temp.between(5, 40))


def observations(days, history, indoor, dam):
    frames = {}
    for day in days:
        grid = grid_for(day)
        f = pd.DataFrame(index=grid)
        f["meter"] = np.nan if history is None else history.reindex(grid)
        f["meter"] = f.meter.where(np.isfinite(f.meter) & (f.meter >= 0))
        f["dam"] = dam.get(day, np.nan)
        f["mamba"] = f["optimized"] = f["air"] = f["baseline_air"] = np.nan
        f["temperature"] = np.nan
        f["direct"] = False
        if indoor is not None and not indoor.empty:
            # Assess at interval end, without using observations from the next day.
            ends = grid + STEP - pd.Timedelta(nanoseconds=1)
            f["temperature"] = indoor.reindex(ends, method="ffill", tolerance=pd.Timedelta(minutes=75)).values
            f["direct"] = indoor.dropna().index.floor("15min").unique().to_series().reindex(grid).notna()
        frames[day] = f
    return frames


def forecast(hp, history, frame, outdoor, predict):
    if len(frame) != 96:
        return "clock_change_day"
    if history is None:
        return "meter_unavailable"
    start = frame.index[0]
    past = history.reindex(pd.date_range(end=start-STEP, periods=LOOKBACK, freq=STEP))
    valid = int((np.isfinite(past) & (past >= 0)).sum())
    if valid != LOOKBACK:
        return f"incomplete_history ({valid}/{LOOKBACK} valid pre-midnight slots)"
    try:
        values, _ = predict(hp, history[history.index < start], frame.index, outdoor)
        if values.shape != (96,) or not np.isfinite(values).all() or (values < 0).any():
            return "invalid_model_output"
        frame["mamba"] = values
    except FileNotFoundError:
        return "model_missing"
    except (OSError, ValueError, RuntimeError, LookupError, TypeError, EOFError, AttributeError, pickle.UnpicklingError) as exc:
        return f"model_error ({type(exc).__name__})"
    return None


def metrics(measured, predicted):
    valid = np.isfinite(measured) & np.isfinite(predicted)
    y = np.asarray(measured)[valid]
    error = np.asarray(predicted)[valid] - y
    result = dict(intervals=len(y), mae_kw=None, rmse_kw=None, bias_kw=None, r2=None)
    if len(y):
        result.update(mae_kw=round(float(np.abs(error).mean()), 6),
                      rmse_kw=round(float(np.sqrt(np.mean(error**2))), 6),
                      bias_kw=round(float(error.mean()), 6))
        if np.ptp(y) > 0:
            result["r2"] = round(float(1 - error @ error / np.sum((y-y.mean())**2)), 5)
    return result


def bill(power, prices):
    return dict(energy_kwh=round(float(power.sum())/4, 5) if len(power) else None,
                cost_eur=round(float(power @ prices)/4, 5) if len(power) else None)


def comfort(values):
    tol = settings.comfort_tolerance_c
    return dict(covered_hours=len(values)/4,
                cold_hours=float((values < settings.t_comfort_min-tol).sum())/4 if len(values) else None,
                hot_hours=float((values > settings.t_comfort_max+tol).sum())/4 if len(values) else None)


def summarize(f, threshold=None):
    meter = f.meter.dropna()
    priced = f.dropna(subset=["meter", "dam"])
    common = priced.dropna(subset=["mamba", "optimized"])
    temp = f.temperature.dropna()
    both = f.dropna(subset=["temperature", "air", "baseline_air"])
    measured = dict(intervals=len(meter), energy_kwh=round(float(meter.sum())/4, 5) if len(meter) else None,
                    priced_intervals=len(priced), cost_eur=bill(priced.meter, priced.dam)["cost_eur"],
                    netatmo=dict(**comfort(temp), direct_intervals=int(f.direct.sum()),
                                 missing_hours=(len(f)-len(temp))/4))
    if threshold is not None and len(meter):
        active = meter[meter > threshold]
        measured.update(activity_threshold_kw=round(threshold, 5), inferred_on_hours=len(active)/4,
                        mean_active_kw=round(float(active.mean()), 5) if len(active) else None)
    comparison = dict(intervals=len(common), measured=bill(common.meter, common.dam),
                      mamba=bill(common.mamba, common.dam), optimized=bill(common.optimized, common.dam))
    cost = comparison["measured"]["cost_eur"]
    delta = cost-comparison["optimized"]["cost_eur"] if len(common) else None
    comparison.update(savings_vs_measured_eur=round(delta, 5) if len(common) else None,
                      savings_vs_measured_pct=round(100*delta/cost, 2) if cost and cost > 0 else None)
    return dict(expected_intervals=len(f), measured=measured, mamba_validation=metrics(f.meter, f.mamba),
                three_way=comparison, matched_comfort=dict(netatmo=comfort(both.temperature),
                    simulated_baseline=comfort(both.baseline_air), optimized=comfort(both.air)))
