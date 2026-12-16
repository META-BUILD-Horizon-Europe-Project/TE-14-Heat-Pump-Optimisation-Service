"""Historical DAM replay. Compare both thermal planners on the same realised inputs."""
import os
import sys
from pathlib import Path
import json

if __name__ == "__main__":
    for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.calibrate_rc2 import WINDOWS, fetch, prepare
from src.config import settings
from src.data.api_client import APIClient
from src.optimization.planner import plan_day, realise
from src.optimization.setpoint import SetpointModel, SetpointModelParams
from src.optimization.thermal import load_thermal_params, RC2Params

from src.data.exchange import market_day

ROOT = Path("data/calibration")


def market(folder):
    folder.mkdir(exist_ok=True, parents=True)
    dates = set()
    for _, start, end in WINDOWS.values():
        dates.update(pd.date_range(pd.Timestamp(start)-pd.Timedelta(days=1), end, inclusive="left"))
    return pd.concat([market_day(folder, day) for day in sorted(dates)]).sort_index()


def forecasts():
    frames = []
    for start, end in sorted({(a, b) for _, a, b in WINDOWS.values()}):
        response = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast",
            params=dict(latitude=settings.default_latitude, longitude=settings.default_longitude,
                        hourly="temperature_2m_previous_day1", timezone="UTC",
                        start_date=str((pd.Timestamp(start)-pd.Timedelta(days=1)).date()), end_date=end),
            timeout=40)
        response.raise_for_status()
        data = response.json()["hourly"]
        temp = pd.Series(data["temperature_2m_previous_day1"], index=pd.to_datetime(data["time"], utc=True))
        frames.append(temp.resample("15min").interpolate(limit=3))
    return pd.concat(frames).sort_index()


def metrics(price, power, tin, base, peak):
    """Score all deviations, including those marked unavoidable by the solver."""
    t = tin[1:]
    low = np.maximum(0., settings.t_comfort_min-t)
    high = np.maximum(0., t-settings.t_comfort_max)
    pre = slice(peak-8, peak)
    expensive = slice(peak, peak+8)
    extra = .25*(power[pre]-base[0][pre]).sum()
    avoided = .25*(base[0][expensive]-power[expensive]).sum()
    lift = tin[peak]-base[1][peak]
    return dict(eur=.25*(power @ price), kwh=.25*power.sum(),
                cold_h=.25*np.count_nonzero(low > settings.comfort_tolerance_c),
                hot_h=.25*np.count_nonzero(high > settings.comfort_tolerance_c),
                degree_h=.25*(low+high).sum(), worst_c=(low+high).max(),
                pre_kwh=.25*power[pre].sum(), peak_kwh=.25*power[expensive].sum(),
                extra_pre_kwh=extra, peak_avoided_kwh=avoided, peak_lift_c=lift,
                preheat=int(extra > .01 and avoided > .01 and lift > .01),
                end_c=t[-1])


def cases(hp, raw, dam, forecast, exclusions):
    _, net, sensory, meter = raw
    frame = prepare(net, sensory, meter)
    _, start, end = WINDOWS[hp]
    for date in pd.date_range(start, end, inclusive="left", tz=settings.timezone):
        idx = pd.date_range(date, date+pd.DateOffset(days=1), inclusive="left", freq="15min")
        day = frame.reindex(idx)
        recent = frame.air.loc[date-pd.Timedelta(hours=1):date].dropna()
        price = dam.reindex(idx).values
        weather = forecast.reindex(idx).values
        if len(idx) != 96:
            reason = "clock change"
        elif recent.empty:
            reason = "no recent indoor reading"
        elif not np.isfinite(price).all():
            reason = "missing DAM"
        elif not np.isfinite(weather).all() or day.out.isna().any():
            reason = "incomplete weather"
        elif not (day.kw >= 0).all():
            reason = "incomplete or negative metering"
        else:
            yield hp, idx, price, weather, day.out.values, float(recent.iloc[-1]), day.kw.values
            continue
        exclusions.append((hp, str(date.date()), reason))


def replay(case):
    hp, idx, price, forecast, outdoor, initial, measured = case
    current = load_thermal_params(hp)
    rc = load_thermal_params(hp, ROOT/"rc2_candidates.json")
    if not isinstance(rc, RC2Params):
        raise ValueError("Missing RC2 model")
    sp = SetpointModel.load_for(hp)[0]
    # The control model stays fixed to isolate the thermal model change.
    plans = {label: plan_day(idx, price, forecast, initial, model, sp)
             for label, model in [("current", current), ("2R2C", rc)]}
    schedules = {"curve": plans["current"].baseline_setpoint,
                 **{k: p.setpoint for k, p in plans.items()}}
    # Highest-priced consecutive two hours with a full preceding two hours.
    peak = 8+int(np.argmax(np.convolve(price, np.ones(8), "valid")[8:]))
    candidate = json.loads((ROOT/"bayesian_candidates.json").read_text())["candidates"][str(hp)]
    alt = SetpointModel(SetpointModelParams(**candidate["compressor" if hp != 3 else "setpoint"]["parameters"]))
    # Also test the complete candidate stack against the current schedules.
    schedules["site_2R2C"] = plan_day(idx, price, forecast, initial, rc, alt).setpoint
    rows = []
    for engine, thermal, power_model in [("rc2", rc, sp), ("legacy", current, sp),
                                         ("site_power", rc, alt)]:
        base = realise(schedules["curve"], initial, outdoor, thermal, power_model)
        for label, schedule in schedules.items():
            power, tin = realise(schedule, initial, outdoor, thermal, power_model)
            values = metrics(price, power, tin, base, peak)
            rows.append(dict(hp=hp, date=str(idx[0].date()), evaluator=engine, planner=label,
                             at_min_h=.25*np.count_nonzero(schedule == settings.supply_sp_min_c),
                             initial=initial, peak_start=str(idx[peak].time()), measured_kwh=.25*measured.sum(),
                             measured_eur=.25*(price @ measured), **values))
    return rows


def run(folder, dam, weather, source, workers=3):
    from concurrent.futures import ProcessPoolExecutor
    exclusions, jobs = [], []
    for hp in (2, 3, 4):
        jobs.extend(cases(hp, source(hp), dam, weather, exclusions))
    print("Eligible days",len(jobs),"excluded",len(exclusions),flush=True)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(replay, jobs)):
            records.extend(batch)
            if i % 25 == 0:
                print(i+1, "days complete", flush=True)
    df = pd.DataFrame(records)
    if df.isna().any().any() or set(df.hp) != {2,3,4}:
        raise ValueError("Incomplete simulation")
    folder.mkdir(exist_ok=True, parents=True)
    df.to_csv(folder/"daily.csv", index=False)
    pd.DataFrame(exclusions, columns=["hp","date","reason"]).to_csv(folder/"exclusions.csv",index=False)
    return df


if __name__ == "__main__":
    folder = Path("data/backtest")
    client = APIClient()
    run(folder, market(folder/"dam"), forecasts(), lambda h: fetch(client, h))
