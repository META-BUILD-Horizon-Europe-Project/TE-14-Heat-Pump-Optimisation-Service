"""Chronological, stateful replay of the current service and explicit dispatch."""
import os
import sys
from pathlib import Path
if __name__ == "__main__":
    for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.backtest_dam import cases, fetch, forecasts, market, metrics
from src.data.api_client import APIClient
from src.optimization.dispatch import State, carry, load_site, schedule, simulate
from src.optimization.planner import plan_day
from src.optimization.setpoint import SetpointModel
from src.optimization.thermal import load_thermal_params
from src.config import settings

POLICIES = ("curve", "current", "binary", "reserve")


def replay_segment(segment):
    hp = segment[0][0]
    site = load_site(hp)
    el, thermal = site
    legacy = load_thermal_params(hp)
    sp = SetpointModel.load_for(hp)[0]
    origin = segment[0][1][0].date()
    first = segment[0][5]
    states = {name: State(first, first, False, settings.min_off_time) for name in POLICIES}
    records, slots = [], []
    weights = np.array([thermal.c_air, thermal.c_mass])
    for _, idx, price, forecast, actual, _, measured in segment:
        peak = 8+int(np.argmax(np.convolve(price, np.ones(8), "valid")[8:]))
        for name in POLICIES:
            state = states[name]
            result = None
            if name == "curve":
                supply = sp.quantise(sp.heating_curve(forecast), settings.supply_sp_step_c,
                                     settings.supply_sp_min_c, settings.supply_sp_max_c)
            elif name == "current":
                supply = plan_day(idx, price, forecast, state.air, legacy, sp).setpoint
            else:
                result = schedule(site, state, forecast, price, reserve=name=="reserve")
                supply = np.array(result["supply_c"])
            commands = np.array(result["compressor_on"]) if result else None
            power, traj = simulate(site, state, actual, supply, commands)
            air = traj[:, 0]
            # Also compare event timing against the curve from the SAME initial state.
            if name == "curve":
                curve_supply = supply
            same_power, same_traj = simulate(site, state, actual, curve_supply)
            values = metrics(price, power, air, (same_power, same_traj[:,0]), peak)
            if result:
                states[name] = carry(state, commands, traj[-1])
                target = result["target_mean_c"]*weights.sum()
                values.update(starts=result["starts"], on_h=commands.sum()*.25,
                              reserve_target_c=result["target_mean_c"],
                              forecast_deficit_kwh_th=result["shortfall_kwh_th"],
                              actual_deficit_kwh_th=max(0., target-weights@traj[-1]),
                              solver_status=result["solver_status"], gap=result["mip_gap"])
                for k, ts in enumerate(idx):
                    slots.append((hp, name, ts.isoformat(), price[k], forecast[k], actual[k],
                                  commands[k], supply[k], power[k], air[k+1], traj[k+1,1]))
            else:
                states[name] = State(*traj[-1], False, settings.min_off_time)
            records.append(dict(hp=hp, segment=str(origin), date=str(idx[0].date()), planner=name,
                                start_air_c=state.air, start_mass_c=state.mass, end_mass_c=traj[-1,1],
                                stored_change_kwh_th=weights@(traj[-1]-traj[0]),
                                metered_kwh=.25*measured.sum(), metered_eur=.25*(price@measured),
                                peak_start=str(idx[peak].time()), **values))
    return records, slots


def run(folder, prices, weather, source, workers=3):
    from concurrent.futures import ProcessPoolExecutor
    excluded, segments = [], []
    for hp in (2,3,4):
        last = None
        for job in cases(hp, source(hp), prices, weather, excluded):
            date = job[1][0]
            if last is None or date != last+pd.Timedelta(days=1):
                segments.append([])
            segments[-1].append(job)
            last = date
    print("Segment lengths:", [len(s) for s in segments], flush=True)
    records, slots = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch, trace in pool.map(replay_segment, sorted(segments,key=len,reverse=True)):
            records.extend(batch)
            slots.extend(trace)
            print(len(records)//4, "days complete", flush=True)
    df = pd.DataFrame(records).sort_values(["hp","date","planner"])
    if set(df.hp) != {2,3,4} or not np.isfinite(df[["eur","kwh","degree_h"]]).all().all():
        raise ValueError("Invalid replay")
    folder.mkdir(exist_ok=True, parents=True)
    df.to_csv(folder/"dispatch_daily.csv",index=False,float_format="%.8f")
    pd.DataFrame(slots, columns=["hp","planner","start","eur_kwh","forecast_c","outdoor_c",
                  "on","supply_if_on_c","kw","end_air_c","end_mass_c"]).sort_values(
                  ["hp","planner","start"]).to_csv(folder/"dispatch_trace.csv",index=False,float_format="%.8f")
    pd.DataFrame(excluded, columns=["hp","date","reason"]).to_csv(folder/"dispatch_excluded.csv",index=False)
    return df


if __name__ == "__main__":
    folder = Path("data/backtest")
    client = APIClient()
    run(folder, market(folder/"dam"), forecasts(), lambda h: fetch(client,h))
