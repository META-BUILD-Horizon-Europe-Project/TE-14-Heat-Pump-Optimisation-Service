"""Quarter-hour historical comparisons. No gateway or actuator calls."""

import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import pandas as pd

from src import mpc
from src.config import settings
from src.data.api_client import APIClient
from src.data.registry import get_site
from src.data.weather import WeatherProvider
from src.optimization.dispatch import State, schedule, load_site
from src.optimization.room_control import meter_state, room_limits
from src.models.baseline import STEP, meter_series, hp2_magnitude

ZONE = settings.timezone


def dataset(hp, days, rooms, meter, weather):
    first = days[0].tz_localize(ZONE).tz_convert("UTC")
    last = (days[-1] + pd.Timedelta(days=1)).tz_localize(ZONE).tz_convert("UTC")
    grid = pd.date_range(first - pd.Timedelta(days=3), last, freq=STEP, inclusive="left")
    frame = pd.DataFrame(index=grid)
    frame["kw"] = hp2_magnitude(meter_series(meter, ZONE), hp).reindex(grid)
    frame["out"] = weather.reindex(grid.tz_convert(ZONE).tz_localize(None)).values
    frame["price"] = pd.concat(
        [pd.Series(mpc.prices(g), index=g) for g in [mpc.horizon(d.tz_localize(ZONE)) for d in days]]
    )
    for i, series in enumerate(rooms):
        s = series.dropna().sort_index()
        s = s[~s.index.duplicated(keep="last")]
        observed = s.reindex(grid, method="ffill", tolerance=pd.Timedelta(minutes=90))
        frame[f"room{i}"] = observed.where(observed.between(5, 40))
        times = s.index.to_series().reindex(grid, method="ffill")
        frame[f"age{i}"] = (grid - times).dt.total_seconds() / 60
    net = (
        pd.concat(rooms)
        .groupby(level=0)
        .mean()
        .sort_index()
        .rename("temperature")
        .rename_axis("timestamp")
        .reset_index()
    )
    return frame, net


class ArchivedRooms:
    def __init__(self, net):
        self.net = net.set_index("timestamp").sort_index()

    def fetch_netatmo(self, building, start, end):
        return self.net.loc[start:end].reset_index()


def shadow_day(task):
    path, hp, date, mode = task
    frame, net = pd.read_pickle(path / f"inputs{hp}.pkl")
    client = ArchivedRooms(net)
    site = load_site(hp)
    grid = mpc.horizon(pd.Timestamp(date, tz=ZONE))
    assert len(grid) == 96
    day = frame.loc[grid]
    out = day.out.to_numpy()
    prices = day.price.to_numpy()
    rows = []
    for i, ts in enumerate(grid):
        row = dict(hp=hp, time=ts.isoformat(), mode=mode, price=prices[i], meter=day.kw.iloc[i])
        rows.append(row)
        try:
            override = None
            if mode == "rooms":
                midnight = grid[0]
                power = frame.kw.loc[midnight - pd.Timedelta(hours=6) : ts - STEP]
                on, elapsed, used, info = meter_state(site[0], power, midnight)
                override = dict(observed_at=ts, on=on, elapsed=elapsed, starts_today=used)
                row["meter_status"] = info["status"]
            state, starts, target, _ = mpc.feedback(
                client, get_site(hp), site, ts, supplied=override, history=frame.kw
            )
            kwargs = {}
            if mode == "rooms":
                values = day.iloc[i]
                state, kwargs, report = room_limits(
                    hp, site[1], state, values.filter(like="room"), values.filter(like="age"), len(grid) - i
                )
                row.update(margin=report["margin_c"], room_count=report["room_count"])
            plan = schedule(
                site, state, out[i:], prices[i:], rolling=True, starts_used=starts, target_c=target, **kwargs
            )
            row.update(
                on=plan["compressor_on"][0],
                power=plan["power_kw"][0],
                limited=plan["solver_status"],
                reserve=plan["shortfall_kwh_th"],
                air=plan["air_c"][0],
            )
        except (mpc.Unavailable, RuntimeError, ValueError) as e:
            row["error"] = str(e)
    dest = path / f"{mode}-{hp}-{date}.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)
    return dest.name


def closed_day(task, carry=None):
    """Paired daily intervention scenario. Never feed an unmodified future measured state to a changed policy."""
    path, hp, date, mode = task
    frame, net = pd.read_pickle(path / f"inputs{hp}.pkl")
    site = load_site(hp)
    el, rc = site
    a, b = rc.matrices()
    grid = mpc.horizon(pd.Timestamp(date, tz=ZONE))
    midnight = grid[0]
    day = frame.loc[grid]
    out = day.out.to_numpy()
    prices = day.price.to_numpy()
    rooms = frame.filter(like="room")
    ages = frame.filter(like="age")
    # Same midnight anchor, 48 h causal spin-up and daily reset in both scenarios.
    sensor_mean = rooms.mean(axis=1)
    before = sensor_mean.loc[midnight - pd.Timedelta(hours=48) : midnight - STEP].dropna()
    if before.empty or not np.isfinite(sensor_mean.loc[midnight]):
        raise ValueError(f"No midnight room feedback for {hp} {date}")
    decay = np.exp(-0.25 / (rc.r_mass * rc.c_mass))
    mass = float(before.iloc[0])
    for q in sensor_mean.loc[midnight - pd.Timedelta(hours=48) : midnight - STEP].ffill().dropna():
        mass = decay * mass + (1 - decay) * q
    anchor = (before.iloc[-1] * rc.c_air + mass * rc.c_mass) / (rc.c_air + rc.c_mass)
    target = float(
        np.clip(anchor, settings.t_comfort_min, (settings.t_comfort_min + settings.t_comfort_max) / 2)
    )
    past = frame.kw.loc[midnight - pd.Timedelta(hours=6) : midnight - STEP]
    if mode == "rooms":
        on, elapsed, _, _ = meter_state(el, past, midnight)
    else:
        bits = past.values > el.threshold
        on = bool(bits[-1])
        elapsed = int((bits[::-1] == on).cumprod().sum())
    state = State(sensor_mean.loc[midnight], mass, on, elapsed)
    delta = np.zeros(2)
    if carry:
        state, delta = carry["state"], carry["delta"]
        anchor = (state.air * rc.c_air + state.mass * rc.c_mass) / (rc.c_air + rc.c_mass)
        target = float(
            np.clip(anchor, settings.t_comfort_min, (settings.t_comfort_min + settings.t_comfort_max) / 2)
        )
    starts = 0
    rows = []
    for i, ts in enumerate(grid):
        observed = rooms.loc[ts].to_numpy()
        age = ages.loc[ts].to_numpy()
        valid = np.isfinite(observed)
        limits = {}
        if valid.any():
            if mode == "rooms":
                state, limits, _ = room_limits(hp, rc, state, observed + delta[0], age, len(grid) - i)
            else:
                # Match the most recent quarter-hour bin used by the original controller.
                latest = valid & (np.ceil(age / 15) == np.ceil(age[valid].min() / 15))
                state = State(float(observed[latest].mean() + delta[0]), state.mass, state.on, state.elapsed)
        plan = schedule(
            site, state, out[i:], prices[i:], rolling=True, starts_used=starts, target_c=target, **limits
        )
        cmd = bool(plan["compressor_on"][0])
        starts += int(cmd and not state.on)
        elapsed = state.elapsed + 1 if cmd == state.on else 1
        power = plan["power_kw"][0]
        state = State(plan["air_c"][0], plan["mass_c"][0], cmd, elapsed)
        # Only after selecting the action: replay the same external disturbances.
        measured = day.kw.iloc[i]
        delta = a @ delta + b[:, 1] * (max(0.0, power - el.idle) - max(0.0, measured - el.idle))
        end = ts + STEP
        end_rooms = rooms.loc[end].to_numpy() if end in rooms.index else np.full(len(age), np.nan)
        vals = end_rooms[np.isfinite(end_rooms)] + delta[0]
        rows.append(
            dict(
                hp=hp,
                time=ts.isoformat(),
                mode=mode,
                price=prices[i],
                meter=measured,
                on=int(cmd),
                power=power,
                starts=starts,
                limited=plan["solver_status"],
                reserve=plan["shortfall_kwh_th"],
                feedback=bool(valid.any()),
                min_room=vals.min() if len(vals) else np.nan,
                max_room=vals.max() if len(vals) else np.nan,
                room_count=len(vals),
                delta_air=delta[0],
            )
        )
    prefix = "closed"
    if carry is not None:
        carry.update(state=state, delta=delta)
        prefix = "continuous"
    dest = path / f"{prefix}_{mode}-{hp}-{date}.csv"
    pd.DataFrame(rows).to_csv(dest, index=False)
    return dest.name


def continuous(task):
    path, hp, mode = task
    carry = {}
    for d in DAYS:
        closed_day((path, hp, str(d.date()), mode), carry)
    return hp, mode


DAYS = pd.date_range("2026-12-01", "2026-12-16")
PUMPS = (2, 3, 4)
MODES = ("current", "rooms")


def summarize(path):
    results = []
    for hp in PUMPS:
        for prefix in ("", "closed_", "continuous_"):
            pair = []
            for mode in MODES:
                x = pd.concat(
                    [pd.read_csv(path / f"{prefix}{mode}-{hp}-{d.date()}.csv") for d in DAYS],
                    ignore_index=True,
                )
                grid = pd.date_range(DAYS[0], periods=96 * len(DAYS), freq=STEP, tz=ZONE)
                if not pd.DatetimeIndex(pd.to_datetime(x.time, utc=True)).equals(grid.tz_convert("UTC")):
                    raise ValueError("Missing or repeated replay intervals")
                if not np.isfinite(x[["meter", "price"]]).all().all() or (x.meter < 0).any():
                    raise ValueError("Invalid measured reference")
                pair.append(x)
            left, right = pair
            if not left[["meter", "price"]].equals(right[["meter", "price"]]):
                raise ValueError("Reference inputs differ")
            matched = left.power.notna() & right.power.notna()
            if prefix and (not matched.all() or not left.room_count.equals(right.room_count)):
                raise ValueError("Incomplete paired simulation")
            for x in pair:
                y = x.loc[matched]
                row = dict(
                    hp=hp,
                    experiment=prefix.rstrip("_") or "replay",
                    controller=x["mode"].iloc[0],
                    attempted=len(x),
                    available=int(x.power.count()),
                    paired=len(y),
                    eur=(y.power * y.price).sum() / 4,
                    kwh=y.power.sum() / 4,
                    on_h=y.on.sum() / 4,
                    metered_eur=(y.meter * y.price).sum() / 4,
                    metered_kwh=y.meter.sum() / 4,
                    limited=int(y.limited.sum()),
                )
                if prefix:
                    row.update(
                        starts=int(y.starts.iloc[95::96].sum()),
                        reserve_deficit_kwh_th=y.reserve.iloc[95::96].sum(),
                        observed_h=(y.room_count > 0).sum() / 4,
                        both_rooms_h=(y.room_count == 2).sum() / 4,
                        cold_h=(y.min_room < settings.t_comfort_min).sum() / 4,
                        hot_h=(y.max_room > settings.t_comfort_max).sum() / 4,
                        cold_degree_h=(settings.t_comfort_min - y.min_room).clip(lower=0).sum() / 4,
                        hot_degree_h=(y.max_room - settings.t_comfort_max).clip(lower=0).sum() / 4,
                    )
                results.append(row)
    summary = pd.DataFrame(results)
    summary.to_csv(path / "comparison.csv", index=False, float_format="%.6f")
    return summary


def radiation():
    import requests
    from src.data.weather import FORECAST_URL, ARCHIVE_URL

    for url in (FORECAST_URL, ARCHIVE_URL):
        try:
            response = requests.get(
                url,
                params=dict(
                    latitude=settings.default_latitude,
                    longitude=settings.default_longitude,
                    hourly="shortwave_radiation,temperature_2m",
                    start_date="2026-10-01",
                    end_date="2026-12-16",
                    timezone="UTC",
                ),
                timeout=30,
            )
            response.raise_for_status()
            df = pd.DataFrame(response.json()["hourly"])
            return pd.Series(df.shortwave_radiation.values, index=pd.to_datetime(df.time, utc=True))
        except (requests.RequestException, KeyError, ValueError):
            if url == ARCHIVE_URL:
                raise


def main():
    from concurrent.futures import ProcessPoolExecutor
    from tempfile import TemporaryDirectory
    import json
    import shutil
    from scripts.validate_cooling import load_rooms
    from scripts.refit_pilot import inputs
    from scripts.heat_evidence import evidence

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    provider = WeatherProvider()
    weather = pd.concat(
        [
            provider.get(
                settings.default_latitude,
                settings.default_longitude,
                pd.Timestamp(date),
                days=n,
                allow_fallback=False,
            ).series
            for date, n in [("2026-10-01", 30), ("2026-10-31", 30), ("2026-11-30", 1), ("2026-12-01", 16)]
        ]
    )
    solar = radiation()
    audit = {}
    with TemporaryDirectory() as temp:
        path = Path(temp)
        client = APIClient()
        try:
            for hp in PUMPS:
                building = get_site(hp).building_id
                rooms = load_rooms(client, building)
                meter = client.fetch_shelly(building, "2025-09-30", "2026-12-17")
                frame, net = dataset(hp, DAYS, rooms, meter, weather)
                audit[hp] = evidence(hp, rooms, inputs(hp, (None, net, None, meter), weather), solar)
                pd.to_pickle((frame, net), path / f"inputs{hp}.pkl")
        finally:
            client.session.close()
        (args.output / "evidence.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(continuous, (path, hp, m)) for hp in PUMPS for m in MODES]
            jobs.extend(
                pool.submit(fn, (path, hp, str(d.date()), m))
                for d in DAYS
                for hp in PUMPS
                for m in MODES
                for fn in (shadow_day, closed_day)
            )
            for job in jobs:
                job.result()
        print(summarize(path).to_string(index=False))
        for file in path.glob("*.csv"):
            shutil.copyfile(file, args.output / file.name)


if __name__ == "__main__":
    main()
