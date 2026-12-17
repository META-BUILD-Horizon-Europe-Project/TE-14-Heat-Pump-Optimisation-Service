"""Retrospective OFF cooling check against matched Netatmo room observations.
Run from the service root with python -m scripts.validate_cooling.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import settings
from src.data.api_client import APIClient
from src.data.registry import get_site
from src.data.weather import WeatherProvider
from src.models.baseline import STEP, hp2_magnitude, meter_series
from src.optimization.dispatch import load_site

ZONE = settings.timezone
# Dates are local, end excluded. Fit and model-selection periods are retrospective.
PERIODS = [("2026-12-01", "2026-12-17"), ("2026-10-01", "2026-12-01"), ("2025-12-01", "2026-03-31")]
HORIZONS = (8, 16, 43)


def load_rooms(client, building):
    rooms = []
    for device in client.devices_for_building("netatmo", building):
        raw = client.get_json(
            f"/netatmomodel/{device}/data/",
            dict(start_timestamp="2025-11-27T00:00:00", end_timestamp="2026-12-17T00:00:00"),
        )
        frame = pd.DataFrame.from_dict(raw, orient="index")
        if "temperature" in frame:
            frame.index = pd.to_datetime(frame.index, utc=True)
            rooms.append(pd.to_numeric(frame.temperature, errors="coerce").sort_index())
    return rooms


def weather_history(provider):
    chunks = []
    for start, end in PERIODS:
        day = pd.Timestamp(start)
        while day < pd.Timestamp(end):
            n = min(30, (pd.Timestamp(end) - day).days)
            chunks.append(
                provider.get(
                    settings.default_latitude, settings.default_longitude, day, days=n, allow_fallback=False
                ).series
            )
            day += pd.Timedelta(days=n)
    return pd.concat(chunks).sort_index()


def frame_for(rooms, power, weather, thermal, start, end):
    first, stop = [pd.Timestamp(t, tz=ZONE).tz_convert("UTC") for t in (start, end)]
    grid = pd.date_range(first - pd.Timedelta(hours=48), stop, freq=STEP, inclusive="left")
    # Round up to completed boundaries. Do not mix different rooms at opposite ends.
    observed = pd.concat(
        [s.where(s.between(5, 40)).groupby(s.index.ceil("15min")).mean() for s in rooms],
        axis=1,
        ignore_index=True,
    ).reindex(grid)
    air = observed.mean(axis=1)
    # Estimate the hidden mass using only earlier samples. Restart after long outages.
    mass = np.full(len(grid), np.nan)
    decay = np.exp(-0.25 / (thermal.r_mass * thermal.c_mass))
    state, count = np.nan, 0
    for i, t in enumerate(air.ffill(limit=8)):
        if not np.isfinite(t):
            state, count = np.nan, 0
            continue
        if count >= 24:
            mass[i] = state
        state = decay * state + (1 - decay) * t if count else t
        count += 1
    frame = pd.DataFrame(
        dict(
            mass=mass,
            kw=power.reindex(grid),
            out=weather.reindex(grid.tz_convert(ZONE).tz_localize(None)).values,
        ),
        index=grid,
    )
    return observed.loc[first:], frame.loc[first:]


def windows(rooms, frame, site, horizon, threshold=None):
    """Match endpoints within +/-30 min. Select non-overlapping windows per horizon."""
    el, thermal = site
    cut = el.threshold if threshold is None else threshold
    off = frame.kw.between(0, cut) & np.isfinite(frame.out)
    a, b = thermal.matrices()
    values = rooms.to_numpy()
    idx = np.flatnonzero(rooms.notna().any(axis=1))
    records = []
    previous_end = -1
    for i in idx:
        if i < previous_end or not np.isfinite(frame.mass.iloc[i]):
            continue
        candidates = idx[(idx >= i + horizon - 2) & (idx <= i + horizon + 2)]
        for j in sorted(candidates, key=lambda x: abs(x - i - horizon)):
            paired = np.isfinite(values[i]) & np.isfinite(values[j])
            # Include the quarter-hour containing the initial observation as well.
            if not paired.any() or i == 0 or not off.iloc[i - 1 : j].all():
                continue
            initial = values[i, paired].mean()
            actual = values[j, paired].mean()
            x = np.array([initial, frame.mass.iloc[i]])
            outside = frame.out.iloc[i:j].to_numpy()
            for t in outside:
                x = a @ x + b @ [t, 0.0, 1.0]
            hours = (j - i) / 4
            records.append(
                dict(
                    start=frame.index[i].tz_convert(ZONE).isoformat(),
                    hours=hours,
                    rooms=int(paired.sum()),
                    initial_c=initial,
                    actual_c=actual,
                    predicted_c=x[0],
                    outside_c=outside.mean(),
                    observed_drop_c_h=(initial - actual) / hours,
                    predicted_drop_c_h=(initial - x[0]) / hours,
                )
            )
            previous_end = j
            break
    return pd.DataFrame(records)


def summary(w):
    if w.empty:
        return dict(n=0)
    error = w.predicted_c - w.actual_c
    return dict(
        n=len(w),
        hours=float(w.hours.sum()),
        mean_outdoor_c=float(w.outside_c.mean()),
        mean_start_c=float(w.initial_c.mean()),
        measured_cooling_c_h=float(w.observed_drop_c_h.mean()),
        predicted_cooling_c_h=float(w.predicted_drop_c_h.mean()),
        rate_mae_c_h=float((w.predicted_drop_c_h - w.observed_drop_c_h).abs().mean()),
        end_mae_c=float(error.abs().mean()),
        end_bias_c=float(error.mean()),
        missed_cold_endpoints=int(
            ((w.predicted_c >= settings.t_comfort_min) & (w.actual_c < settings.t_comfort_min)).sum()
        ),
    )


def evaluate(hp, rooms, power, weather, output):
    site = load_site(hp)
    rows = []
    for start, end in PERIODS:
        observed, frame = frame_for(rooms, power, weather, site[1], start, end)
        for slots in HORIZONS:
            for threshold in (site[0].threshold, (site[0].threshold + site[0].idle) / 2):
                w = windows(observed, frame, site, slots, threshold)
                if threshold == site[0].threshold and not w.empty:
                    w.to_csv(output / f"hp{hp}-{start}-{slots}.csv", index=False)
                for subset in ["all", "similar_outdoor"]:
                    selected = w if w.empty or subset == "all" else w[w.outside_c.between(2.8, 8.8)]
                    rows.append(
                        dict(
                            hp=hp,
                            start=start,
                            end_exclusive=end,
                            horizon_h=slots / 4,
                            filter=subset,
                            threshold_kw=threshold,
                            primary=threshold == site[0].threshold,
                            **summary(selected),
                        )
                    )
    return rows


def main():
    folder = Path("data/backtest/cooling")
    folder.mkdir(exist_ok=True, parents=True)
    client = APIClient()
    weather = weather_history(WeatherProvider())
    results = []
    for hp in (2, 3, 4):
        building = get_site(hp).building_id
        meter = client.fetch_shelly(building, "2025-11-27", "2026-12-17")
        power = hp2_magnitude(meter_series(meter, ZONE), hp)
        results.extend(evaluate(hp, load_rooms(client, building), power, weather, folder))
    (folder / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
