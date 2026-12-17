"""Audit short-term room prediction errors and potential unmodelled gains."""

import numpy as np
import pandas as pd

from src.optimization.dispatch import load_site
from src.config import settings
from src.models.baseline import STEP


def evidence(hp, rooms, frame, radiation):
    el, thermal = load_site(hp)
    a, b = thermal.matrices()
    grid = frame.index
    data = pd.concat(
        [s.where(s.between(5, 40)).groupby(s.index.ceil("15min")).mean() for s in rooms],
        axis=1,
        ignore_index=True,
    ).reindex(grid)
    held = data.ffill(limit=5)
    air = held.mean(axis=1)
    mass = air.ewm(alpha=1 - np.exp(-0.25 / (thermal.r_mass * thermal.c_mass)), adjust=False).mean().shift()
    # Open-Meteo shortwave radiation is the mean over the preceding hour.
    sun = radiation.reindex(grid + STEP, method="bfill", tolerance=pd.Timedelta(hours=1)).values
    examples = []
    for i in range(192, len(grid) - 8, 8):
        if not np.isfinite(air.iloc[i]) or not np.isfinite(mass.iloc[i]):
            continue
        vals = frame.iloc[i : i + 8]
        if vals[["kw", "out"]].isna().any().any() or not np.isfinite(sun[i : i + 8]).all():
            continue
        state = np.array([air.iloc[i], mass.iloc[i]])
        for t, p in zip(vals.out, vals.kw):
            state = a @ state + b @ [t, max(0.0, p - el.idle), 1.0]
        # One raw observation near each endpoint, same probe; no interpolated targets.
        start = data.iloc[i - 3 : i + 1].ffill().iloc[-1]
        end = data.iloc[i + 5 : i + 9].ffill().iloc[-1]
        change = (end - start).dropna()
        if change.empty:
            continue
        err = change.mean() - (state[0] - air.iloc[i])
        examples.append(
            dict(
                at=grid[i],
                error=err,
                sun=sun[i : i + 8].mean(),
                outside=vals.out.mean(),
                power=vals.kw.mean(),
                initial=air.iloc[i],
                rise=change.mean(),
                quiet=vals.kw.max() <= (el.idle + el.threshold) / 2,
            )
        )
    df = pd.DataFrame(examples).set_index("at").tz_convert(settings.timezone)
    fit = df.loc[:"2026-11-30 21:59"]
    test = df.loc["2026-12-01":]
    if len(fit) < 50 or len(test) < 10:
        raise ValueError("Insufficient independent two-hour windows")
    result = dict(
        train_windows=len(fit),
        test_windows=len(test),
        margin_c=float(np.clip(fit.error.abs().quantile(0.8), 0.15, 0.85)),
    )
    for label, cols in [
        ("base", ["outside", "power", "initial"]),
        ("solar", ["outside", "power", "initial", "sun"]),
    ]:
        X = np.column_stack([np.ones(len(fit)), fit[cols]])
        beta = np.linalg.lstsq(X, fit.error, rcond=None)[0]
        pred = np.column_stack([np.ones(len(test)), test[cols]]) @ beta
        result[label + "_mae_c"] = float((test.error - pred).abs().mean())
        if label == "solar":
            result["sun_c_per_100wm2"] = float(beta[-1] * 100)
    dark = test[test.quiet & (test.sun < 10)]
    result.update(dark_quiet_windows=len(dark), dark_rises_over_half_c=int((dark.rise > 0.5).sum()))
    return result
