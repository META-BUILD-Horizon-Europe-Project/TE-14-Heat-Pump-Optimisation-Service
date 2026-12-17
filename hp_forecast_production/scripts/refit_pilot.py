"""Reproducible, offline autumn fit and December comparison. Writes to a separate directory."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.calibrate_rc2 import fetch, rollout, score
from scripts.calibrate_rc2 import laplace
from src.optimization.rc2 import RC2Params
from scipy.optimize import minimize
from scipy.signal import lfilter
from src.config import settings
from src.data.api_client import APIClient
from src.data.weather import WeatherProvider
from src.models import baseline as mb
from src.optimization.dispatch import load_site, MODEL_FILE
from src.optimization.validation import metrics

REFERENCE = MODEL_FILE.parent / "reference_v15"
ZONE = settings.timezone
START = pd.Timestamp("2026-10-01", tz=ZONE)
TUNE = pd.Timestamp("2026-11-17", tz=ZONE)
TEST = pd.Timestamp("2026-12-01", tz=ZONE)
STOP = pd.Timestamp("2026-12-17", tz=ZONE)


def inputs(hp, raw, weather, start=START):
    _, net, _, meter = raw
    grid = pd.date_range(start, STOP, freq=mb.STEP, inclusive="left").tz_convert("UTC")
    power = mb.hp2_magnitude(mb.meter_series(meter, ZONE), hp).reindex(grid)
    air = pd.Series(net.temperature.values, index=pd.to_datetime(net.timestamp, utc=True))
    air = air[air.between(5, 40)]
    air = air.groupby(air.index.ceil("15min")).mean()
    outdoor = weather.reindex(grid.tz_convert(ZONE).tz_localize(None)).values
    return pd.DataFrame(dict(kw=power.where(power >= 0), air=air.reindex(grid), out=outdoor), index=grid)


def samples(f, start, end, scale, stride):
    batches = []
    for origin in pd.date_range(start, end, freq=stride, inclusive="left"):
        i = f.index.get_loc(origin)
        day = f.iloc[i : i + 96]
        if len(day) != 96 or day.index[-1] >= end:
            continue
        try:
            level = mb.level(f.kw, origin)
        except ValueError:
            continue
        hist = f.kw.iloc[i - mb.LOOKBACK : i].values
        x = mb.features(np.tile(hist, (96, 1)), day.out.values, day.index, np.arange(1, 97), scale)
        ok = day.kw.notna().values & np.isfinite(x).all(axis=(1, 2))
        if ok.any():
            batches.append((x[ok], day.kw.values[ok], np.full(ok.sum(), level)))
    if not batches:
        raise ValueError("No complete training histories")
    x, y, base = (np.concatenate(z) for z in zip(*batches))
    return torch.from_numpy(x), y, base


def train(hp, f, folder):
    torch.manual_seed(100 + hp)
    early = f.kw.loc[f.index < TUNE]
    scale = float(early.quantile(0.95))
    cap = float(early.max())
    x, y, base = samples(f, START + pd.Timedelta(days=3), TUNE, scale, "6h")
    vx, vy, vb = samples(f, TUNE, TEST, scale, "24h")
    target = torch.tensor((y - base) / scale, dtype=torch.float32)
    model = mb.MambaForecastModel(**mb.ARCH)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = np.inf
    for epoch in range(6):
        model.train()
        for ix in torch.randperm(len(x)).split(512):
            loss = (model(x[ix]) - target[ix]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            delta = torch.cat([model(b) for b in vx.split(512)]).numpy() * scale
        shrink = float(np.clip(delta @ (vy - vb) / (delta @ delta + 1e-8), 0.1, 1.0))
        val = metrics(vy, np.clip(vb + shrink * delta, 0, cap))
        if val["rmse_kw"] < best:
            best = val["rmse_kw"]
            val.update(holdout_start=str(TUNE), end_exclusive=str(TEST), role="tuning", epoch=epoch + 1)
            torch.save(
                dict(
                    hp=hp,
                    scale=scale,
                    cap=cap,
                    mode="residual",
                    shrink=shrink,
                    weights=model.state_dict(),
                    validation=val,
                ),
                folder / f"baseline_hp{hp}.pt",
            )
    print(hp, "trained", len(y), best, flush=True)


def thermal_windows(f, start, end, idle):
    """One local midnight origin per day, observed Netatmo targets only."""
    batches = []
    for origin in pd.date_range(start, end, inclusive="left"):
        i = f.index.get_loc(origin)
        obs = f.air.iloc[max(0, i - 4) : i + 1].dropna()
        window = f.iloc[i : i + 96]
        if len(window) != 96 or window.index[-1] >= end or obs.empty or window.kw.isna().any():
            continue
        target = (
            f.air.iloc[i + 1 : i + 97]
            .reindex(pd.date_range(origin + mb.STEP, periods=96, freq=mb.STEP))
            .values
        )
        if origin + 96 * mb.STEP >= end:
            target[-1] = np.nan
        if np.isfinite(target).sum() < 12:
            continue
        batches.append(
            (str(origin), obs.iloc[-1], np.maximum(0.0, window.kw.values - idle), window.out.values, target)
        )
    if not batches:
        raise ValueError("No complete thermal windows")
    return dict(zip(["start", "initial", "power", "outdoor", "target"], map(np.asarray, zip(*batches))))


def multiday(f, base, start, stop):
    el, prior = base
    centre = np.array(list(asdict(prior).values())[:5])
    spread = np.array([0.35, 0.35, 0.23, 0.35, 0.45])
    w = thermal_windows(f, start, stop, el.idle)
    blocks = []
    for d in pd.date_range(start, stop - pd.Timedelta(days=7), freq="1D"):
        i = f.index.get_loc(d)
        obs = f.air.iloc[max(0, i - 4) : i + 1].dropna()
        chunk = f.iloc[i : i + 672]
        if len(obs) and chunk.kw.notna().all() and i + 672 < f.index.get_loc(stop):
            blocks.append(
                (
                    obs.iloc[-1],
                    chunk.out.values,
                    np.maximum(0.0, chunk.kw.values - el.idle),
                    f.air.iloc[i + 1 : i + 673].values,
                )
            )
    init, out, power, target = map(np.asarray, zip(*blocks))

    def loss(z):
        rc = RC2Params(*(centre * np.exp(z * spread)))
        a, b = rc.matrices()
        # Diagonalise the 2-state dynamics to accumulate seven-day trajectories.
        vals, v = np.linalg.eig(a)
        u = np.linalg.inv(v)
        pred = 0.0
        for j, r in enumerate(vals):
            h = u[j] @ b
            pred += v[0, j] * (
                lfilter([1], [1, -r], out * h[0] + power * h[1] + h[2], axis=1)
                + u[j].sum() * init[:, None] * r ** np.arange(1, out.shape[1] + 1)
            )
        daily = rollout(rc, w) - w["target"]
        return (
            0.5 * z @ z
            + 5 * np.nanmean(np.log1p(daily**2), axis=1).sum()
            + 5 * len(w["start"]) * np.nanmean(np.log1p((pred - target) ** 2))
        )

    opt = minimize(loss, np.zeros(5), method="L-BFGS-B", bounds=[(-4, 4)] * 5)
    if not opt.success:
        raise ValueError(opt.message)
    rc = RC2Params(*(centre * np.exp(opt.x * spread))).validate()
    widths = 1.96 * np.sqrt(np.diag(laplace(loss, opt.x)))
    bounds = centre[:, None] * np.exp(spread[:, None] * np.stack([opt.x - widths, opt.x + widths], axis=1))
    return rc, dict(zip(vars(rc), bounds.tolist())), len(w["start"]), len(blocks)


def thermal(hp, f, data):
    start = f.index[0].tz_convert(ZONE)
    model, intervals, days, weeks = multiday(f, load_site(hp, REFERENCE / "dispatch.json"), start, TEST)
    entry = data[str(hp)]
    entry["reference_validation"] = entry.pop("validation")
    entry.update(
        thermal=asdict(model),
        thermal_intervals=intervals,
        thermal_fit=dict(
            start=str(start),
            end_exclusive=str(TEST),
            days=days,
            overlapping_weeks=weeks,
            source="Netatmo, Shelly and Open-Meteo",
            prior="v1.5",
            cop_fixed=3.0,
        ),
    )


def blend(hp, f, folder):
    """Minimum squared error convex blend on November midnight forecasts only."""
    path = folder / f"baseline_hp{hp}.pt"
    residual = torch.load(path, map_location="cpu", weights_only=True)
    reference = torch.load(REFERENCE / path.name, map_location="cpu", weights_only=True)
    series = []
    for origin in pd.date_range(TUNE, TEST, inclusive="left"):
        day = f.loc[origin:].iloc[:96]
        if day.index[-1] >= TEST:
            raise ValueError("Invalid tuning horizon")
        past = f.kw[f.index < origin]
        pred = [mb.predict(hp, past, day.index, day.out.values, root=root)[0] for root in (REFERENCE, folder)]
        series.append(np.column_stack([day.kw.values, *pred]))
    pairs = np.concatenate(series)
    y, old, new = pairs[np.isfinite(pairs).all(axis=1)].T
    diff = new - old
    weight = float(np.clip((y - old) @ diff / max(diff @ diff, 1e-12), 0.0, 1.0))
    tuning = metrics(y, old + weight * diff)
    tuning.update(start=str(TUNE), end_exclusive=str(TEST), role="tuning")
    residual.update(reference=reference, blend=weight, tuning=tuning)
    torch.save(residual, path)


def compare(hp, f, folder):
    from src import mpc
    from src.optimization.season import replay
    from src.optimization.validation import observations, summarize

    site = load_site(hp, folder / "dispatch.json")
    days = pd.date_range(TEST.tz_localize(None), STOP.tz_localize(None), inclusive="left")
    prices, weather = {}, {}
    for day in days:
        grid = pd.date_range(day.tz_localize(ZONE), periods=96, freq=mb.STEP).tz_convert("UTC")
        prices[day] = mpc.prices(grid)
        weather[day] = f.out.reindex(grid).values
    frames = observations(days, f.kw, None, prices)
    from functools import partial

    rows, failures = replay(
        hp,
        days,
        prices,
        weather,
        21.0,
        site=site,
        history=f.kw,
        frames=frames,
        predictor=partial(mb.predict, root=folder),
    )
    if failures or len(rows) != len(days):
        raise RuntimeError(f"Unmatched data: {failures}")
    summary = summarize(pd.concat(frames.values()))
    windows = thermal_windows(f, TEST, STOP, site[0].idle)
    errors = score(rollout(site[1], windows), windows)
    # Continuous open loop driven by measured consumption, initialized once.
    state = np.repeat(windows["initial"][0], 2)
    a, b = site[1].matrices()
    actual, simulated = [], []
    for r in f.loc[(f.index >= TEST) & (f.index < STOP)].itertuples():
        if np.isfinite(r.air) and r.Index > TEST:
            actual.append(r.air)
            simulated.append(state[0])
        state = a @ state + b @ [r.out, max(0.0, r.kw - site[0].idle), 1.0]
    return dict(
        **summary["three_way"],
        forecast=summary["mamba_validation"],
        thermal_days=len(windows["start"]),
        thermal_mae_c=errors["mae_c"],
        thermal_rmse_c=errors["rmse_c"],
        thermal_bias_c=errors["bias_c"],
        continuous_mae_c=float(np.mean(np.abs(np.subtract(actual, simulated)))),
        starts=sum(r["starts"] for r in rows),
        on_hours=sum(r["on_h"] for r in rows),
        reserve_days=sum(r["reserve_shortfall_kwh_th"] > 1e-5 for r in rows),
        violation_hours=sum(r["opt_cold_h"] + r["opt_hot_h"] for r in rows),
    )


def annotate(folder, report):
    data = json.loads((folder / "dispatch.json").read_text())
    for hp, results in report.items():
        validation = results["candidate"]["forecast"].copy()
        validation.update(
            holdout_start=str(TEST),
            end_exclusive=str(STOP),
            role="historical comparison",
            weather="historical outdoor temperature proxy",
        )
        path = folder / f"baseline_hp{hp}.pt"
        package = torch.load(path, map_location="cpu", weights_only=True)
        package.update(validation=validation)
        torch.save(package, path)
        data[str(hp)]["validation"] = results["candidate"]
    (folder / "dispatch.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    folder = args.destination
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    weather = WeatherProvider()
    outdoor = pd.concat(
        [
            weather.get(
                settings.default_latitude,
                settings.default_longitude,
                pd.Timestamp(day),
                days=n,
                allow_fallback=False,
            ).series
            for day, n in [("2026-10-01", 30), ("2026-10-31", 30), ("2026-11-30", 1), ("2026-12-01", 16)]
        ]
    )
    winter = pd.concat(
        [
            weather.get(
                settings.default_latitude,
                settings.default_longitude,
                pd.Timestamp(day),
                days=30,
                allow_fallback=False,
            ).series
            for day in ("2025-12-01", "2025-12-31", "2026-01-30", "2026-03-01")
        ]
    )
    data = json.loads((REFERENCE / "dispatch.json").read_text())
    client = APIClient()
    frames = {}
    for hp in (2, 3, 4):
        raw = fetch(client, hp)
        frames[hp] = inputs(hp, raw, outdoor)
        thermal_frame = frames[hp]
        if hp == 3:
            thermal_frame = inputs(hp, raw, pd.concat([winter, outdoor]), pd.Timestamp("2025-12-01", tz=ZONE))
            thermal_frame.loc[thermal_frame.out.isna(), "kw"] = np.nan
        thermal(hp, thermal_frame, data)
        train(hp, frames[hp], folder)
        blend(hp, frames[hp], folder)
    (folder / "dispatch.json").write_text(json.dumps(data, indent=2))
    report = {
        hp: dict(previous=compare(hp, f, REFERENCE), candidate=compare(hp, f, folder))
        for hp, f in frames.items()
    }
    annotate(folder, report)
    (folder / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
