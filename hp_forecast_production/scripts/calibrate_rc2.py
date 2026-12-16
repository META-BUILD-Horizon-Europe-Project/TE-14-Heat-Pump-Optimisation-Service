"""Fit offline Bayesian air/fabric thermal models and backtest 96-step rollouts."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.calibrate_bayesian import WINDOWS, laplace
from src.config import settings
from src.data.api_client import APIClient
from src.data.registry import get_site
from src.optimization.rc2 import RC2Params
from src.optimization.thermal import (ThermalModel, ThermalModelParams,
                                      load_thermal_params, thermal_params_dict)

# Prior medians and log standard deviations. Fix COP to avoid scale non-identifiability.
CENTRE = np.array([6., 1., 2., 15., .6])
SPREAD = np.array([1., 1., 1., 1., 1.2])
STEP = pd.Timedelta(minutes=15)


def prepare(net, sensory, meter):
    def series(data, field, how):
        index = pd.to_datetime(data.timestamp, utc=True)
        index = index.dt.ceil("15min") if how == "end" else index.dt.floor("15min")
        return pd.to_numeric(data[field], errors="coerce").groupby(index).mean()

    # Bucket indoor samples at the next boundary so no initial state sees future data.
    f = pd.concat([series(net, "temperature", "end"), series(sensory, "outside_temperature", "end"),
                   series(meter, "avgPower", "start") / 1000], axis=1).sort_index().asfreq("15min")
    f.columns = ["air", "out", "kw"]
    f["out"] = f.out.ffill(limit=7)
    return f.replace([np.inf, -np.inf], np.nan)


def windows(f, start, end):
    """Select non-overlapping 24h windows with measured initial and final temperatures."""
    local = f.index.tz_convert(settings.timezone)
    use = ((local >= pd.Timestamp(start, tz=settings.timezone)) &
           (local < pd.Timestamp(end, tz=settings.timezone)) &
           local.month.isin([10, 11, 12, 1, 2, 3, 4]))
    ok = use & f.air.notna().values
    air, out, kw = f.to_numpy().T
    chosen, dates = [], []
    for i in np.flatnonzero(ok & (local.hour < 6)):
        if chosen and (i < chosen[-1]+96 or local[i].date() == local[chosen[-1]].date()):
            continue
        j = i + 96
        if j >= len(f) or not ok[j] or not use[i:j+1].all() or ok[i+1:j+1].sum() < 18:
            continue
        if not (np.isfinite(out[i:j]).all() and (kw[i:j] >= 0).all()):
            continue
        chosen.append(i)
        dates.append(local[i].isoformat())
    if not chosen:
        raise ValueError(f"No valid days in {start}..{end}")
    idx = np.array(chosen)[:, None] + np.arange(96)
    return dict(start=dates, initial=air[chosen], power=kw[idx], outdoor=out[idx], target=air[idx+1])


def rollout(params, days):
    """Vectorise days while retaining both latent states throughout each day."""
    a, b = params.matrices()
    state = np.tile(days["initial"], (2, 1))
    u = (b[:, 0, None, None]*days["outdoor"] + b[:, 1, None, None]*days["power"]
         + b[:, 2, None, None])
    output = np.empty_like(days["power"], dtype=float)
    for k in range(96):
        state = a @ state + u[:, :, k]
        output[:, k] = state[0]
    return output


def decode(z):
    return CENTRE * np.exp(z*SPREAD)


def fit(days):
    if len(days["start"]) < 15:
        raise ValueError("Insufficient independent training days")

    def loss(z):
        # Robust Student-t(4) composite likelihood, scale 0.5 C. Temper to
        # four effective observations per day for serially correlated residuals.
        error = rollout(RC2Params(*decode(z)), days) - days["target"]
        return .5*(z @ z) + 10*np.nanmean(np.log1p(error**2), axis=1).sum()

    result = minimize(loss, np.zeros(5), method="L-BFGS-B", bounds=[(-5, 5)]*5,
                      options={"ftol": 1e-12})
    if not result.success or np.max(np.abs(result.x)) >= 4.999:
        raise ValueError(f"Unreliable 2R2C fit: {result.message}")
    cov = laplace(loss, result.x)
    width = 1.96*np.sqrt(np.diag(cov))
    params = RC2Params(*decode(result.x)).validate()
    bounds = np.column_stack([decode(result.x-width), decode(result.x+width)])
    return params, dict(zip(vars(params), bounds.tolist()))


def score(pred, days):
    err = pred-days["target"]
    abs_err = np.abs(err)
    daily = np.nanmean(abs_err, axis=1)
    return dict(mae_c=float(daily.mean()), rmse_c=float(np.sqrt(np.nanmean(err**2, axis=1).mean())),
                bias_c=float(np.nanmean(err, axis=1).mean()),
                endpoint_mae_c=float(abs_err[:, -1].mean()),
                quarter_mae_c=[float(np.nanmean(v)) for v in np.split(abs_err, 4, axis=1)],
                daily_mae_c=daily.tolist())


def compare(hp, raw, previous):
    meters, net, sensory, meter = raw
    meter_id, = meters
    f = prepare(net, sensory, meter)
    start, split, end = WINDOWS[hp]
    train = windows(f, start, split)
    test = windows(f, split, end)
    if len(test["start"]) < 10:
        raise ValueError("Insufficient holdout days")
    params, intervals = fit(train)
    current = load_thermal_params(hp)
    models = {"current": current, "2R2C": params}
    if previous:
        models["previous_bayesian"] = ThermalModelParams(**previous[str(hp)]["thermal"]["parameters"])
    scores = {"persistence": score(np.broadcast_to(test["initial"][:, None], test["target"].shape), test)}
    for name, par in models.items():
        model = ThermalModel(par)
        pred = np.stack([model.simulate(p, t, o)[1:] for p, t, o in
                         zip(test["power"], test["initial"], test["outdoor"])])
        if name == "2R2C":
            np.testing.assert_allclose(pred, rollout(params, test), atol=1e-9)
        scores[name] = score(pred, test)
    delta = np.subtract(scores["2R2C"]["daily_mae_c"], scores["current"]["daily_mae_c"])
    rng = np.random.default_rng(42)
    boot = rng.choice(delta, (5000, len(delta))).mean(axis=1)
    return dict(meter_id=meter_id, train_days=len(train["start"]), test_days=len(test["start"]),
                holdout_start=split, end_exclusive=end, test_origins=test["start"],
                observations=int(np.isfinite(test["target"]).sum()), scores=scores,
                parameters={name: thermal_params_dict(par) for name, par in models.items()},
                approximate_95_percent_intervals=intervals,
                paired_mae_delta_c=float(delta.mean()), days_better=int((delta < 0).sum()),
                paired_day_bootstrap_95_c=np.quantile(boot, [.025, .975]).tolist())


def fetch(client, hp):
    b = get_site(hp).building_id
    span = ("2025-09-30", "2026-12-17")
    return (client.devices_for_building("shelly", b), client.fetch_netatmo(b, *span),
            client.fetch_sensory(hp, *span), client.fetch_shelly(b, *span))


def main(source=None):
    folder = Path("data/calibration")
    folder.mkdir(parents=True, exist_ok=True)
    prior = folder / "bayesian_candidates.json"
    previous = json.loads(prior.read_text())["candidates"] if prior.exists() else None
    if source is None:
        client = APIClient()
        source = lambda hp: fetch(client, hp)
    report = {}
    for hp in [2, 3, 4]:
        result = compare(hp, source(hp), previous)
        report[hp] = result
        print(hp, result["train_days"], result["test_days"], result["observations"], result["days_better"])
        print(result["parameters"]["2R2C"], result["paired_day_bootstrap_95_c"])
        for k, s in result["scores"].items():
            print(k, *(round(s[m], 4) for m in ["mae_c", "rmse_c", "bias_c", "endpoint_mae_c"]))
    candidates = {h: r["parameters"]["2R2C"] for h, r in report.items()}
    for name, data in [("rc2_validation", report), ("rc2_candidates", candidates)]:
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
