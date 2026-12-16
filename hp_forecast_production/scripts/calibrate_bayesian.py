"""Offline, paired hierarchical Bayesian fits. Writes candidates only, never live models."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import settings
from src.data.api_client import APIClient
from src.data.history import HistoryProvider, POWER_COL, SP_COL
from src.data.registry import get_site
from src.optimization.setpoint import SetpointModel, SetpointModelParams
from src.optimization.thermal import ThermalModelParams

# Local, half-open windows based on the observed meter changes. Keep whole change days out.
WINDOWS = {
    3: ("2025-10-01", "2026-10-01", "2026-12-17"),
    2: ("2025-10-01", "2026-03-01", "2026-04-29"),
    4: ("2026-02-14", "2026-10-01", "2026-12-17"),
}
START = "2025-10-01"
END = "2026-12-17"
TIN, TOUT = "temperature", "outside_temperature"


def samples(frame, start, end, kind):
    # Leave space for the two-bin interpolation of controller and climate data.
    f = frame.loc[(frame.index >= pd.Timestamp(start)) &
                  (frame.index < pd.Timestamp(end) - pd.Timedelta(hours=1))].copy()
    f = f[f.index.month.isin([10, 11, 12, 1, 2, 3, 4])]
    if (f[POWER_COL] < 0).any():
        raise ValueError(f"Negative meter data inside reviewed window {start}..{end}")
    if kind == "thermal":
        f["next"] = f[TIN].reindex(f.index + pd.Timedelta(minutes=15)).to_numpy()
        cols = [TIN, TOUT, POWER_COL, "next"]
    else:
        cols = [TIN, TOUT, POWER_COL, SP_COL]
        f = f[f[SP_COL].between(24, 65)]
        if kind == "active_setpoint":
            f = f[f[POWER_COL] > .3]
    return f[cols].replace([np.inf, -np.inf], np.nan).dropna()


def specification(kind):
    # Weak physical priors in unconstrained coordinates. The HP3 posterior
    # supplies the centre of the site's conditional prior in each paired fit.
    if kind == "thermal":
        p = ThermalModelParams.default()
        return (("a", "b", "c", "d"), np.array([logit(p.a), np.log(p.b), np.log(p.c), p.d]),
                np.array([1., 1., 1., .4]), np.array([.7, .7, .9, .2]), .05)
    return (SetpointModel.FITTED, np.log([.12, .08, .3, .3]),
            np.array([1.5, 1., 1.5, 1.5]), np.array([1.2, 1., 1.2, 1.2]), .2)


def physical(z, kind):
    if kind == "thermal":
        a, b, c, d = z
        return np.array([expit(a), np.exp(b), np.exp(c), d])
    return np.exp(z)


def predictor(f, kind):
    tin, tout, power = (f[k].to_numpy() for k in (TIN, TOUT, POWER_COL))
    if kind == "thermal":
        return f["next"].to_numpy(), lambda p: p[0]*tin + p[1]*tout + p[2]*power + p[3]
    sp = f[SP_COL].to_numpy()

    def predict(p):
        return SetpointModel(SetpointModelParams(**dict(zip(SetpointModel.FITTED, p)))).power(sp, tout, tin)
    return power, predict


def laplace(loss, optimum):
    # Central second differences in standardised latent coordinates.
    step = np.eye(len(optimum)) * 1e-4
    h = np.empty((len(step), len(step)))
    for i, u in enumerate(step):
        for j, v in enumerate(step[:i+1]):
            h[i, j] = h[j, i] = (loss(optimum+u+v) - loss(optimum+u-v)
                                 - loss(optimum-u+v) + loss(optimum-u-v)) / 4e-8
    np.linalg.cholesky(h)
    return np.linalg.inv(h)


def fit(reference, train, test, kind):
    paired = reference is not None
    if len(train) < 500 or (paired and len(reference) < 500) or len(test) < 100:
        raise ValueError(f"Too few {kind} observations for a validated fit")
    names, centre, spread, deviation, scale = specification(kind)
    datasets = [predictor(train, kind)]
    if paired:
        datasets.insert(0, predictor(reference, kind))
    dimension = 5 * len(datasets)

    def unpack(x):
        ref = centre + spread*x[:4]
        return (ref, ref + deviation*x[4:8]) if paired else (ref,)

    def loss(x):
        # Standard normal latent variables and independent Student-t(4)
        # residuals with a separate log-normal noise scale per building.
        total = .5 * (x @ x)
        for z, (y, predict), noise in zip(unpack(x), datasets, x[-len(datasets):]):
            residual = (y - predict(physical(z, kind))) / (scale*np.exp(noise))
            total += len(y)*noise + 2.5*np.log1p(residual**2 / 4).sum()
        return total

    result = minimize(loss, np.zeros(dimension), method="L-BFGS-B", bounds=[(-7, 7)]*dimension,
                      options={"ftol": 1e-12, "maxiter": 2000, "maxfun": 50000})
    if not result.success or np.max(np.abs(result.x)) >= 6.999:
        raise ValueError(f"Unreliable {kind} mode: {result.message}")
    cov = laplace(loss, result.x)
    ref, target = unpack(result.x)[0], unpack(result.x)[-1]
    design = np.hstack([np.diag(spread), np.diag(deviation), np.zeros((4, 2))])
    if not paired:
        design = np.column_stack([np.diag(spread), np.zeros(4)])
    width = 1.96*np.sqrt(np.diag(design @ cov @ design.T))
    y, predict = predictor(test, kind)
    error = predict(physical(target, kind)) - y
    mae = float(np.abs(error).mean())
    ref_mae = float(np.abs(predict(physical(ref, kind)) - y).mean())
    metrics = dict(mae=mae, reference_mae=ref_mae if paired else None)
    params = dict(zip(names, physical(target, kind)))
    if kind == "thermal":
        ThermalModelParams(**params).validate()
        persistence = float(np.abs(y - test[TIN].values).mean())
        metrics["persistence_mae"] = persistence
        passed = len(train) >= 2000 and mae < .95*persistence and params["c"] >= .005
    else:
        if np.var(y) == 0:
            raise ValueError("Constant holdout power")
        metrics["r2"] = float(1 - np.mean(error**2)/np.var(y))
        passed = metrics["r2"] >= .2
    return dict(train_n=len(train), reference_n=len(reference) if paired else 0, test_n=len(test),
                parameters=params, hp3_parameters=dict(zip(names, physical(ref, kind))),
                approximate_95_percent_intervals=dict(zip(names, np.column_stack(
                    [physical(target-width, kind), physical(target+width, kind)]).tolist())),
                noise_scale=float(scale*np.exp(result.x[-1])), holdout=metrics,
                passes_validation=bool(passed and (not paired or mae < ref_mae)))


def compressor_fit(train, test, candidate):
    """Fit a probabilistic ON/OFF gate without using observed power at prediction time."""
    threshold = .3
    on = (train[POWER_COL].values > threshold).astype(float)
    if min(on.sum(), (1-on).sum()) < 100:
        raise ValueError("Too few ON or OFF examples")
    inputs = [SP_COL, TOUT, TIN]
    x = SetpointModel.compressor_features(*train[inputs].values.T)

    def loss(beta):
        # Logistic MAP, independent N(0, 2^2) priors.
        logits = x @ beta
        return (np.logaddexp(0., logits).sum() - on @ logits + beta @ beta / 8,
                x.T @ (expit(logits) - on) + beta / 4)

    # Preserve monotonicity of the forward map for bisection in the planner.
    bounds = [(None, None)] * x.shape[1]
    bounds[1] = (0., None)
    fit_gate = minimize(loss, np.zeros(x.shape[1]), jac=True, bounds=bounds, method="L-BFGS-B")
    if not fit_gate.success:
        raise ValueError(fit_gate.message)
    gate = dict(coefficients=fit_gate.x.tolist(), threshold_kw=threshold,
                standby_kw=float(train.loc[on == 0, POWER_COL].mean()))
    slope, intercept = np.polyfit(train[TOUT], train[SP_COL], 1)
    model = SetpointModel(SetpointModelParams(**candidate["active_setpoint"]["parameters"],
                         compressor=gate, hc_intercept=float(intercept), hc_slope=float(slope)))
    args = test[inputs].values.T
    observed = test[POWER_COL].values
    prob = model.on_probability(*args)
    expected = model.power(*args)
    continuous = SetpointModel(SetpointModelParams(**candidate["setpoint"]["parameters"]))
    baseline = continuous.power(*args)

    def scores(yhat):
        error = yhat - observed
        return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                    r2=float(1-np.mean(error**2)/np.var(observed)),
                    mean_bias_kw=float(error.mean()))

    metrics, old = scores(expected), scores(baseline)
    # The legacy file may have seen these dates. Only use it to diagnose scale.
    legacy = None
    if settings.setpoint_model_path.is_file():
        saved = SetpointModel.load()
        if "calibrated_at" in saved.p.metadata:
            legacy = scores(saved.power(*args))
    status = observed > threshold
    passed = metrics["r2"] >= .2 and metrics["mae"] < old["mae"]
    return dict(train_n=len(train), test_n=len(test), parameters=vars(model.p),
                holdout=metrics, continuous_holdout=old, legacy_diagnostic_only=legacy, passes_validation=bool(passed),
                observed_on_fraction=float(status.mean()), predicted_on_fraction=float(prob.mean()),
                brier_score=float(np.mean((prob-status)**2)),
                constant_brier_score=float(np.mean((on.mean()-status)**2)))


def audit(f):
    power = f[POWER_COL].dropna()
    if power.empty:
        raise ValueError("No meter readings")
    negative = power[power < 0]
    return dict(readings=len(power), negative=len(negative),
                first_negative=str(negative.index.min()) if len(negative) else None,
                last_negative=str(negative.index.max()) if len(negative) else None,
                monthly_negative_fraction={str(k): float(v) for k, v in
                    (power < 0).groupby(power.index.to_period("M")).mean().items()})


def calibrate(frames):
    report = {"method": "HP3 single-site and paired hierarchical Student-t MAP with Laplace intervals",
              "reference": 3, "active": False, "meter_audit": {h: audit(f) for h, f in frames.items()},
              "candidates": {}}
    for hp, (start, split, end) in WINDOWS.items():
        candidate = dict(start=start, holdout_start=split, end_exclusive=end)
        for kind in ("setpoint", "active_setpoint", "thermal"):
            reference = samples(frames[3], START, split, kind) if hp != 3 else None
            train = samples(frames[hp], start, split, kind)
            test = samples(frames[hp], split, end, kind)
            candidate[kind] = fit(reference, train, test, kind)
            print(hp, kind, candidate[kind]["holdout"], candidate[kind]["passes_validation"])
        train = samples(frames[hp], start, split, "setpoint")
        test = samples(frames[hp], split, end, "setpoint")
        candidate["compressor"] = compressor_fit(train, test, candidate)
        print(hp, "compressor", candidate["compressor"]["holdout"])
        continuous = candidate["setpoint"]
        curve = candidate["compressor"]["parameters"]
        continuous["parameters"].update({key: curve[key] for key in ("hc_intercept", "hc_slope")})
        report["candidates"][hp] = candidate
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/calibration"))
    args = parser.parse_args()
    client = APIClient()
    provider = HistoryProvider(client)
    frames, meters = {}, {}
    for hp in (3, 2, 4):
        building = get_site(hp).building_id
        meter, = client.devices_for_building("shelly", building)
        meters[hp] = meter
        frames[hp] = provider.frame(hp, building, START, END, signed_power=True)
    report = calibrate(frames)
    report["meter_ids"] = meters
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "bayesian_candidates.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    hp3 = report["candidates"][3]
    if hp3["setpoint"]["passes_validation"]:
        params = SetpointModelParams(**hp3["setpoint"]["parameters"])
        params.metadata = dict(heatpump_id=3, meter_id=meters[3], method=report["method"],
                               train_period=[hp3["start"], hp3["holdout_start"]],
                               end_exclusive=True, test_metrics=hp3["compressor"]["continuous_holdout"],
                               note="Offline continuous model. Validate thermal integration before activation.")
        SetpointModel(params).save(args.output_dir / "hp3_continuous_candidate.json")
    print("Offline candidates saved to", path)


if __name__ == "__main__":
    main()
