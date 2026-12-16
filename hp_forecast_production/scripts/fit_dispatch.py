"""Fit power and net-heat models on reviewed meter periods only."""
import json
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.calibrate_rc2 import WINDOWS, fetch, prepare, windows, fit, rollout, score
from src.config import settings
from src.data.api_client import APIClient
from src.optimization.dispatch import Electrical, MODEL_FILE
from src.optimization.setpoint import SetpointModel


def electrical_fit(f):
    y = f.kw.to_numpy()
    if len(y) < 1000 or np.min(y) < 0:
        raise ValueError("Insufficient clean heating data")
    # Two-centre least-squares split of observed power, inferred from training only.
    centres = np.quantile(y, [.1, .9])
    for _ in range(50):
        cut = centres.mean()
        on = y > cut
        if min(on.sum(), (~on).sum()) < 100:
            raise ValueError("Cannot identify two electrical states")
        new = np.array([y[~on].mean(), y[on].mean()])
        if np.allclose(new, centres):
            break
        centres = new
    sp, out, air = f.sp.to_numpy(), f.out.to_numpy(), f.air.to_numpy()
    x = Electrical.features(sp, out)
    # Restrict the effect of water temperature to preserve physical direction.
    fit_on = lsq_linear(x[on], y[on], bounds=([-np.inf, 0., 0.], np.inf))
    curve = lsq_linear(np.column_stack([np.ones(len(y)), out]), sp, bounds=([-np.inf,-np.inf], [np.inf,0.]))
    design = SetpointModel.compressor_features(sp, out, air)

    def logistic(beta):
        z = design @ beta
        loss = np.logaddexp(0., z).sum() - on @ z + beta @ beta / 8.
        return loss, design.T @ (expit(z)-on) + beta/4.

    gate = minimize(logistic, np.zeros(5), jac=True, method="L-BFGS-B",
                    bounds=[(None,None), (0.,None), (0.,None), (0.,None), (0.,None)])
    if not (gate.success and curve.success and fit_on.success):
        raise ValueError("Power calibration failed to converge")
    return Electrical(float(y[~on].mean()), float(cut), float(np.quantile(y[on], .99)),
                      fit_on.x.tolist(), gate.x.tolist(), curve.x.tolist())


def calibrate(hp, raw):
    meters, net, sensory, meter = raw
    meter_id, = meters
    start, split, end = WINDOWS[hp]
    frame = prepare(net, sensory, meter)
    local = frame.index.tz_convert(settings.timezone).tz_localize(None)
    work = frame.copy()
    work["air"] = work.air.ffill(limit=4)
    sp = sensory.set_index(pd.to_datetime(sensory.timestamp, utc=True).dt.ceil("15min")).set_temperature
    work["sp"] = sp.groupby(level=0).mean().reindex(work.index).ffill(limit=7)
    clean = local.month.isin([10,11,12,1,2,3,4]) & work.sp.between(24,65)
    train = work[clean & (local >= start) & (local < split)].dropna()
    test = work[clean & (local >= split) & (local < end)].dropna()
    el = electrical_fit(train)
    sp, out, air, y = (test[k].values for k in ("sp","out","air","kw"))
    if len(y) < 100 or np.min(y) < 0:
        raise ValueError("Invalid holdout power")
    old = SetpointModel.load_for(hp)[0].power(sp, out, air)
    predicted = el.expected(sp, out, air)
    # Standby is billed but does not produce compressor heat.
    frame.loc[frame.kw < 0, "kw"] = np.nan
    frame["kw"] = (frame.kw-el.idle).clip(lower=0.)
    thermal, intervals = fit(windows(frame, start, split))
    holdout = windows(frame, split, end)
    v = score(rollout(thermal, holdout), holdout)

    def metrics(p):
        return dict(mae_kw=float(np.mean(abs(p-y))), bias_kw=float(np.mean(p-y)),
                    r2=float(1-np.mean((p-y)**2)/np.var(y)))
    return dict(meter_id=meter_id, train_start=start, holdout_start=split, end_exclusive=end,
                electrical=asdict(el), thermal=asdict(thermal), thermal_intervals=intervals,
                validation=dict(train_count=len(train), test_count=len(test), old=metrics(old),
                                new=metrics(predicted), thermal_mae_c=v["mae_c"]))


def main(source=None):
    if source is None:
        client = APIClient()
        source = lambda h: fetch(client, h)
    results = {}
    for h in (2,3,4):
        r = calibrate(h, source(h))
        print(h, r["electrical"], r["validation"], r["thermal"])
        results[h] = r
    MODEL_FILE.parent.mkdir(exist_ok=True, parents=True)
    MODEL_FILE.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
