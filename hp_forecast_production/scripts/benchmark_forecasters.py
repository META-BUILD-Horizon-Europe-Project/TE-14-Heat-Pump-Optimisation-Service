"""Day-ahead heat pump load benchmark: naive baselines, gradient boosting and Mamba.

Offline: reads the inputs.csv saved by Train_Mamba_HP_2_3_4.ipynb. It writes only to a new
experiment folder and never touches data/calibration or any device.

    python scripts/benchmark_forecasters.py data/backtest/mamba_runs/<run>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.optimization.validation import metrics

ZONE = "Europe/Athens"
H = 96
SLOT_DAYS = 7
ORIGINS_LOCAL_HOURS = (0, 6, 12, 18)
SEED = 7
PARAMS = dict(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=40,
              l2_regularization=1.0, random_state=SEED)


def slot_mean(kw: pd.Series, days: int = SLOT_DAYS) -> pd.Series:
    """Mean of the same quarter-hour over the previous days, known at any origin up to 24 h earlier."""
    return pd.concat([kw.shift(H * k) for k in range(1, days + 1)], axis=1).mean(axis=1)


def features(frame: pd.DataFrame, origins: pd.DatetimeIndex) -> pd.DataFrame:
    kw, out = frame.kw, frame.out
    slot7, yday = slot_mean(kw), kw.shift(H)
    mean24 = kw.rolling(H, min_periods=H // 2).mean()
    mean72 = kw.rolling(3 * H, min_periods=H).mean()
    last1h = kw.rolling(4, min_periods=2).mean()
    out24 = out.rolling(H, min_periods=H // 2).mean()
    rows = []
    for o in origins:
        # o is the first forecast slot. Everything measured is taken strictly before it.
        last = o - pd.Timedelta(minutes=15)
        t = pd.date_range(o, periods=H, freq="15min")
        if t[-1] > frame.index[-1]:
            continue
        local = t.tz_convert(ZONE)
        part = pd.DataFrame({
            "origin": o, "h": np.arange(1, H + 1),
            "hour_sin": np.sin(2 * np.pi * (local.hour + local.minute / 60) / 24),
            "hour_cos": np.cos(2 * np.pi * (local.hour + local.minute / 60) / 24),
            "weekend": (local.dayofweek >= 5).astype(float),
            "out": out.reindex(t).to_numpy(),
            "out_1h_ago": out.shift(4).reindex(t).to_numpy(),
            "out_change_3h": (out - out.shift(12)).reindex(t).to_numpy(),
            "out_vs_origin": out.reindex(t).to_numpy() - out.get(last, np.nan),
            "out_mean24": out24.get(last, np.nan),
            "slot7": slot7.reindex(t).to_numpy(), "yday": yday.reindex(t).to_numpy(),
            "mean24": mean24.get(last, np.nan), "mean72": mean72.get(last, np.nan),
            "last1h": last1h.get(last, np.nan),
            "target": kw.reindex(t).to_numpy(),
        }, index=t)
        rows.append(part)
    return pd.concat(rows)


def origins(frame, a, b, hours):
    local = frame.index.tz_convert(ZONE)
    keep = (frame.index >= a) & (frame.index < b) & np.isin(local.hour, hours) & (local.minute == 0)
    return frame.index[keep]


def usable_days(frame, a, b):
    """Midnight origins with a full 96-slot day, complete weather and 16 valid readings before it."""
    keep = []
    for o in origins(frame, a, b, (0,)):
        t = pd.date_range(o, periods=H, freq="15min")
        if t[-1].tz_convert(ZONE).date() != o.tz_convert(ZONE).date():
            continue  # clock change
        past = frame.kw[frame.index < o].tail(16)
        if len(past) < 16 or past.isna().any() or frame.out.reindex(t).isna().any():
            continue
        keep.append(o)
    return pd.DatetimeIndex(keep)


X_COLS = ["h", "hour_sin", "hour_cos", "weekend", "out", "out_1h_ago", "out_change_3h", "out_vs_origin",
          "out_mean24", "slot7", "yday", "mean24", "mean72", "last1h"]


def base_of(d):
    return d.slot7.fillna(d.mean24).fillna(d.mean72).fillna(0.0)


def fit(train: pd.DataFrame, residual: bool):
    train = train.dropna(subset=["target"])
    y = train.target - (base_of(train) if residual else 0.0)
    return HistGradientBoostingRegressor(**PARAMS).fit(train[X_COLS], y)


def predict(model, d: pd.DataFrame, residual: bool):
    p = model.predict(d[X_COLS]) + (base_of(d).to_numpy() if residual else 0.0)
    return pd.Series(np.clip(p, 0, None), index=d.index)


def day_rows(d, days):
    return d[d.origin.isin(days)]


def score(y, p):
    ok = y.notna() & p.notna()
    return metrics(y[ok].to_numpy(), p[ok].to_numpy())


def run(folder: Path):
    inputs = pd.read_csv(folder / "inputs.csv")
    inputs["utc"] = pd.to_datetime(inputs.utc, utc=True)
    manifest = json.loads((folder / "manifest.json").read_text())
    start, tune, test, stop = (pd.Timestamp(manifest[k]) for k in
                               ("train_start", "tune_start", "test_start", "end_exclusive"))
    mamba = pd.read_csv(folder / "predictions.csv")
    mamba["utc"] = pd.to_datetime(mamba.utc, utc=True)
    out_dir = folder.parent.parent / "forecast_benchmarks" / folder.name
    out_dir.mkdir(parents=True, exist_ok=True)
    table, traces = [], []
    for hp in manifest["pumps"]:
        f = inputs[inputs.hp == hp].set_index("utc").sort_index()[["kw", "out"]]
        f.loc[f.kw < 0, "kw"] = np.nan
        all_o = origins(f, start + pd.Timedelta(days=SLOT_DAYS), stop, ORIGINS_LOCAL_HOURS)
        data = features(f, all_o)
        train = data[data.index < tune]
        train = train[train.origin < tune - pd.Timedelta(days=1)]
        tune_days = usable_days(f, tune, test)
        test_days = usable_days(f, test, stop)
        tune_rows, test_rows = day_rows(data, tune_days), day_rows(data, test_days)
        models = {name: fit(train, name.endswith("residual")) for name in ("gbm_direct", "gbm_residual")}
        tune_pred = {"slot7_mean": base_of(tune_rows)}
        tune_pred.update({n: predict(m, tune_rows, n.endswith("residual")) for n, m in models.items()})
        tune_scores = {n: score(tune_rows.target, p)["rmse_kw"] for n, p in tune_pred.items()}
        # Blend weight between the best GBM and the slot mean, tuned on the tuning days only.
        best = min(("gbm_direct", "gbm_residual"), key=tune_scores.get)
        ws = np.linspace(0, 1, 21)
        errs = [score(tune_rows.target, w * tune_pred[best] + (1 - w) * tune_pred["slot7_mean"])["rmse_kw"]
                for w in ws]
        w = float(ws[int(np.argmin(errs))])
        # Refit on everything before the test period (hyper-parameters fixed), then score once.
        refit = data[data.origin < test - pd.Timedelta(days=1)]
        final = fit(refit, best.endswith("residual"))
        pred = pd.DataFrame({"measured": test_rows.target, "slot7_mean": base_of(test_rows),
                             "yesterday": test_rows.yday.fillna(base_of(test_rows)),
                             "prev_24h_mean": test_rows.mean24,
                             "gbm": predict(final, test_rows, best.endswith("residual"))})
        pred["blend"] = w * pred.gbm + (1 - w) * pred.slot7_mean
        m = mamba[mamba.hp == hp].set_index("utc").installed
        pred["mamba_installed"] = m.reindex(pred.index)
        pred = pred.dropna(subset=["measured", "mamba_installed", "slot7_mean", "gbm"])
        pred["hp"] = hp
        traces.append(pred)
        for name in ("mamba_installed", "prev_24h_mean", "yesterday", "slot7_mean", "gbm", "blend"):
            r = score(pred.measured, pred[name])
            r.update(hp=hp, model=name, intervals=len(pred),
                     measured_kwh=pred.measured.sum() / 4, predicted_kwh=pred[name].sum() / 4)
            table.append(r)
        table.append(dict(hp=hp, model=f"(tuning rmse: {best}={tune_scores[best]:.4f}, "
                                       f"slot7={tune_scores['slot7_mean']:.4f}, blend w={w:.2f})"))
    report = pd.DataFrame(table)
    pd.concat(traces).to_csv(out_dir / "predictions.csv", index_label="utc")
    report.to_csv(out_dir / "metrics.csv", index=False)
    cols = ["hp", "model", "mae_kw", "rmse_kw", "r2", "bias_kw", "measured_kwh", "predicted_kwh"]
    print(report[[c for c in cols if c in report]].round(4).to_string(index=False))
    print("\nSaved to", out_dir)


if __name__ == "__main__":
    run(Path(sys.argv[1]).expanduser().resolve())
