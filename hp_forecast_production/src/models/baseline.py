"""Direct multi-lead Mamba forecast of normal operation for the live MPC comparison."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from ..config import settings, PROJECT_ROOT
from .mamba_model import MambaForecastModel

ROOT = PROJECT_ROOT / "data/calibration"
LOOKBACK = 16
ARCH = dict(input_dim=9, hidden_dim=32, num_layers=1, d_state=4, expand=1)
STEP = pd.Timedelta(minutes=15)


def meter_series(meter, zone):
    idx = pd.DatetimeIndex(meter.timestamp)
    if idx.tz is None:
        idx = idx.tz_localize(zone, ambiguous="NaT", nonexistent="NaT")
    return (
        pd.Series(meter.avgPower.values / 1000.0, index=idx.tz_convert("UTC"))
        .groupby(level=0)
        .mean()
        .sort_index()
    )


def hp2_magnitude(series, hp):
    # Only for the dedicated load since the observed polarity change. Keep raw API data intact.
    if hp != 2:
        return series
    return series.mask(series.index >= pd.Timestamp("2026-04-29 13:45", tz=settings.timezone), series.abs())


def features(hist, weather, index, lead, scale):
    hours = index.tz_convert(settings.timezone)
    phase = (hours.hour.to_numpy() + hours.minute.to_numpy() / 60) * np.pi / 12
    inputs = np.column_stack(
        [np.sin(phase), np.cos(phase), (weather - 10) / 10, lead / 100, (hours.dayofweek >= 5).astype(float)]
    )
    x = hist / scale
    return np.concatenate(
        [
            x[:, :, None],
            np.repeat(x.mean(1)[:, None, None], LOOKBACK, 1),
            np.repeat(x[:, -1, None, None], LOOKBACK, 1),
            np.repeat(x.std(1)[:, None, None], LOOKBACK, 1),
            np.repeat(inputs[:, None, :], LOOKBACK, 1),
        ],
        axis=2,
    ).astype("float32")


def level(history, origin):
    """Causal local load level. Short histories still require 16 valid recent slots."""
    idx = pd.date_range(end=origin - STEP, periods=288, freq=STEP)
    values = history.reindex(idx).to_numpy(dtype=float)
    values = np.where(np.isfinite(values) & (values >= 0), values, np.nan)
    if not np.isfinite(values[-LOOKBACK:]).all():
        raise ValueError("Incomplete history")
    return 0.5 * (np.nanmean(values[-96:]) + np.nanmean(values))


def predict(hp, history, grid, outdoor, *, root=None):
    package = torch.load((root or ROOT) / f"baseline_hp{hp}.pt", map_location="cpu", weights_only=True)
    if package["hp"] != hp:
        raise ValueError("Wrong baseline model")
    past = history.reindex(pd.date_range(end=grid[0] - STEP, periods=LOOKBACK, freq=STEP))
    if not np.isfinite(past).all() or (past < 0).any():
        raise ValueError("Incomplete history")

    def run(component):
        if component["hp"] != hp:
            raise ValueError("Wrong baseline component")
        model = MambaForecastModel(**ARCH)
        model.load_state_dict(component["weights"])
        model.eval()
        x = features(
            np.tile(past.values, (len(grid), 1)),
            np.asarray(outdoor),
            grid,
            np.arange(1, len(grid) + 1),
            component["scale"],
        )
        with torch.inference_mode():
            values = model(torch.from_numpy(x)).numpy() * component["scale"]
        if component.get("mode") == "residual":
            values = level(history, grid[0]) + component["shrink"] * values
        if not np.isfinite(values).all():
            raise ValueError("Invalid prediction")
        return np.clip(values, 0.0, component["cap"])

    values = run(package)
    if "reference" in package:
        weight = package["blend"]
        if not 0 <= weight <= 1:
            raise ValueError("Invalid blend weight")
        values = weight * values + (1 - weight) * run(package["reference"])
    return values, package["validation"]
