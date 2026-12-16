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
    return pd.Series(meter.avgPower.values/1000., index=idx.tz_convert("UTC")).groupby(level=0).mean().sort_index()


def hp2_magnitude(series, hp):
    # Only for the dedicated load since the observed polarity change. Keep raw API data intact.
    if hp != 2:
        return series
    return series.mask(series.index >= pd.Timestamp("2026-04-29 13:45",tz=settings.timezone), series.abs())


def features(hist, weather, index, lead, scale):
    hours = index.tz_convert(settings.timezone)
    phase = (hours.hour.to_numpy()+hours.minute.to_numpy()/60)*np.pi/12
    inputs = np.column_stack([np.sin(phase), np.cos(phase), (weather-10)/10,
                              lead/100, (hours.dayofweek >= 5).astype(float)])
    x = hist/scale
    return np.concatenate([x[:,:,None], np.repeat(x.mean(1)[:,None,None], LOOKBACK, 1),
                           np.repeat(x[:,-1,None,None], LOOKBACK, 1),
                           np.repeat(x.std(1)[:,None,None], LOOKBACK, 1),
                           np.repeat(inputs[:,None,:], LOOKBACK, 1)], axis=2).astype("float32")


def predict(hp, history, grid, outdoor):
    package = torch.load(ROOT/f"baseline_hp{hp}.pt", map_location="cpu", weights_only=True)
    if package["hp"] != hp:
        raise ValueError("Wrong baseline model")
    model = MambaForecastModel(**ARCH)
    model.load_state_dict(package["weights"])
    model.eval()
    past = history.reindex(pd.date_range(end=grid[0]-STEP, periods=LOOKBACK, freq=STEP))
    if not np.isfinite(past).all() or (past < 0).any():
        raise ValueError("Incomplete history")
    x = features(np.tile(past.values,(len(grid),1)), np.asarray(outdoor), grid,
                 np.arange(1,len(grid)+1), package["scale"])
    with torch.inference_mode():
        values = model(torch.from_numpy(x)).numpy()*package["scale"]
    if not np.isfinite(values).all():
        raise ValueError("Invalid prediction")
    return np.clip(values,0.,package["cap"]), package["validation"]
