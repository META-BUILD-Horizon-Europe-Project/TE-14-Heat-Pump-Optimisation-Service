"""
Day-ahead (96 x 15 min) heat-pump power forecast with the Mamba model.

Rolling one-step forecast, aligned with training (window of rows t-95..t -> power at t+1):
the first value is predicted from the real history window; every later value from a
window that has been extended with the known exogenous inputs (time features, outdoor
temperature forecast, setpoint plan) and the model's own previous prediction.
"""
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import settings
from ..data.history import POWER_COL, SP_COL, HistoryProvider
from ..data.registry import TRAINING_HEATPUMP_ID, HeatPumpSite
from ..utils.logger import get_logger
from .mamba_model import ModelInference

logger = get_logger(__name__)


class ForecastUnavailable(RuntimeError):
    """The Mamba forecast cannot be produced reliably (stale data, missing artefacts, ...)."""


@dataclass
class ForecastResult:
    power: pd.Series  # kW, 15-min local index
    source: str = "mamba"
    info: Dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


class PowerForecaster:
    def __init__(self, inference: ModelInference, history: HistoryProvider):
        self.inference = inference
        self.history = history
        self._scaler = None

    def _load_scaler(self):
        if self._scaler is None:
            try:
                with open(settings.scaler_path, "rb") as f:
                    obj = pickle.load(f)
                scaler = obj["scaler"] if isinstance(obj, dict) else obj
                mean, scale = np.asarray(scaler.mean_, float), np.asarray(scaler.scale_, float)
            except Exception as exc:
                raise ForecastUnavailable(f"scaler unavailable: {exc}") from exc
            self._scaler = (mean, np.where(scale == 0, 1.0, scale))
        return self._scaler

    def forecast(
        self,
        site: HeatPumpSite,
        day_start,
        tout: pd.Series,
        setpoint_plan: Optional[np.ndarray] = None,
    ) -> ForecastResult:
        if not self.inference.is_loaded:
            try:
                self.inference.load_model()
            except Exception as exc:
                raise ForecastUnavailable(f"model not loaded: {exc}") from exc

        cols = self.history.feature_columns
        mean, scale = self._load_scaler()
        if len(cols) != self.inference.model.input_dim or len(mean) != len(cols):
            raise ForecastUnavailable(
                f"feature layout mismatch (columns={len(cols)}, scaler={len(mean)}, "
                f"model={self.inference.model.input_dim})"
            )

        day_start = pd.Timestamp(day_start).normalize()
        grid = pd.date_range(day_start, periods=96, freq="15min")
        if len(tout) != 96 or tout.isna().any():
            raise ForecastUnavailable("outdoor temperature forecast incomplete")

        seq_len = self.inference.seq_len
        means = dict(zip(cols, mean))
        try:
            hw = self.history.window_before(site.heatpump_id, site.building_id, day_start, seq_len, means)
        except Exception as exc:
            raise ForecastUnavailable(f"history unavailable: {exc}") from exc

        if hw.last_observation is None or len(hw.window) < seq_len:
            raise ForecastUnavailable("no recent heat-pump power observations")
        if hw.gap_hours > settings.max_history_gap_hours:
            raise ForecastUnavailable(
                f"last power observation is {hw.gap_hours:.1f} h before the target day "
                f"(limit {settings.max_history_gap_hours:.0f} h)"
            )

        idx = {c: i for i, c in enumerate(cols)}
        W = hw.window[cols].to_numpy(dtype=float).copy()
        if not np.all(np.isfinite(W)):
            raise ForecastUnavailable("history window contains non-finite values")

        warnings: List[str] = []
        if hw.imputed_features:
            warnings.append(f"Features without sensor data replaced by training means: {hw.imputed_features}")
        if site.heatpump_id != TRAINING_HEATPUMP_ID:
            warnings.append(
                f"Model was trained on heat pump {TRAINING_HEATPUMP_ID}; applying it to heat pump "
                f"{site.heatpump_id} is an extrapolation."
            )

        p_cap = 2.5 * max(settings.p_max_kw, 1.0)
        preds = np.empty(96)
        for k, ts in enumerate(grid):
            X = ((W - mean) / scale)[None, :, :]
            try:
                y = float(self.inference.predict(X)[0])
            except Exception as exc:
                raise ForecastUnavailable(f"inference failed: {exc}") from exc
            y = float(np.clip(y, 0.0, p_cap))
            preds[k] = y

            row = W[-1].copy()
            row[idx["hour"]], row[idx["dow"]], row[idx["month"]] = ts.hour, ts.dayofweek, ts.month
            if "outside_temperature" in idx:
                row[idx["outside_temperature"]] = float(tout.iloc[k])
            if setpoint_plan is not None and SP_COL in idx:
                row[idx[SP_COL]] = float(setpoint_plan[k])
            if POWER_COL in idx:
                row[idx[POWER_COL]] = y
            W = np.vstack([W[1:], row])

        series = pd.Series(preds, index=grid, name="hp_power_kw")
        info = {
            "history_last_observation": str(hw.last_observation),
            "history_gap_hours": round(hw.gap_hours, 2),
            "history_real_fraction": round(hw.real_fraction, 3),
            "model_test_metrics": {k: self.inference.metadata.get(k) for k in ("mae", "rmse", "r2")},
        }
        return ForecastResult(series, "mamba", info, warnings)
