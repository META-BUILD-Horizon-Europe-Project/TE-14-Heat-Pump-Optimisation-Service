"""
Feature history builder.

``build_feature_frame`` is a pure function that reproduces, step by step, the
feature engineering of the training notebook (sections 3-5): API timestamps are
interpreted as UTC and converted to local time, every source is averaged on a
15-minute grid (interpolating only climate and controller gaps), the three sources
are outer-joined, and the exact training feature columns are assembled.
"""
import pickle
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..config import settings
from ..utils.logger import get_logger
from .api_client import APIClient

logger = get_logger(__name__)

FREQ = "15min"
DEFAULT_FEATURES = [
    "temperature", "humidity", "co2", "outside_temperature",
    "hp_power_kw", "hour", "dow", "month", "supply_water_sp_c",
]
SP_COL = "supply_water_sp_c"
POWER_COL = "hp_power_kw"
EXOGENOUS_INDOOR = ["temperature", "humidity", "co2"]


def _prep(df: pd.DataFrame, tz: str, interpolate: bool = True) -> pd.DataFrame:
    """Raw API timestamps (UTC) -> local naive 15-min grid, as in notebook ``prep_ts``/``resample``."""
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df["timestamp"] = df["timestamp"].dt.tz_convert(tz).dt.tz_localize(None)
    df = df.groupby("timestamp").mean(numeric_only=True)
    df = df.resample(FREQ).mean()
    return df.interpolate(limit=2) if interpolate else df


def build_feature_frame(
    netatmo: Optional[pd.DataFrame],
    sensory: Optional[pd.DataFrame],
    shelly: Optional[pd.DataFrame],
    feature_columns: List[str],
    tz: str = settings.timezone,
) -> pd.DataFrame:
    """Return a 15-min DataFrame indexed by local time with ``feature_columns`` (NaN where unknown)."""
    net = _prep(netatmo, tz)
    sns = _prep(sensory, tz)
    shl = _prep(shelly, tz, interpolate=False)

    parts = [p for p in (shl, net, sns) if not p.empty]
    if not parts:
        return pd.DataFrame(columns=feature_columns, index=pd.DatetimeIndex([], name="timestamp"))
    df = parts[0]
    for p in parts[1:]:
        df = df.join(p, how="outer", rsuffix="_dup")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]

    out = pd.DataFrame(index=df.index)
    out[POWER_COL] = (df["avgPower"] / 1000.0) if "avgPower" in df else np.nan  # W -> kW
    for col in EXOGENOUS_INDOOR + ["outside_temperature"]:
        out[col] = df[col] if col in df else np.nan
    out[SP_COL] = df["set_temperature"].clip(10.0, 70.0) if "set_temperature" in df else np.nan
    out["hour"] = out.index.hour
    out["dow"] = out.index.dayofweek
    out["month"] = out.index.month
    return out.reindex(columns=feature_columns)


@dataclass
class HistoryWindow:
    """The last ``seq_len`` feature rows before a target day."""

    window: pd.DataFrame  # (seq_len, n_features) unscaled, no NaN
    last_observation: Optional[pd.Timestamp]  # last row with a real HP-power observation
    gap_hours: float  # hours between that observation and the window end
    imputed_features: List[str] = field(default_factory=list)  # features filled with training means
    real_fraction: float = 0.0  # share of window rows backed by an observation


class HistoryProvider:
    """Fetches recent sensor data for a building and prepares model windows."""

    def __init__(self, client: APIClient, feature_columns: Optional[List[str]] = None):
        self.client = client
        self.feature_columns = feature_columns or self._load_feature_columns()
        self._cache: Dict[Tuple, Tuple[float, pd.DataFrame]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _load_feature_columns() -> List[str]:
        try:
            with open(settings.feature_info_path, "rb") as f:
                info = pickle.load(f)
            cols = list(info["feature_columns"])
            if cols:
                return cols
        except Exception as exc:  # missing/corrupt artefact: fall back to the trained layout
            logger.warning("feature_info_unavailable", error=str(exc))
        return list(DEFAULT_FEATURES)

    def frame(self, heatpump_id: int, building_id: int, start, end, ttl_s: int = 300, *, signed_power: bool = False) -> pd.DataFrame:
        """Feature frame for local-time ``[start, end)`` (cached for ``ttl_s`` seconds)."""
        key = (heatpump_id, building_id, str(pd.Timestamp(start)), str(pd.Timestamp(end)), signed_power)
        with self._lock:
            hit = self._cache.get(key)
            if hit and time.time() - hit[0] < ttl_s:
                return hit[1]

        # API stamps are UTC-labelled; pad the request so the local window is covered.
        pad = pd.Timedelta(hours=4)
        s, e = pd.Timestamp(start) - pad, pd.Timestamp(end) + pad
        netatmo = self._safe(self.client.fetch_netatmo, building_id, s, e)
        sensory = self._safe(self.client.fetch_sensory, heatpump_id, s, e)
        shelly = self._safe(self.client.fetch_shelly, building_id, s, e)
        df = build_feature_frame(netatmo, sensory, shelly, self.feature_columns)

        df = df.loc[(df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))].copy()
        if not signed_power:
            # Keep signed observations available to audit and calibration gates only.
            df.loc[df[POWER_COL] < 0, POWER_COL] = np.nan

        with self._lock:
            self._cache[key] = (time.time(), df)
            if len(self._cache) > 64:
                self._cache.pop(next(iter(self._cache)))
        return df

    @staticmethod
    def _safe(fn, *args) -> Optional[pd.DataFrame]:
        try:
            return fn(*args)
        except Exception as exc:
            logger.warning("history_source_failed", source=fn.__name__, error=str(exc))
            return None

    def window_before(
        self,
        heatpump_id: int,
        building_id: int,
        day_start,
        seq_len: int,
        feature_means: Optional[Dict[str, float]] = None,
    ) -> HistoryWindow:
        """Rolling-forecast seed: ``seq_len`` rows ending right before ``day_start``."""
        day_start = pd.Timestamp(day_start)
        fetch_start = day_start - pd.Timedelta(days=settings.history_fetch_days)
        df = self.frame(heatpump_id, building_id, fetch_start, day_start)
        return window_from_frame(df, day_start, seq_len, feature_means)


def window_from_frame(
    df: pd.DataFrame,
    day_start: pd.Timestamp,
    seq_len: int,
    feature_means: Optional[Dict[str, float]] = None,
) -> HistoryWindow:
    """Cut the last ``seq_len`` rows before ``day_start`` from a feature frame (pure)."""
    cols = list(df.columns)
    grid = pd.date_range(end=day_start - pd.Timedelta(FREQ), periods=seq_len, freq=FREQ)
    hist = df[df.index < day_start]
    if hist.empty or hist[POWER_COL].notna().sum() == 0:
        return HistoryWindow(
            window=pd.DataFrame(columns=cols), last_observation=None, gap_hours=float("inf"), real_fraction=0.0
        )

    last_obs = hist[POWER_COL].last_valid_index()
    window = hist.reindex(grid)
    real_fraction = float(window[POWER_COL].notna().mean())

    # Persist the last known values forward (notebook: ffill then bfill).
    window = hist.reindex(hist.index.union(grid)).sort_index().ffill().bfill().reindex(grid)

    imputed = []
    for col in cols:
        if window[col].isna().all():
            fill = (feature_means or {}).get(col)
            if fill is None:
                fill = 0.0
            window[col] = fill
            imputed.append(col)
    window["hour"] = window.index.hour
    window["dow"] = window.index.dayofweek
    window["month"] = window.index.month

    gap_h = (day_start - last_obs - pd.Timedelta(FREQ)) / pd.Timedelta(hours=1)
    return HistoryWindow(
        window=window[cols],
        last_observation=last_obs,
        gap_hours=max(float(gap_h), 0.0),
        imputed_features=imputed,
        real_fraction=real_fraction,
    )
