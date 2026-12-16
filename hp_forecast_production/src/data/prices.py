"""
Day-ahead market (DAM) price provider with explicit, flagged fallbacks.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..utils.logger import get_logger
from .api_client import APIClient, APIError
from .weather import day_grid

logger = get_logger(__name__)

MIN_COVERAGE = 0.90  # share of the 96 slots that must come from the DAM API
MAX_FILL_STEPS = 8  # longest gap (15-min steps) that is bridged by interpolation
PROFILE_LOOKBACK_DAYS = 30
CACHE_TTL_S = 600

# Static last-resort hourly shape (EUR/kWh); only used when no DAM history is reachable.
STATIC_HOURLY_PROFILE = np.array([
    0.10, 0.09, 0.08, 0.08, 0.09, 0.11, 0.15, 0.22,
    0.25, 0.20, 0.18, 0.16, 0.14, 0.13, 0.12, 0.14,
    0.18, 0.24, 0.28, 0.26, 0.21, 0.17, 0.14, 0.11,
])


class PriceUnavailable(RuntimeError):
    pass


@dataclass
class PriceResult:
    series: pd.Series  # EUR/kWh on the 15-min local grid
    source: str  # dam_api | dam_recent_profile | static_profile
    coverage: float = 1.0
    warnings: List[str] = field(default_factory=list)


class PriceProvider:
    def __init__(self, client: APIClient, username: Optional[str] = None, password: Optional[str] = None):
        self.client = client
        self.username = username
        self.password = password
        self._cache: Dict[Tuple[pd.Timestamp, pd.Timestamp], Tuple[float, pd.DataFrame]] = {}
        self._lock = threading.Lock()

    def _fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """DAM rows for [start, end]; served from any cached range that covers it."""
        with self._lock:
            for (c_start, c_end), (stamp, cached) in self._cache.items():
                if time.time() - stamp < CACHE_TTL_S and c_start <= start and c_end >= end:
                    if (c_start, c_end) == (start, end):
                        return cached
                    return cached[(cached["timestamp"] >= start) & (cached["timestamp"] <= end)]
        df = self.client.fetch_dam_predictions(start, end, self.username, self.password)
        with self._lock:
            self._cache[(start, end)] = (time.time(), df)
            if len(self._cache) > 128:
                self._cache.pop(next(iter(self._cache)))
        return df

    def prefetch(self, start, end) -> None:
        """Warm the cache for a long range (one API call instead of one per day)."""
        try:
            self._fetch(pd.Timestamp(start), pd.Timestamp(end))
        except APIError as exc:
            logger.warning("price_prefetch_failed", error=str(exc))

    def get(self, day_start, days: int = 1, allow_fallback: bool = True) -> PriceResult:
        grid = day_grid(day_start, days)
        start, end = grid[0], grid[-1] + pd.Timedelta(minutes=15)
        warnings: List[str] = []
        try:
            df = self._fetch(start, end)
        except APIError as exc:
            df = pd.DataFrame(columns=["timestamp", "price_eur_per_kwh"])
            warnings.append(f"DAM API unreachable ({exc}).")

        if len(df):
            raw = pd.Series(df["price_eur_per_kwh"].values, index=pd.DatetimeIndex(df["timestamp"]))
        else:
            raw = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        raw = raw[(raw.index >= start) & (raw.index <= end)]
        on_grid = raw.reindex(grid)
        coverage = float(on_grid.notna().mean())

        if coverage >= MIN_COVERAGE:
            series = (
                on_grid.interpolate(method="time", limit=MAX_FILL_STEPS, limit_area="inside")
                .ffill(limit=MAX_FILL_STEPS)
                .bfill(limit=MAX_FILL_STEPS)
            )
            if not series.isna().any():
                series.name = "price_eur_per_kwh"
                if coverage < 1.0:
                    warnings.append(f"DAM coverage {coverage:.0%}; short gaps interpolated.")
                return PriceResult(series, "dam_api", coverage, warnings)

        if not allow_fallback:
            raise PriceUnavailable(f"DAM prices cover only {coverage:.0%} of {grid[0].date()}")

        warnings.append(
            f"DAM prices for {grid[0].date()} not published (coverage {coverage:.0%}); "
            "using a fallback profile - results are indicative only."
        )
        profile = self._recent_profile(start)
        if profile is not None:
            series = pd.Series(profile.reindex([(t.hour, t.minute) for t in grid]).values, index=grid)
            if not series.isna().any():
                series.name = "price_eur_per_kwh"
                return PriceResult(series, "dam_recent_profile", coverage, warnings)

        hourly = np.repeat(STATIC_HOURLY_PROFILE, 4)
        series = pd.Series(np.tile(hourly, days), index=grid, name="price_eur_per_kwh")
        warnings.append("No recent DAM history available; static price shape used.")
        return PriceResult(series, "static_profile", coverage, warnings)

    def _recent_profile(self, before: pd.Timestamp) -> Optional[pd.Series]:
        """Mean price by (hour, minute) over the most recent published days before ``before``."""
        try:
            df = self._fetch(before - pd.Timedelta(days=PROFILE_LOOKBACK_DAYS), before)
        except APIError:
            return None
        if df.empty:
            return None
        ts = pd.DatetimeIndex(df["timestamp"])
        full_days = pd.Series(1, index=ts).groupby(ts.normalize()).sum()
        full_days = full_days[full_days >= 90].index[-14:]
        if len(full_days) < 3:
            return None
        sel = df[ts.normalize().isin(full_days)]
        keys = list(zip(pd.DatetimeIndex(sel["timestamp"]).hour, pd.DatetimeIndex(sel["timestamp"]).minute))
        prof = sel["price_eur_per_kwh"].groupby(pd.MultiIndex.from_tuples(keys)).mean()
        return prof
