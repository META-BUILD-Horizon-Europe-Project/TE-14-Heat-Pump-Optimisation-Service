"""
Outdoor-temperature provider (Open-Meteo) with caching and an explicit climatology fallback.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_PAST_DAYS = 85  # Open-Meteo serves ~92 days of past data on the forecast endpoint
FORECAST_FUTURE_DAYS = 14
CACHE_TTL_S = 1800

# Mean monthly air temperature for Thessaloniki (degC), used only as a flagged last resort.
CLIMATOLOGY_C = [5.9, 7.2, 10.2, 14.2, 19.5, 24.3, 26.7, 26.4, 22.0, 16.5, 11.5, 7.3]


class WeatherUnavailable(RuntimeError):
    pass


@dataclass
class WeatherResult:
    series: pd.Series  # 15-min, local naive index, degC
    source: str  # open_meteo_forecast | open_meteo_archive | climatology_fallback
    warnings: List[str] = field(default_factory=list)


def day_grid(day_start, days: int = 1) -> pd.DatetimeIndex:
    start = pd.Timestamp(day_start).normalize()
    return pd.date_range(start, start + pd.Timedelta(days=days), freq="15min", inclusive="left")


class WeatherProvider:
    def __init__(self, timeout: float = 15.0, retries: int = 2):
        self.timeout = timeout
        self.session = requests.Session()
        retry = Retry(total=retries, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), raise_on_status=False)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self._cache: Dict[Tuple, Tuple[float, pd.Series, str]] = {}
        self._lock = threading.Lock()

    def _hourly(self, url: str, lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m",
            "timezone": settings.timezone,
            "start_date": start.strftime("%Y-%m-%d"),
            "end_date": end.strftime("%Y-%m-%d"),
        }
        resp = self.session.get(url, params=params, timeout=self.timeout)
        if resp.status_code == 400:
            raise WeatherUnavailable(resp.json().get("reason", "bad request"))
        resp.raise_for_status()
        hourly = resp.json().get("hourly", {})
        times = pd.to_datetime(hourly.get("time", []), errors="coerce")
        temps = pd.to_numeric(pd.Series(hourly.get("temperature_2m", []), dtype="float64"), errors="coerce")
        if len(times) == 0 or len(times) != len(temps):
            raise WeatherUnavailable("empty or malformed hourly payload")
        s = pd.Series(temps.values, index=times).dropna().sort_index()
        s = s[~s.index.duplicated()]
        if s.empty:
            raise WeatherUnavailable("no temperature values returned")
        return s

    def _fetch_hourly(self, lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> Tuple[pd.Series, str]:
        today = pd.Timestamp.now().normalize()
        in_forecast_window = (
            start >= today - pd.Timedelta(days=FORECAST_PAST_DAYS)
            and end <= today + pd.Timedelta(days=FORECAST_FUTURE_DAYS)
        )
        order = [(FORECAST_URL, "open_meteo_forecast"), (ARCHIVE_URL, "open_meteo_archive")]
        if not in_forecast_window:
            order.reverse()
        last_exc: Optional[Exception] = None
        for url, source in order:
            try:
                return self._hourly(url, lat, lon, start, end), source
            except (requests.RequestException, WeatherUnavailable, ValueError) as exc:
                last_exc = exc
        raise WeatherUnavailable(str(last_exc))

    def get(self, lat: float, lon: float, day_start, days: int = 1, allow_fallback: bool = True) -> WeatherResult:
        """15-min outdoor temperature for ``days`` days starting at local midnight of ``day_start``."""
        grid = day_grid(day_start, days)
        start = grid[0].normalize()
        key = (round(lat, 3), round(lon, 3), str(start), days)
        with self._lock:
            hit = self._cache.get(key)
            if hit and time.time() - hit[0] < CACHE_TTL_S:
                return WeatherResult(hit[1].copy(), hit[2])

        try:
            # +1 day so the final hour can be interpolated towards the next midnight.
            hourly, source = self._fetch_hourly(lat, lon, start, grid[-1].normalize() + pd.Timedelta(days=1))
            combined = hourly.reindex(hourly.index.union(grid)).sort_index()
            series = combined.interpolate(method="time", limit_area="inside").reindex(grid)
            series = series.ffill().bfill()
            if series.isna().any():
                raise WeatherUnavailable("could not fill the 15-min grid")
            series.name = "outside_temperature"
            with self._lock:
                self._cache[key] = (time.time(), series.copy(), source)
                if len(self._cache) > 256:
                    self._cache.pop(next(iter(self._cache)))
            return WeatherResult(series, source)
        except WeatherUnavailable as exc:
            if not allow_fallback:
                raise
            logger.warning("weather_fallback", reason=str(exc))
            return WeatherResult(
                self.climatology(grid),
                "climatology_fallback",
                [f"Weather API unavailable ({exc}); using monthly climatology for Thessaloniki."],
            )

    @staticmethod
    def climatology(grid: pd.DatetimeIndex) -> pd.Series:
        monthly = np.array([CLIMATOLOGY_C[m - 1] for m in grid.month])
        hour = grid.hour + grid.minute / 60.0
        diurnal = -3.5 * np.cos(2 * np.pi * (hour - 15.0 + 12.0) / 24.0)  # min ~03:00, max ~15:00
        return pd.Series(monthly + diurnal, index=grid, name="outside_temperature")
