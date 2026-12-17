"""
Client for the pilot data API (Netatmo, SensoryData, Shelly, DAM predictions).

Design notes
------------
* One pooled ``requests.Session`` with retry/backoff on transient failures.
* Device endpoints return secrets (tokens, client secrets); Shelly model_type is used to filter rows. Only ``id`` and
  ``building_id`` are ever kept, and nothing from them is logged.
* Every ``fetch_*`` method returns a DataFrame with a tz-naive ``timestamp``
  column holding the *raw* API timestamps (conversion to local time happens in
  ``history.py``, mirroring the training notebook).
"""
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from requests.auth import HTTPBasicAuth
from urllib3.util.retry import Retry

from ..config import settings
from ..utils.logger import get_logger

logger = get_logger(__name__)

DEVICE_MAP_TTL_S = 3600


class APIError(RuntimeError):
    """Raised when the pilot API cannot deliver the requested data."""


def _iso(ts) -> str:
    if isinstance(ts, str):
        return ts
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S")


class APIClient:
    """Thin, defensive client for the pilot data API."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        max_retries: Optional[int] = None,
        timeout: Optional[float] = None,
    ):
        self.base_url = (base_url or settings.api_base_url).rstrip("/")
        self.auth = HTTPBasicAuth(
            username if username is not None else settings.api_username,
            password if password is not None else settings.api_password,
        )
        self.timeout = timeout if timeout is not None else settings.api_timeout_s
        retries = max_retries if max_retries is not None else settings.api_max_retries

        self.session = requests.Session()
        retry = Retry(
            total=retries,
            connect=retries,
            read=retries,
            status=retries,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            raise_on_status=False,
        )
        self.session.mount("http://", HTTPAdapter(max_retries=retry, pool_maxsize=10))
        self.session.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=10))

        self._device_map: Optional[Dict[str, Dict[int, int]]] = None
        self._device_map_ts = 0.0
        self._lock = threading.Lock()
        logger.info("api_client_initialized", base_url=self.base_url, retries=retries, timeout=self.timeout)

    # ------------------------------------------------------------------ core
    def get_json(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        """GET ``base_url + path`` and return the decoded JSON."""
        url = f"{self.base_url}{path}"
        try:
            response = self.session.get(url, auth=self.auth, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            logger.warning("api_request_failed", path=path, error_type=type(exc).__name__)
            raise APIError(f"{path}: {type(exc).__name__}: {exc}") from exc
        except ValueError as exc:  # invalid JSON
            raise APIError(f"{path}: response is not valid JSON") from exc

    # --------------------------------------------------------- device mapping
    def device_map(self, force: bool = False) -> Dict[str, Dict[int, int]]:
        """Return ``{'netatmo'|'heatpump'|'shelly': {device_id: building_id}}`` (cached)."""
        with self._lock:
            if not force and self._device_map and time.time() - self._device_map_ts < DEVICE_MAP_TTL_S:
                return self._device_map

        result: Dict[str, Dict[int, int]] = {}
        for kind, path, key in (
            ("netatmo", "/devices/netatmo/data/", "netatmo_devices"),
            ("heatpump", "/devices/heatpump/data/", "heatpump_devices"),
            ("shelly", "/devices/shelly/data/", "shelly_devices"),
        ):
            payload = self.get_json(path)
            rows = payload.get(key, []) if isinstance(payload, dict) else []
            if kind == "shelly":
                rows = [r for r in rows if str(r.get("model_type")).strip().lower() == "heatpump"]
            result[kind] = {
                int(r["id"]): int(r["building_id"])
                for r in rows
                if r.get("id") is not None and r.get("building_id") is not None
            }

        with self._lock:
            self._device_map = result
            self._device_map_ts = time.time()
        logger.info("device_map_loaded", **{k: len(v) for k, v in result.items()})
        return result

    def devices_for_building(self, kind: str, building_id: int) -> List[int]:
        mapping = self.device_map().get(kind, {})
        return sorted(dev for dev, b in mapping.items() if b == building_id)

    # ------------------------------------------------------------- sensor data
    def fetch_netatmo(self, building_id: int, start, end, *, include_rooms=False) -> pd.DataFrame:
        """Indoor climate (temperature, humidity, co2); devices of one building averaged."""
        frames = []
        devices = self.devices_for_building("netatmo", building_id)
        rooms = []
        for dev in devices:
            data = self.get_json(
                f"/netatmomodel/{dev}/data/",
                {"start_timestamp": _iso(start), "end_timestamp": _iso(end)},
            )
            if isinstance(data, dict) and data:
                df = pd.DataFrame.from_dict(data, orient="index")
                df.index = pd.to_datetime(df.index, errors="coerce")
                frames.append(df)
                if include_rooms and "temperature" in df:
                    room = pd.to_numeric(df.temperature, errors="coerce")
                    room.index = pd.to_datetime(room.index, utc=True)
                    rooms.append(room.sort_index())
                    continue
            if include_rooms:
                rooms.append(pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC")))
        result = self._combine_mean(frames, ["temperature", "humidity", "co2"])
        if include_rooms:
            result.attrs["rooms"] = rooms
        return result

    def fetch_sensory(self, heatpump_id: int, start, end) -> pd.DataFrame:
        """HP controller data: supply-water setpoint and outside temperature."""
        data = self.get_json(
            f"/heatpumpmodel/{heatpump_id}/data/sensorydata",
            {"start_timestamp": _iso(start), "end_timestamp": _iso(end)},
        )
        if not isinstance(data, dict) or not data:
            return pd.DataFrame(columns=["timestamp", "set_temperature", "outside_temperature"])
        df = pd.DataFrame.from_dict(data, orient="index")
        df.index = pd.to_datetime(df.index, errors="coerce")
        return self._combine_mean([df], ["set_temperature", "outside_temperature"])

    def fetch_shelly(self, building_id: int, start, end) -> pd.DataFrame:
        """Signed W from one dedicated HP meter. Never substitute a switchboard."""
        devices = self.devices_for_building("shelly", building_id)
        if len(devices) != 1:
            raise ValueError(f"Building {building_id} needs one dedicated HP meter, found {len(devices)}")
        s = pd.Timestamp(start).strftime("%Y-%m-%d")
        e = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        data = self.get_json(f"/shelly/data/shellyid/{devices[0]}", {"start_date": s, "end_date": e})
        records = data.get("data", []) if isinstance(data, dict) else data
        df = pd.DataFrame(records, columns=["timestamp", "avgPower"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], dayfirst=True, errors="coerce")
        df["avgPower"] = pd.to_numeric(df["avgPower"], errors="coerce")
        return df.groupby("timestamp", as_index=False)["avgPower"].mean()

    @staticmethod
    def _combine_mean(frames: List[pd.DataFrame], columns: List[str]) -> pd.DataFrame:
        if not frames:
            return pd.DataFrame(columns=["timestamp"] + columns)
        df = pd.concat(frames)
        df = df[df.index.notna()]
        keep = [c for c in columns if c in df.columns]
        df = df[keep].apply(pd.to_numeric, errors="coerce")
        df = df.groupby(df.index).mean().sort_index()
        df.index.name = "timestamp"
        return df.reset_index()

    # -------------------------------------------------------------- DAM prices
    def fetch_dam_predictions(self, start, end, username: Optional[str] = None,
                              password: Optional[str] = None) -> pd.DataFrame:
        """DAM price predictions: DataFrame[timestamp, price_eur_per_kwh] (EUR/MWh / 1000)."""
        auth = HTTPBasicAuth(username, password) if username is not None else self.auth
        url = f"{self.base_url}/historicaldam/predictions/"
        try:
            response = self.session.get(
                url,
                auth=auth,
                params={"start_timestamp": _iso(start), "end_timestamp": _iso(end)},
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise APIError(f"DAM request failed: {type(exc).__name__}: {exc}") from exc

        if not isinstance(data, list) or not data:
            return pd.DataFrame(columns=["timestamp", "price_eur_per_kwh"])
        df = pd.DataFrame(data)
        if "timestamp" not in df or "predicted_price" not in df:
            raise APIError(f"Unexpected DAM payload columns: {list(df.columns)}")
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["predicted_price"] = pd.to_numeric(df["predicted_price"], errors="coerce")
        df = df.dropna(subset=["timestamp", "predicted_price"])
        # The API holds several vintages per slot: average duplicates.
        df = df.groupby("timestamp", as_index=False)["predicted_price"].mean().sort_values("timestamp")
        df["price_eur_per_kwh"] = df["predicted_price"] / 1000.0  # EUR/MWh -> EUR/kWh
        return df[["timestamp", "price_eur_per_kwh"]].reset_index(drop=True)

    @staticmethod
    def now_iso() -> str:
        return datetime.now().isoformat(timespec="seconds")
