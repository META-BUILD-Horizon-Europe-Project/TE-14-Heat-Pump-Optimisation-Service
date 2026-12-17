"""
Application service: resolves inputs (with explicit fallbacks), runs forecasting and
optimisation, and shapes results. The HTTP layer in ``api/main.py`` stays thin.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import mpc
from .config import settings
from .data.api_client import APIClient
from .data.history import HistoryProvider
from .data.prices import PriceProvider, PriceResult, PriceUnavailable
from .data.registry import TRAINING_HEATPUMP_ID, HeatPumpSite, get_site
from .data.weather import WeatherProvider, WeatherResult, WeatherUnavailable, day_grid
from .models.forecaster import ForecastResult, ForecastUnavailable, PowerForecaster
from .models.mamba_model import ModelInference
from .optimization.planner import DayPlan, heating_curve_baseline, plan_day
from .optimization.season import replay
from .optimization.dispatch import load_site
from .optimization.validation import indoor_series, observations, summarize
from .optimization.setpoint import SetpointModel
from .optimization.thermal import ThermalModel, has_own_thermal_params, load_thermal_params, thermal_params_dict
from .utils.logger import get_logger

logger = get_logger(__name__)

MAX_PAST_DAYS = 800
MAX_FUTURE_DAYS = 60
MAX_SEASON_DAYS = 62
WEATHER_CHUNK_DAYS = 30
DEFAULT_TIN = 21.0
TIN_MAX_AGE_H = 24.0


class InputError(ValueError):
    """Invalid user input (HTTP 400)."""


class DataUnavailable(RuntimeError):
    """Required real data is unavailable and fallbacks are not allowed (HTTP 503)."""

    def __init__(self, message, **context):
        super().__init__(message)
        self.context = context


def _iso(index: pd.DatetimeIndex) -> List[str]:
    return [t.strftime("%Y-%m-%dT%H:%M:%S") for t in index]


def _clean(arr, ndigits: Optional[int] = None) -> List[float]:
    a = np.nan_to_num(np.asarray(arr, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    return (np.round(a, ndigits) if ndigits is not None else a).tolist()


class HPService:
    def __init__(self, auth_user: Optional[str] = None, auth_pass: Optional[str] = None):
        self.client = APIClient()
        self.prices = PriceProvider(self.client, auth_user, auth_pass)
        self.weather = WeatherProvider()
        self.history = HistoryProvider(self.client)
        self.inference = ModelInference()
        self.forecaster = PowerForecaster(self.inference, self.history)
        self.setpoint_model = SetpointModel.load()  # default (HP 3) fit; per-HP models via setpoint_for()
        self._setpoint_models: Dict[int, tuple] = {}
        self._forecast_cache: Dict[tuple, tuple] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------- inputs
    @staticmethod
    def resolve_day(target_date: Optional[str]) -> pd.Timestamp:
        today = pd.Timestamp.now().normalize()
        if not target_date:
            return today + pd.Timedelta(days=1)
        try:
            day = pd.Timestamp(target_date)
        except (ValueError, TypeError):
            raise InputError(f"Invalid date '{target_date}'. Use YYYY-MM-DD.") from None
        if pd.isna(day):
            raise InputError(f"Invalid date '{target_date}'. Use YYYY-MM-DD.")
        day = day.tz_localize(None).normalize() if day.tzinfo is None else day.tz_convert(None).normalize()
        if day < today - pd.Timedelta(days=MAX_PAST_DAYS) or day > today + pd.Timedelta(days=MAX_FUTURE_DAYS):
            raise InputError(
                f"Date {day.date()} outside the supported window "
                f"({(today - pd.Timedelta(days=MAX_PAST_DAYS)).date()} .. {(today + pd.Timedelta(days=MAX_FUTURE_DAYS)).date()})."
            )
        return day

    @staticmethod
    def site(heatpump_id: Optional[int]) -> HeatPumpSite:
        try:
            return get_site(3 if heatpump_id is None else heatpump_id)
        except KeyError as exc:
            raise InputError(str(exc.args[0])) from None

    def setpoint_for(self, site: HeatPumpSite) -> SetpointModel:
        """The heat pump's own calibrated setpoint model, else the default (HP 3) fit."""
        with self._lock:
            if site.heatpump_id not in self._setpoint_models:
                self._setpoint_models[site.heatpump_id] = SetpointModel.load_for(site.heatpump_id)
            return self._setpoint_models[site.heatpump_id][0]

    def reload_setpoint_models(self) -> None:
        with self._lock:
            self._setpoint_models.clear()
        self.setpoint_model = SetpointModel.load()

    def _calibration_warning(self, sites: List[HeatPumpSite]) -> List[str]:
        """Flag heat pumps that run on parameters borrowed from the calibrated heat pump (extrapolation)."""
        borrowed = []
        for s in sites:
            self.setpoint_for(s)
            own_sp = self._setpoint_models[s.heatpump_id][1]
            if not (own_sp and has_own_thermal_params(s.heatpump_id)):
                borrowed.append(s.heatpump_id)
        if not borrowed:
            return []
        return [f"Heat pump(s) {sorted(borrowed)} have no calibration of their own and use the parameters of heat pump "
                f"{TRAINING_HEATPUMP_ID} (extrapolation). Per-building calibration needs a clean heat-pump power "
                "series: see scripts/calibrate_models.py."]

    def get_prices(self, day: pd.Timestamp, allow_fallback: bool = True) -> PriceResult:
        try:
            return self.prices.get(day, allow_fallback=allow_fallback)
        except PriceUnavailable as exc:
            raise DataUnavailable(str(exc)) from exc

    def get_weather(self, lat: float, lon: float, day: pd.Timestamp, allow_fallback: bool = True) -> WeatherResult:
        try:
            return self.weather.get(lat, lon, day, allow_fallback=allow_fallback)
        except WeatherUnavailable as exc:
            raise DataUnavailable(f"weather unavailable: {exc}") from exc

    def initial_indoor_temperature(self, site: HeatPumpSite, day: pd.Timestamp, requested: Optional[float]):
        """(value, source): explicit request > latest Netatmo reading before the day > default."""
        if requested is not None:
            return float(requested), "request"
        try:
            frame = self.history.frame(
                site.heatpump_id, site.building_id, day - pd.Timedelta(days=settings.history_fetch_days), day
            )
            temp = frame["temperature"].dropna() if "temperature" in frame else pd.Series(dtype=float)
            if len(temp):
                age_h = (day - temp.index[-1]) / pd.Timedelta(hours=1)
                if age_h <= TIN_MAX_AGE_H + 24 and 10.0 <= temp.iloc[-1] <= 35.0:
                    return float(temp.iloc[-1]), f"netatmo ({temp.index[-1]:%Y-%m-%d %H:%M})"
        except Exception as exc:
            logger.warning("tin_lookup_failed", error=str(exc))
        return DEFAULT_TIN, "default"

    # ------------------------------------------------------------ forecast
    def mamba_forecast(
        self, site: HeatPumpSite, day: pd.Timestamp, tout: pd.Series, setpoint_plan: Optional[np.ndarray] = None
    ) -> ForecastResult:
        key = (site.heatpump_id, str(day), None if setpoint_plan is None else tuple(np.round(setpoint_plan, 1)),
               round(float(tout.mean()), 2))
        with self._lock:
            hit = self._forecast_cache.get(key)
            if hit and time.time() - hit[0] < 300:
                return hit[1]
        result = self.forecaster.forecast(site, day, tout, setpoint_plan)
        with self._lock:
            self._forecast_cache[key] = (time.time(), result)
            if len(self._forecast_cache) > 64:
                self._forecast_cache.pop(next(iter(self._forecast_cache)))
        return result

    def power_forecast(self, heatpump_id: Optional[int], target_date: Optional[str], tin_initial: Optional[float]) -> dict:
        site = self.site(heatpump_id)
        day = self.resolve_day(target_date)
        lat, lon = site.latitude, site.longitude
        warnings: List[str] = []

        weather = self.get_weather(lat, lon, day)
        warnings += weather.warnings
        tin0, tin_src = self.initial_indoor_temperature(site, day, tin_initial)
        thermal = load_thermal_params(site.heatpump_id)

        try:
            fc = self.mamba_forecast(site, day, weather.series)
            power, source, info = fc.power.values, "mamba", fc.info
            warnings += fc.warnings
        except ForecastUnavailable as exc:
            # Fall back to the physical model: heating-curve operation of the calibrated HP model.
            _, power, _ = heating_curve_baseline(tin0, weather.series.values, thermal, self.setpoint_for(site))
            source, info = "heating_curve_physical_model", {"reason": str(exc)}
            warnings.append(f"Mamba forecast unavailable ({exc}); using the physical heating-curve model.")
            warnings.extend(self._calibration_warning([site]))

        tin_sim = ThermalModel(thermal).simulate(power, tin0, weather.series.values)
        grid = weather.series.index
        return {
            "timestamps": _iso(grid),
            "predicted_power_kw": _clean(power, 4),
            "simulated_indoor_temp_c": _clean(tin_sim[:-1], 3),
            "outdoor_temp_c": _clean(weather.series.values, 2),
            "metadata": {
                "target_date": str(day.date()),
                "timezone": settings.timezone,
                "heatpump_id": site.heatpump_id,
                "building_id": site.building_id,
                "model_type": site.model_type,
                "num_predictions": 96,
                "mean_power_kw": float(np.mean(power)),
                "total_energy_kwh": float(np.sum(power) * 0.25),
                "model_source": source,
                "forecast_info": info,
                "weather_source": weather.source,
                "tin_initial_c": tin0,
                "tin_initial_source": tin_src,
                "location": "Thessaloniki, Greece",
                "latitude": lat,
                "longitude": lon,
                "warnings": warnings,
            },
        }

    # ------------------------------------------------------------ optimise
    def optimise_day(
        self,
        heatpump_id: Optional[int],
        target_date: Optional[str],
        tin_initial: Optional[float] = None,
        baseline: str = "heating_curve",
        comfort_min_c: Optional[float] = None,
        comfort_max_c: Optional[float] = None,
        power_mode: str = "achievable",
        force: bool = False,
    ) -> dict:
        site = self.site(heatpump_id)
        day = self.resolve_day(target_date)
        lat, lon = site.latitude, site.longitude
        t_min = settings.t_comfort_min if comfort_min_c is None else comfort_min_c
        t_max = settings.t_comfort_max if comfort_max_c is None else comfort_max_c
        if t_min >= t_max:
            raise InputError("comfort_min_c must be smaller than comfort_max_c")

        warnings: List[str] = []
        warnings.extend(self._calibration_warning([site]))
        price = self.get_prices(day)
        weather = self.get_weather(lat, lon, day)
        warnings += price.warnings + weather.warnings
        tin0, tin_src = self.initial_indoor_temperature(site, day, tin_initial)
        thermal = load_thermal_params(site.heatpump_id)

        baseline_power, baseline_source = None, "heating_curve"
        forecast_info: dict = {}
        if baseline in ("mamba", "auto"):
            try:
                fc = self.mamba_forecast(site, day, weather.series)
                baseline_power, baseline_source, forecast_info = fc.power.values, "mamba", fc.info
                warnings += fc.warnings
            except ForecastUnavailable as exc:
                if baseline == "mamba":
                    warnings.append(f"Mamba baseline unavailable ({exc}); fell back to the heating-curve baseline.")
                else:
                    warnings.append(f"Mamba forecast unavailable ({exc}); using heating-curve baseline.")

        plan = plan_day(
            index=price.series.index, price=price.series.values, tout=weather.series.values, tin0=tin0,
            thermal=thermal, setpoint_model=self.setpoint_for(site), baseline_power=baseline_power,
            baseline_source=baseline_source, t_min=t_min, t_max=t_max, power_mode=power_mode, force_optimisation=force,
        )
        warnings += plan.warnings
        return self._plan_response(plan, site, day, lat, lon, price, weather, tin0, tin_src, thermal,
                                   t_min, t_max, forecast_info, warnings)

    def _plan_response(self, plan: DayPlan, site, day, lat, lon, price, weather, tin0, tin_src, thermal,
                       t_min, t_max, forecast_info, warnings) -> dict:
        k = plan.kpis
        kpis = {
            "best_strategy": "Multi-start L-BFGS-B + LP check, setpoint-realised",
            **{key: (round(val, 4) if isinstance(val, float) else val) for key, val in k.items()},
        }
        return {
            "timestamps": _iso(plan.index),
            "baseline_power_kw": _clean(plan.baseline_power, 3),
            "planned_power_kw": _clean(plan.planned_power, 3),
            "optimized_power_kw": _clean(plan.power, 3),
            "optimized_setpoint_c": _clean(plan.setpoint, 1),
            "baseline_setpoint_c": None if plan.baseline_setpoint is None else _clean(plan.baseline_setpoint, 1),
            "indoor_temperature_c": _clean(plan.tin[:-1], 2),
            "baseline_indoor_temperature_c": _clean(plan.baseline_tin[:-1], 2),
            "price_eur_per_kwh": _clean(plan.price, 5),
            "outdoor_temperature_c": _clean(plan.outdoor_temp, 2),
            "kpis": kpis,
            "diagnostics": plan.diagnostics,
            "metadata": {
                "heatpump_id": site.heatpump_id,
                "building_id": site.building_id,
                "model_type": site.model_type,
                "num_predictions": len(plan.index),
                "target_date": str(day.date()),
                "timezone": settings.timezone,
                "location": "Thessaloniki, Greece",
                "latitude": lat,
                "longitude": lon,
                "start": plan.index[0].strftime("%Y-%m-%dT%H:%M:%S"),
                "end": (plan.index[-1] + pd.Timedelta(minutes=15)).strftime("%Y-%m-%dT%H:%M:%S"),
                "tin_initial_c": tin0,
                "tin_initial_source": tin_src,
                "comfort_band_c": [t_min, t_max],
                "supply_setpoint_limits_c": [settings.supply_sp_min_c, settings.supply_sp_max_c],
                "supply_setpoint_step_c": settings.supply_sp_step_c,
                "thermal_model": thermal_params_dict(thermal),
                "setpoint_model": self.setpoint_for(site).p.metadata,
                "data_sources": {
                    "prices": price.source,
                    "price_coverage": round(price.coverage, 3),
                    "weather": weather.source,
                    "baseline": k["baseline_source"],
                },
                "forecast_info": forecast_info,
                "warnings": warnings,
            },
        }

    # --------------------------------------------------------- winter season
    def _season_prices(self, days, zenith: bool, failed: Dict[str, str]) -> Dict[pd.Timestamp, np.ndarray]:
        """Real prices per local day on the naive 96-slot grid; unavailable days are reported, never invented."""
        tz = settings.timezone
        out: Dict[pd.Timestamp, np.ndarray] = {}
        if zenith:
            self.prices.prefetch(days[0], days[-1] + pd.Timedelta(days=1))
        for d in days:
            if (d + pd.Timedelta(days=1)).tz_localize(tz) - d.tz_localize(tz) != pd.Timedelta(hours=24):
                failed[str(d.date())] = "clock-change day (not 96 slots)"
                continue
            try:
                if zenith:
                    values = self.prices.get(d, allow_fallback=False).series.reindex(day_grid(d)).values
                else:
                    grid = pd.date_range(d.tz_localize(tz), periods=96, freq="15min").tz_convert("UTC")
                    values = mpc.prices(grid)
            except Exception as exc:
                logger.warning("winter_price_failed", date=str(d.date()), zenith=zenith, error=str(exc))
                failed[str(d.date())] = "no ZENITH prices" if zenith else "no published HEnEx prices"
                continue
            if len(values) == 96 and np.isfinite(values).all():
                out[d] = np.asarray(values, float)
            else:
                failed[str(d.date())] = "incomplete prices"
        return out

    def winter_season(
        self,
        start_date: Optional[str],
        end_date: Optional[str],
        heatpump_ids: Optional[List[int]],
        tin_initial: Optional[float],
        comfort_min_c: Optional[float] = None,
        comfort_max_c: Optional[float] = None,
        include_daily: bool = False,
        zenith: bool = False,
        baseline: str = "mamba",
    ) -> dict:
        if baseline not in ("mamba", "heating_curve"):
            raise InputError("Expected mamba or heating_curve")
        ids = heatpump_ids or [2, 3, 4]
        if not set(ids) <= {2, 3, 4}:
            raise InputError("Binary dispatch is calibrated for heat pumps 2, 3 and 4 only")
        for given, configured, name in ((comfort_min_c, settings.t_comfort_min, "comfort_min_c"),
                                        (comfort_max_c, settings.t_comfort_max, "comfort_max_c")):
            if given is not None and abs(given - configured) > 1e-9:
                raise InputError(f"{name} is configured with T_COMFORT_MIN / T_COMFORT_MAX, not per request")
        sites = [self.site(i) for i in dict.fromkeys(ids)]
        try:
            today = pd.Timestamp.now(tz=settings.timezone).tz_localize(None).normalize()
            end = pd.Timestamp(end_date).normalize() if end_date else today - pd.Timedelta(days=1)
            start = pd.Timestamp(start_date).normalize() if start_date else end - pd.Timedelta(days=29)
        except (ValueError, TypeError):
            raise InputError("Invalid start_date/end_date. Use YYYY-MM-DD.") from None
        if start > end:
            raise InputError(f"Start date ({start.date()}) must be on or before end date ({end.date()})")
        days = [d for d in pd.date_range(start, end, freq="D") if d.month in (10, 11, 12, 1, 2, 3, 4)]
        if not days:
            raise InputError("The requested period contains no heating-season days (Oct-Apr)")
        if len(days) > MAX_SEASON_DAYS:
            raise InputError(f"Period too long ({len(days)} heating days); the maximum is {MAX_SEASON_DAYS}")
        tin0 = DEFAULT_TIN if tin_initial is None else float(tin_initial)

        started = time.time()
        failed: Dict[str, str] = {}
        requested = len(days)
        pending = {str(d.date()): "in_progress" if d == today else "future" for d in days if d >= today}
        days = [d for d in days if d < today]
        period = dict(start_date=str(start.date()), end_date=str(end.date()), heating_days_in_range=requested,
                      pending_days=pending, pending_pump_days=len(pending)*len(sites))
        if not days:
            return dict(period=dict(period, total_days_analyzed=0, total_days_failed=0, failed_days={}),
                        metadata=dict(status="pending", baseline=baseline, warnings=["No completed local days yet."]))
        price_days = self._season_prices(days, zenith, failed)
        dam_issues = {} if zenith else failed.copy()
        dam = self._season_prices(days, False, dam_issues) if zenith else price_days
        weather_days: Dict[pd.Timestamp, np.ndarray] = {}
        for i in range(0, len(days), WEATHER_CHUNK_DAYS):
            chunk = days[i:i + WEATHER_CHUNK_DAYS]
            span = (chunk[-1] - chunk[0]).days + 1
            try:
                res = self.weather.get(settings.default_latitude, settings.default_longitude, chunk[0], days=span,
                                       allow_fallback=False)
            except WeatherUnavailable as exc:
                logger.warning("winter_weather_chunk_failed", start=str(chunk[0].date()), error=str(exc))
                continue
            for d in chunk:
                series = res.series[day_grid(d).intersection(res.series.index)]
                if len(series) == 96 and np.isfinite(series.values).all():
                    weather_days[d] = series.values
        for d in days:
            if d not in weather_days:
                failed.setdefault(str(d.date()), "no weather data")

        def run(site):
            first = days[0].tz_localize(settings.timezone)
            last = days[-1].tz_localize(settings.timezone)
            stop = (days[-1]+pd.Timedelta(days=1)).tz_localize(settings.timezone)
            history = indoor = None
            errors = (OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError)
            try:
                history = mpc.power_history(self.client, site, first, last)
            except errors as exc:
                logger.warning("season_meter_unavailable", hp=site.heatpump_id, error=type(exc).__name__)
            try:
                net = self.client.fetch_netatmo(site.building_id, first.tz_convert("UTC")-pd.Timedelta(minutes=75),
                                                stop.tz_convert("UTC"))
                indoor = indoor_series(net)
            except errors as exc:
                logger.warning("season_indoor_unavailable", hp=site.heatpump_id, error=type(exc).__name__)
            frames = observations(days, history, indoor, dam)
            issues = {}
            models = load_site(site.heatpump_id)
            result = replay(site.heatpump_id, days, price_days, weather_days, tin0,
                            self.setpoint_for(site) if baseline == "heating_curve" else None, site=models,
                            baseline=baseline, history=history, frames=frames, issues=issues)
            data = pd.concat(frames.values())
            report = summarize(data, models[0].threshold)
            report.update(heatpump_id=site.heatpump_id, forecast_issues=issues,
                          missing_slots={str(d.date()): dict(shelly=int(f.meter.isna().sum()),
                                                             netatmo=int(f.temperature.isna().sum()))
                                         for d, f in frames.items() if f.meter.isna().any() or f.temperature.isna().any()})
            if include_daily:
                report["daily"] = {str(d.date()): summarize(f, models[0].threshold) for d, f in frames.items()}
            return site, result, data, report

        with ThreadPoolExecutor(max_workers=len(sites)) as pool:
            replays = list(pool.map(run, sites))

        per_building, daily_rows = [], []
        totals = dict.fromkeys(("base_eur", "opt_eur", "base_kwh", "opt_kwh", "base_cold_h", "base_hot_h",
                                "opt_cold_h", "opt_hot_h", "starts", "on_h", "days"), 0.0)
        validation = summarize(pd.concat([item[2] for item in replays], ignore_index=True))
        validation.update(by_heatpump=[item[3] for item in replays], price_source="HEnEx Mainland Greece MCP",
                          price_issues=dam_issues,
                          notes=["Three-way costs use shared metered, forecast, dispatch and HEnEx intervals only.",
                                 "Bias is forecast minus meter. R² is null for constant or missing measurements.",
                                 "Netatmo uses the latest reading within 75 minutes at slot end. Longer gaps are unknown.",
                                 "ON hours are inferred from meter thresholds. Dispatch is simulated."])
        for site, (rows, hp_failed), _, report in replays:
            failed.update(hp_failed)
            if not rows:
                continue
            b = {k: float(sum(r[k] for r in rows)) for k in totals if k != "days"}
            b["days"] = len(rows)
            saving = b["base_eur"] - b["opt_eur"]
            per_building.append({
                "heatpump_id": site.heatpump_id, "building_id": site.building_id, "model_type": site.model_type,
                "days_analyzed": len(rows), "days_failed": len(days) - len(rows),
                "baseline_total_kwh": round(b["base_kwh"], 2), "optimized_total_kwh": round(b["opt_kwh"], 2),
                "baseline_total_eur": round(b["base_eur"], 2), "optimized_total_eur": round(b["opt_eur"], 2),
                "total_savings_eur": round(saving, 2),
                "savings_pct": round(100.0 * saving / b["base_eur"], 1) if b["base_eur"] > 0 else None,
                "compressor_starts": int(b["starts"]), "compressor_on_hours": round(b["on_h"], 1),
                "cold_hours": {"baseline": round(b["base_cold_h"], 2), "optimized": round(b["opt_cold_h"], 2)},
                "hot_hours": {"baseline": round(b["base_hot_h"], 2), "optimized": round(b["opt_hot_h"], 2)},
                "days_with_reserve_shortfall": sum(r["reserve_shortfall_kwh_th"] > 1e-5 for r in rows),
                "days_not_proven_optimal": sum(not r["optimal"] for r in rows),
                "avg_daily_cost_eur": round(b["opt_eur"] / len(rows), 4),
                "avg_daily_savings_eur": round(saving / len(rows), 4),
            })
            for k in totals:
                totals[k] += b[k]
            if include_daily:
                daily_rows.extend({
                    "date": str(r["date"].date()), "heatpump_id": site.heatpump_id,
                    "tout_avg_c": round(r["tout_avg_c"], 1),
                    "baseline_eur": round(r["base_eur"], 4), "optimized_eur": round(r["opt_eur"], 4),
                    "saving_eur": round(r["base_eur"] - r["opt_eur"], 4),
                    "saving_pct": round(100*(r["base_eur"] - r["opt_eur"])/r["base_eur"], 1) if r["base_eur"] > 1e-9 else None,
                    "starts": r["starts"], "on_hours": round(r["on_h"], 2),
                    "cold_hours": round(r["opt_cold_h"], 2), "hot_hours": round(r["opt_hot_h"], 2),
                } for r in rows)

        if totals["days"] == 0:
            raise DataUnavailable(
                f"No days could be analysed: {'ZENITH' if zenith else 'HEnEx'} prices, weather and {baseline} inputs are required for "
                f"each comparison. Examples: {list(failed.items())[:3]}.",
                validation=validation, period=dict(period, total_days_analyzed=0,
                                                   total_days_failed=len(days)*len(sites), failed_days=failed)
            )
        n_hp = len(per_building)
        saving = totals["base_eur"] - totals["opt_eur"]
        base_kwh, opt_kwh = totals["base_kwh"], totals["opt_kwh"]
        warnings = [
            "See validation for independent Shelly and Netatmo observations. Model comparison, not measured savings: the same outdoor series drives the plan and the evaluation.",
            "Optimised is binary ON/OFF "
            "dispatch with the end-of-day heat reserve. Both carry their own state between consecutive days.",
            "Costs are wholesale energy only." + (" Prices are ZENITH predictions, not published HEnEx MCP." if zenith else ""),
        ]
        for check in validation["by_heatpump"]:
            r2 = check["mamba_validation"]["r2"]
            if r2 is not None and r2 < 0:
                warnings.append(f"HP {check['heatpump_id']} Mamba R² is negative over the matched intervals. "
                                "The measured mean has lower squared error.")
            if check["measured"]["intervals"] < check["expected_intervals"]:
                warnings.append(f"HP {check['heatpump_id']} has incomplete meter coverage. Check validation.by_heatpump[].missing_slots.")
        if baseline == "mamba":
            warnings.append("Mamba uses the last four hours and a rolling load level from up to 72 hours of prior readings. "
                            "Baseline comfort is a 2R2C estimate. Dates may overlap model training.")
        if 2 in ids:
            warnings.append("HP 2 has poor held-out power accuracy. Treat its results as experimental.")
        out = {
            "period": {
                **period, "days_per_building": round(totals["days"] / n_hp, 1),
                "total_days_analyzed": int(totals["days"]), "total_days_failed": int(len(days)*len(sites)-totals["days"]),
                "failed_days": failed,
            },
            "validation": validation,
            "buildings": {
                "count": n_hp, "heatpump_ids": [b["heatpump_id"] for b in per_building],
                "building_ids": [b["building_id"] for b in per_building], "details": per_building,
            },
            "energy_totals": {
                "baseline_total_kwh": round(base_kwh, 2), "optimized_total_kwh": round(opt_kwh, 2),
                "energy_increase_kwh": round(opt_kwh - base_kwh, 2),
                "energy_increase_pct": round(100.0 * (opt_kwh - base_kwh) / base_kwh, 1) if base_kwh > 0 else None,
            },
            "cost_totals": {
                "baseline_total_eur": round(totals["base_eur"], 2), "optimized_total_eur": round(totals["opt_eur"], 2),
                "total_savings_eur": round(saving, 2),
                "savings_pct": round(100.0 * saving / totals["base_eur"], 1) if totals["base_eur"] > 0 else None,
            },
            "daily_averages_per_building": {
                "baseline_cost_eur": round(totals["base_eur"] / totals["days"], 4),
                "optimized_cost_eur": round(totals["opt_eur"] / totals["days"], 4),
                "savings_eur": round(saving / totals["days"], 4),
                "baseline_energy_kwh": round(base_kwh / totals["days"], 2),
                "optimized_energy_kwh": round(opt_kwh / totals["days"], 2),
            },
            "comfort": {
                "comfort_band_c": [settings.t_comfort_min, settings.t_comfort_max],
                "cold_hours": {"baseline": round(totals["base_cold_h"], 2), "optimized": round(totals["opt_cold_h"], 2)},
                "hot_hours": {"baseline": round(totals["base_hot_h"], 2), "optimized": round(totals["opt_hot_h"], 2)},
                "total_compressor_starts": int(totals["starts"]),
            },
            "metadata": {
                "baseline": baseline,
                "optimization_strategy": "Binary ON/OFF MILP dispatch (2R2C thermal model) with end-of-day heat reserve",
                "price_source": "ZENITH predictions" if zenith else "HEnEx Mainland Greece MCP",
                "initial_temperature_c": tin0,
                "location": "Thessaloniki, Greece", "latitude": settings.default_latitude,
                "longitude": settings.default_longitude,
                "buildings_analyzed": n_hp, "runtime_s": round(time.time() - started, 1),
                "note": "Days with missing inputs or failed solves are skipped and restart the state from the initial temperature.",
                "warnings": warnings,
            },
        }
        if include_daily:
            out["daily"] = daily_rows
        return out
