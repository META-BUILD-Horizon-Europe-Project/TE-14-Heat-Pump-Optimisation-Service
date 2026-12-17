"""
FastAPI REST API for the heat pump forecasting and optimisation service (TE-14).
"""
import io
import secrets
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Literal, Optional

import pandas as pd
import requests
from fastapi import FastAPI, Header, HTTPException, Path, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from ..config import settings
from .. import actuator, mpc
from ..advisory_schedule import PUMPS, read_schedules
from ..optimization.setpoint import SetpointModel
from ..optimization.dispatch import State, load_site, schedule
from ..service import DataUnavailable, HPService, InputError
from ..utils.logger import get_logger, setup_logging
from . import metrics

VERSION = "1.9.0"

setup_logging(settings.log_level, settings.log_file)
logger = get_logger(__name__)

service = HPService(settings.zenith_username, settings.zenith_password)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("api_starting")
    try:
        service.inference.load_model()
        logger.info("model_loaded_on_startup")
    except Exception as exc:  # the service still works without Mamba (physical fallback)
        logger.warning("model_load_failed_on_startup", error=str(exc))
    logger.info("api_started")
    yield
    logger.info("api_shutting_down")


tags_metadata = [
    {"name": "General", "description": "Service information and health checks. Use /health?deep=true to also probe the "
                                       "pilot data API and Open-Meteo."},
    {"name": "Forecasts", "description": "Inputs used by the optimisers, exposed for inspection: day-ahead electricity "
                                         "prices, outdoor temperature and the Mamba heat pump power forecast. All are 96 "
                                         "values per day at 15-minute resolution in local time (Europe/Athens)."},
    {"name": "Optimization", "description": "Cost-minimising heat pump advice. **Live MPC** (GET/POST /optimize/dispatch) "
                                             "returns an ON/OFF plan from now until Athens midnight, recomputed every "
                                             "quarter-hour, for HP 2, 3 and 4. It needs the X-MPC-Key header and never sends "
                                             "commands. **Day-ahead setpoint planner** (/optimize) and the **season replay** "
                                             "(/optimize/winter-season) are offline analyses."},
    {"name": "Actuation", "description": "Turns the cached live MPC advice into Daikin commands through the pilot gateway "
                                         "API (TE-12). **Dry-run by default**: nothing is sent unless the service runs with "
                                         "ACTUATOR_MODE=live and the request sets dry_run=false. Needs the X-MPC-Key header."},
    {"name": "Model Management", "description": "Reload the trained Mamba and setpoint models from disk without restarting."},
    {"name": "Legacy", "description": "Deprecated endpoints kept for backward compatibility."},
]

app = FastAPI(
    title="Heat Pump Optimisation Service (TE-14)",
    description=(
        "Advisory demand-response service for the Greek pilot heat pumps (HP 1-4, buildings in Thessaloniki).\n\n"
        "**What it does.** Every 15 minutes a model predictive controller (MPC) decides whether each compressor "
        "should be ON or OFF until midnight, so that electricity cost at day-ahead prices is minimised while the room "
        "stays in the comfort band (19-23 degC default) and keeps an end-of-day heat reserve. A per-pump Mamba model "
        "estimates what the pump would consume under normal operation, which gives a forecast saving.\n\n"
        "**Prices.** Published HEnEx Mainland Greece market clearing prices by default, or ZENITH predictions with "
        "`zenith=true`.\n\n"
        "**Safety.** The live endpoints are advisory. Only `next_action` applies to the current interval, and only "
        "while `valid_until` is in the future. Commands are sent only through /actuator, which is dry-run by default.\n\n"
    ),
    version=VERSION,
    openapi_tags=tags_metadata,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# === Error handling ===

@app.exception_handler(InputError)
async def input_error_handler(_: Request, exc: InputError):
    metrics.api_errors_total.labels(endpoint="-", error_type="input").inc()
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(DataUnavailable)
async def data_unavailable_handler(_: Request, exc: DataUnavailable):
    metrics.api_errors_total.labels(endpoint="-", error_type="data_unavailable").inc()
    return JSONResponse(status_code=503, content={"detail": str(exc), **exc.context})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.error("unhandled_error", path=request.url.path, error_type=type(exc).__name__, error=str(exc))
    metrics.api_errors_total.labels(endpoint=request.url.path, error_type=type(exc).__name__).inc()
    return JSONResponse(status_code=500, content={"detail": "Internal server error. See service logs."})


# === Request models ===

DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


class PricesRequest(BaseModel):
    target_date: Optional[str] = Field(
        None, example="2026-12-08", pattern=DATE_PATTERN,
        description="Date for prices (YYYY-MM-DD). Defaults to tomorrow if not provided.")


class WeatherForecastRequest(BaseModel):
    target_date: Optional[str] = Field(
        None, example="2026-12-08", pattern=DATE_PATTERN,
        description="Date for forecast (YYYY-MM-DD). Defaults to tomorrow if not provided.")



class PowerForecastRequest(BaseModel):
    target_date: Optional[str] = Field(
        None, example="2026-12-08", pattern=DATE_PATTERN,
        description="Date for forecast (YYYY-MM-DD). Defaults to tomorrow if not provided.")
    heatpump_id: Optional[int] = Field(
        default=3, example=3,
        description="Heat pump ID (1-4). Each HP corresponds to a different building in Thessaloniki.")
    tin_initial: Optional[float] = Field(
        default=None, ge=5, le=40, examples=[21.0],
        description="Initial indoor temperature (degC). Default: latest Netatmo reading, else 21.")


class OptimizeRequest(PowerForecastRequest):
    baseline: Literal["heating_curve", "mamba", "auto"] = Field(
        default="heating_curve",
        description="Reference for savings: 'heating_curve' = existing weather-compensated controller "
                    "(calibrated physical model); 'mamba' = Mamba power forecast; 'auto' = Mamba if available.")
    comfort_min_c: Optional[float] = Field(
        default=None, ge=10, le=30, examples=[19.0], description="Lower comfort bound (default: config, 19)")
    comfort_max_c: Optional[float] = Field(
        default=None, ge=10, le=35, examples=[23.0], description="Upper comfort bound (default: config, 23)")
    power_mode: Literal["achievable", "free"] = Field(
        default="achievable",
        description="'achievable' restricts power to what the HP can deliver through its supply setpoint; "
                    "'free' optimises in [0, p_max] (idealised, may not be realisable).")


class WinterAnalysisRequest(BaseModel):
    baseline: Literal["mamba", "heating_curve"] = "mamba"
    """Request model for the heating-season replay with binary ON/OFF dispatch."""
    model_config = {"extra": "forbid"}
    start_date: Optional[str] = Field(None, example="2026-12-01", pattern=DATE_PATTERN,
                                      description="Start date (YYYY-MM-DD). Defaults to 29 days before end_date.")
    end_date: Optional[str] = Field(None, example="2026-12-07", pattern=DATE_PATTERN,
                                    description="End date (YYYY-MM-DD). Defaults to yesterday (Europe/Athens).")
    heatpump_ids: Optional[List[Literal[2, 3, 4]]] = Field(
        default=None, example=[3], description="Heat pump IDs to analyze (default: 2, 3 and 4).")
    tin_initial: Optional[float] = Field(default=None, ge=5, le=40, examples=[21.0], description="Initial indoor temperature (degC)")
    comfort_min_c: Optional[float] = Field(default=None, ge=10, le=30, examples=[19.0],
                                           description="Must equal the configured T_COMFORT_MIN if given")
    comfort_max_c: Optional[float] = Field(default=None, ge=10, le=35, examples=[23.0],
                                           description="Must equal the configured T_COMFORT_MAX if given")
    include_daily: bool = Field(default=False, description="Include a per-day result table")
    zenith: bool = Field(default=False, description="Price the replay with ZENITH predictions instead of published HEnEx MCP")


# === General ===

@app.get("/", tags=["General"], summary="Service information",
         description="Service name, version and the list of main endpoints. Use it to check that the API is reachable.")
async def root():
    return {
        "service": "Heat Pump Power Forecasting API",
        "version": VERSION,
        "description": "Mamba-based forecasting and optimization for heat pump power consumption",
        "docs": "/docs",
        "endpoints": ["/health", "/prices", "/forecasts/weather", "/forecasts/power", "/optimize",
                      "/optimize/winter-season", "/optimize/dispatch", "/optimize/schedule",
                      "/optimize/schedule/{heatpump_id}", "/actuator/{heatpump_id}/run", "/model/load"],
    }


@app.get("/health", tags=["General"], summary="Health check",
         description="Reports whether the Mamba and setpoint models are loaded. With `deep=true` it also probes the "
                     "pilot data API and Open-Meteo and returns status `degraded` if either is unreachable. A healthy API "
                     "does not guarantee a current MPC plan for every pump: check the worker logs for that.")
async def health_check(deep: bool = Query(False, description="Also probe the pilot API and Open-Meteo")):
    body = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": bool(service.inference.is_loaded),
        "setpoint_model_calibrated": "calibrated_at" in service.setpoint_model.p.metadata,
        "version": VERSION,
    }
    if deep:
        probes = {}
        for name, url in (("pilot_api", settings.api_base_url + "/devices/heatpump/data/"),
                          ("open_meteo", "https://api.open-meteo.com/v1/forecast?latitude=40.6&longitude=22.9&hourly=temperature_2m&forecast_days=1")):
            try:
                auth = (settings.api_username, settings.api_password) if name == "pilot_api" else None
                probes[name] = requests.get(url, auth=auth, timeout=5).status_code == 200
            except requests.RequestException:
                probes[name] = False
        body["dependencies"] = probes
        if not all(probes.values()):
            body["status"] = "degraded"
    return body


@app.get("/metrics", tags=["General"], include_in_schema=False)
async def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# === Forecasts ===

@app.post("/prices", tags=["Forecasts"], summary="Get electricity prices",
          description="ZENITH day-ahead (DAM) price predictions for one local day: 96 values at 15-minute resolution "
                      "in EUR/kWh, with min, max and mean. Defaults to tomorrow. If the date is not available a "
                      "**flagged fallback profile** is returned: check `metadata.source` (`dam_api`, "
                      "`dam_recent_profile` or `static_profile`) and `warnings`. These are predictions, not published HEnEx "
                      "prices. The live MPC uses HEnEx unless called with `zenith=true`.")
def get_dam_prices(req: PricesRequest):
    day = service.resolve_day(req.target_date)
    result = service.get_prices(day)
    values = result.series.values
    return {
        "timestamps": [t.strftime("%Y-%m-%dT%H:%M:%S") for t in result.series.index],
        "prices_eur_per_kwh": [round(float(v), 6) for v in values],
        "metadata": {
            "target_date": str(day.date()),
            "timezone": settings.timezone,
            "num_prices": len(values),
            "min_price": float(values.min()),
            "max_price": float(values.max()),
            "mean_price": float(values.mean()),
            "source": result.source,
            "coverage": round(result.coverage, 3),
            "warnings": result.warnings,
        },
    }


@app.post("/forecasts/weather", tags=["Forecasts"], summary="Get weather forecast",
          description="Outdoor air temperature (degC) for one local day at the pilot location (Thessaloniki) from "
                      "Open-Meteo, interpolated from hourly to 15 minutes: 96 values. Past days come from the archive, "
                      "current and future days from the forecast. Defaults to tomorrow. `metadata.source` and "
                      "`warnings` flag any fallback to climatology.")
def get_weather_forecast(req: WeatherForecastRequest):
    day = service.resolve_day(req.target_date)
    result = service.get_weather(settings.default_latitude, settings.default_longitude, day)
    values = result.series.values
    return {
        "timestamps": [t.strftime("%Y-%m-%dT%H:%M:%S") for t in result.series.index],
        "outdoor_temperature_celsius": [round(float(v), 2) for v in values],
        "metadata": {
            "target_date": str(day.date()),
            "timezone": settings.timezone,
            "num_forecasts": len(values),
            "min_temp": float(values.min()),
            "max_temp": float(values.max()),
            "mean_temp": float(values.mean()),
            "latitude": settings.default_latitude,
            "longitude": settings.default_longitude,
            "source": result.source,
            "warnings": result.warnings,
        },
    }


@app.post("/forecasts/power", tags=["Forecasts"], summary="Get power forecast",
          description="Day-ahead (96 x 15 min) electrical power forecast (kW) of one heat pump under **normal "
                      "operation**, with the original Mamba model and a rolling autoregressive forecast seeded with the "
                      "latest sensor history. Falls back to the physical heating-curve model, flagged in the response, "
                      "if the history is older than 30 hours or unavailable. This is the day-ahead baseline of the "
                      "original planner. The live MPC uses its own per-pump baselines (summary.baseline_validation).")
def get_power_forecast(req: PowerForecastRequest):
    started = time.time()
    out = service.power_forecast(req.heatpump_id, req.target_date, req.tin_initial)
    metrics.forecast_requests_total.labels(status="success").inc()
    metrics.forecast_duration_seconds.observe(time.time() - started)
    return out


# === Optimization ===

class DispatchState(BaseModel):
    """Starting state of the simulation (before the first of the 96 slots)."""
    air: float = Field(ge=5, le=45, description="Indoor air temperature (degC)")
    mass: float = Field(ge=5, le=45, description="Effective building fabric (thermal mass) temperature (degC)")
    on: bool = Field(description="Whether the compressor is currently ON")
    elapsed: int = Field(ge=1, description="Consecutive 15-minute slots in the current state")


class DispatchRequest(BaseModel):
    model_config = {"extra": "forbid"}
    heatpump_id: Literal[2, 3, 4] = Field(description="Heat pump with a dispatch calibration (2, 3 or 4)")
    initial: DispatchState
    outdoor_c: List[float] = Field(min_length=96, max_length=96,
                                   description="Outdoor temperature (degC) for 96 consecutive 15-minute slots")
    price_eur_per_kwh: List[float] = Field(min_length=96, max_length=96,
                                           description="Electricity price (EUR/kWh) for the same 96 slots")


class CompressorFeedback(BaseModel):
    """Verified compressor state from a controller. Replaces the state inferred from meter power for one request."""
    observed_at: datetime = Field(description="ISO timestamp with offset, no older than 15 minutes and from today")
    on: bool = Field(description="Whether the compressor is ON")
    elapsed: int = Field(ge=1, description="Completed consecutive quarter-hours in this state")
    starts_today: int = Field(ge=0, description="Actual compressor starts since Athens midnight")


class LiveDispatch(BaseModel):
    mode: Literal["mpc"] = Field(description="Must be 'mpc'. Selects the live rolling plan instead of a 96-slot simulation.")
    heatpump_id: Literal[2, 3, 4] = Field(description="Heat pump to plan for (2, 3 or 4)")
    feedback: Optional[CompressorFeedback] = Field(
        None, description="Optional verified compressor state. Used for this request only. Without it the state "
                          "and start count are inferred from the dedicated meter.")
    zenith: bool = Field(False, description="Price the plan with ZENITH predictions instead of published HEnEx MCP")

    model_config = {"extra": "forbid"}


def _authorize_mpc(token):
    if not token or not secrets.compare_digest(token.encode(), mpc.key().encode()):
        raise HTTPException(401, "Valid X-MPC-Key required")


def _live_result(hp, token, *, cached=False, feedback=None, zenith=False):
    _authorize_mpc(token)
    try:
        if cached and not zenith:
            result = mpc.latest(hp)
        elif zenith:
            result = mpc.compute(hp, feedback, service.prices)
        else:
            result = mpc.compute(hp, feedback)
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except mpc.Unavailable as exc:
        raise DataUnavailable(str(exc)) from exc
    except Exception as exc:
        logger.error("mpc_failed", heatpump_id=hp, reason=type(exc).__name__)
        raise DataUnavailable("MPC inputs or solver unavailable") from exc


LIVE_RESPONSES = {
    401: {"description": "Missing or invalid X-MPC-Key header"},
    503: {"description": "No usable advice: no worker result yet, expired plan, or missing meter, weather, price or "
                         "indoor data. The detail message gives the reason. Never reuse an old plan."},
}
LIVE_FIELDS = (
    "\n\n**Key response fields.** `next_action` (`on`, `supply_c`) is the only part to act on now. "
    "`valid_until` is when the plan expires. `compressor_on`, `supply_c`, `power_kw`, `air_c`, `mass_c`, `timestamps` and "
    "`price_eur_per_kwh` are per-slot arrays from now to midnight (92-100 slots on clock-change days). `air_c` and "
    "`mass_c` are temperatures at the **end** of each slot. `summary` compares the plan with the Mamba baseline at the "
    "same prices (`baseline_cost_eur`, `optimized_cost_eur`, `estimated_savings_eur`, `estimated_savings_pct`, `status`: "
    "`forecast`, `experimental` or `unavailable`). These are remaining-day forecasts, not measured savings. `warnings` "
    "must be read before use. `starts_used` is the count of compressor starts today, `shortfall_kwh_th` is any unreachable "
    "end-of-day heat reserve, and `cold_hours` / `hot_hours` are predicted time outside the comfort band."
)


SCHEDULE_DESCRIPTION = (
    "Advisory only. Reads the latest HEnEx MPC plan without sending commands. "
    "Use controller=rooms for an experimental read-only recalculation with room limits, uncertainty "
    "margins and two-threshold activity inference. The current controller reads the worker cache. "
    "Read intervals for each 15-minute action, supply_c, indoor_end_c, outdoor_c, price_eur_per_kwh, "
    "power_kw, energy_kwh, cost_eur and reason. Analysis compares the plan to leaving heating off. "
    "Periods group identical consecutive actions and supply temperatures with a readable label. "
    "ON temperatures are recommended supply water temperatures from the heating curve. OFF has no temperature. "
    "The first period includes the current quarter-hour. Refresh at valid_until even if that period continues. "
    "Later periods through Athens midnight may change. Requires X-MPC-Key."
)


def _schedule_view(token, hp=None, controller="current"):
    _authorize_mpc(token)
    if hp is not None and hp not in PUMPS:
        raise InputError("Expected heat pump 2, 3 or 4")
    try:
        schedules, unavailable = read_schedules(PUMPS if hp is None else (hp,), controller=controller)
    except mpc.Unavailable as exc:
        raise DataUnavailable(str(exc)) from exc
    if not schedules:
        reason = unavailable[0]["reason"] if hp is not None else "No current schedules"
        raise DataUnavailable(reason, advisory_only=True, unavailable=unavailable)
    result = schedules[0] if hp is not None else dict(
        advisory_only=True, schedules=schedules, unavailable=unavailable)
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@app.get("/optimize/schedule", tags=["Optimization"], responses=LIVE_RESPONSES,
         summary="Read grouped schedules for HP 2, 3 and 4",
         description=SCHEDULE_DESCRIPTION + " Returns schedules and unavailable lists. HTTP 503 if none are current.")
def all_schedules(controller: Literal["current", "rooms"] = "current",
                  x_mpc_key: Optional[str] = Header(None, alias="X-MPC-Key")):
    return _schedule_view(x_mpc_key, controller=controller)


@app.get("/optimize/schedule/{heatpump_id}", tags=["Optimization"], responses=LIVE_RESPONSES,
         summary="Read one heat pump's grouped ON/OFF schedule", description=SCHEDULE_DESCRIPTION)
def pump_schedule(heatpump_id: int = Path(description="2, 3 or 4", examples=[3]),
                  controller: Literal["current", "rooms"] = "current",
                  x_mpc_key: Optional[str] = Header(None, alias="X-MPC-Key")):
    return _schedule_view(x_mpc_key, heatpump_id, controller)


@app.get("/optimize/dispatch/{heatpump_id}", tags=["Optimization"], responses=LIVE_RESPONSES,
         summary="Read the live MPC advice for one heat pump",
         description="Returns the latest unexpired plan that the background worker computed at the last quarter-hour "
                     "boundary: an ON/OFF schedule from now until Athens midnight at published HEnEx prices, plus the "
                     "forecast cost against normal operation. Instant, because nothing is recalculated. With "
                     "`zenith=true` the plan is instead computed on demand with ZENITH price predictions and the cached "
                     "plan is left untouched (503 if ZENITH prices are incomplete or on a clock-change day). "
                     "**Advisory only**: OFF needs independent compressor control (see /actuator). "
                     "Requires the `X-MPC-Key` header. `heatpump_id` must be 2, 3 or 4."+LIVE_FIELDS)
def current_dispatch(heatpump_id: int = Path(description="Heat pump ID: 2, 3 or 4", examples=[3]),
                     zenith: bool = Query(False, description="Recalculate now with ZENITH prices instead of reading the cached HEnEx plan"),
                     x_mpc_key: Optional[str] = Header(None, description="Private MPC key (data/mpc/api.key or MPC_API_KEY)")):
    """Read the latest advisory. The summary compares remaining MPC and Mamba costs at the same prices.
    With zenith=true the plan is computed on demand from ZENITH predictions and the cached plan is untouched."""
    if heatpump_id not in (2, 3, 4):
        raise InputError("Expected heat pump 2, 3 or 4")
    return _live_result(heatpump_id, x_mpc_key, cached=True, zenith=zenith)


@app.post("/optimize/dispatch", tags=["Optimization"], responses=LIVE_RESPONSES,
          summary="Recalculate the live MPC now, or simulate a 96-slot day",
          description="Two modes, chosen by the request body.\n\n"
                      "**Live** (`{\"mode\":\"mpc\",\"heatpump_id\":3}`): recalculates immediately from current "
                      "measurements, weather and prices, without replacing the worker's cached plan. Optional `feedback` "
                      "supplies a verified compressor state (on/off, elapsed quarter-hours, starts today) instead of "
                      "inferring it from meter power, for this request only. Optional `zenith: true` uses ZENITH price "
                      "predictions instead of HEnEx. Needs the `X-MPC-Key` header.\n\n"
                      "**Simulation** (no `mode`): plans 96 caller-supplied quarter-hours from an explicit initial "
                      "state, with caller-supplied outdoor temperatures and prices. No live data, no Mamba summary, no "
                      "key. Use it for what-if studies. OFF needs an independent enable command, and HP 2 has poor "
                      "held-out accuracy."+LIVE_FIELDS)
def dispatch_schedule(req: LiveDispatch | DispatchRequest,
                      x_mpc_key: Optional[str] = Header(None, description="Private MPC key. Required for live mode only")):
    """Advisory 96-slot schedule in input order. OFF requires separate compressor control."""
    if isinstance(req, LiveDispatch):
        return _live_result(req.heatpump_id, x_mpc_key, feedback=req.feedback.model_dump() if req.feedback else None,
                            zenith=req.zenith)
    try:
        site = load_site(req.heatpump_id)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise DataUnavailable("Dispatch calibration missing or invalid. Run scripts/fit_dispatch.py.") from exc
    try:
        plan = schedule(site, State(**req.initial.model_dump()), req.outdoor_c, req.price_eur_per_kwh)
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    except RuntimeError as exc:
        raise DataUnavailable(str(exc)) from exc
    notes = ["Simulation only. OFF requires an independent enable command. Supply temperatures apply only when ON."]
    if req.heatpump_id == 2:
        notes.append("HP 2 has poor held-out power accuracy. Do not rely on this plan for live control.")
    if plan["shortfall_kwh_th"] > 1e-5:
        notes.append("Even maximum available heat cannot meet the forecast reserve.")
    if plan["solver_status"]:
        notes.append("Solver stopped before proving optimality. Check mip_gap.")
    return {"heatpump_id": req.heatpump_id, "advisory_only": True, "warnings": notes, **plan}


def _schedule_csv(result: dict) -> str:
    df = pd.DataFrame({
        "timestamp": result["timestamps"],
        "setpoint_celsius": result["optimized_setpoint_c"],
        "pred_hp_power_kw": result["optimized_power_kw"],
        "baseline_power_kw": result["baseline_power_kw"],
        "pred_tin_celsius": result["indoor_temperature_c"],
        "price_eur_per_kwh": result["price_eur_per_kwh"],
    })
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


@app.post("/optimize", tags=["Optimization"], summary="Optimize heat pump schedule",
          description="**Original day-ahead planner.** Supply-water setpoint schedule (96 x 15 min) for one day that "
                      "minimises electricity cost within the comfort band using ZENITH price predictions. Power is "
                      "converted to setpoints with a calibrated physical model, quantised to controller resolution, and "
                      "re-verified in closed loop; KPIs describe the realised schedule. The savings baseline is the "
                      "heating curve by default, or the Mamba forecast with `baseline`. It has no ON/OFF control and no "
                      "authentication. Outside the heating season (May-Sep) the optimisation is bypassed unless forced. "
                      "`?format=csv` returns the schedule as CSV. For ON/OFF advice use /optimize/dispatch.")
def run_optimization(req: OptimizeRequest,
                     format: Literal["json", "csv"] = Query("json", description="json (default) or csv (schedule table only)")):
    started = time.time()
    out = service.optimise_day(
        req.heatpump_id, req.target_date, req.tin_initial,
        req.baseline, req.comfort_min_c, req.comfort_max_c, req.power_mode)
    metrics.optimization_requests_total.labels(status="success").inc()
    metrics.optimization_duration_seconds.observe(time.time() - started)
    if format == "csv":
        return Response(_schedule_csv(out), media_type="text/csv")
    return out


@app.post("/optimize/winter", tags=["Legacy"], summary="[DEPRECATED] Force winter optimization",
          description="Deprecated. Same as /optimize but always optimises, even outside the heating season (May-Sep). "
                      "Use /optimize instead.")
def run_winter_optimization(req: OptimizeRequest):
    return service.optimise_day(
        req.heatpump_id, req.target_date, req.tin_initial,
        req.baseline, req.comfort_min_c, req.comfort_max_c, req.power_mode, force=True)


@app.post("/optimize/winter-season", tags=["Optimization"], summary="Replay a heating season with binary dispatch",
          description="Chronological replay of every heating-season day in a period (default: the last 30 days, "
                      "at most 62 heating days) for HP 2, 3 and 4. Compares per-pump Mamba (default) or heating_curve with binary "
                      "ON/OFF dispatch and an end-of-day heat reserve, and aggregates cost, energy, comfort and starts "
                      "per building. Prices are published HEnEx MCP, or ZENITH predictions with zenith=true. Uses real "
                      "prices and weather only: days without them are reported under 'failed_days', never invented. "
                      "See validation.three_way for measured Shelly, Mamba and optimised costs at HEnEx prices, "
                      "validation.by_heatpump for period errors and Netatmo comfort. Current and future dates "
                      "are pending. An entirely pending range has no totals.")
def analyze_winter_season(req: WinterAnalysisRequest):
    out = service.winter_season(
        req.start_date, req.end_date, req.heatpump_ids, req.tin_initial,
        req.comfort_min_c, req.comfort_max_c, req.include_daily, req.zenith, baseline=req.baseline)
    metrics.optimization_requests_total.labels(status="success").inc()
    return out


# === Actuation ===

ACTUATOR_RESPONSES = {
    401: {"description": "Missing or invalid X-MPC-Key header"},
    400: {"description": "heatpump_id must be 2, 3 or 4"},
}


def _actuator_hp(heatpump_id, token):
    _authorize_mpc(token)
    if heatpump_id not in (2, 3, 4):
        raise InputError("Expected heat pump 2, 3 or 4")


@app.post("/actuator/{heatpump_id}/run", tags=["Actuation"], responses=ACTUATOR_RESPONSES,
          summary="Apply the live MPC advice to one heat pump (dry-run by default)",
          description="Takes the worker's cached advice (`next_action`) and works out the Daikin commands that move "
                      "the unit from its last known state to the advised state. Only **changes** are sent, because the "
                      "Daikin cloud is rate limited:\n\n"
                      "* ON: `POST /gateway/{gw}/temp/{supply_c}/mode/heating` (when the setpoint changed) then "
                      "`POST /gateway/{gw}/status/on`.\n"
                      "* OFF: `POST /gateway/{gw}/status/off`.\n\n"
                      "**Dry-run is the default** (`dry_run=true`): the response lists the calls that would be made and "
                      "nothing is sent. Commands are only sent when the service is started with `ACTUATOR_MODE=live` "
                      "**and** this request sets `dry_run=false`. In live mode every command is read back from "
                      "`/gateway/{gw}/setup/status/` and `verified` says whether the unit reports the commanded state. "
                      "An unverified command is retried after 5 minutes.\n\n"
                      "**Safety rules.** Nothing is sent when the plan is missing or expired, or for HP 2 / "
                      "experimental plans unless `ACTUATOR_ALLOW_EXPERIMENTAL=true`. If the unit was last switched OFF "
                      "and no valid plan is available, it is switched back ON (`decision: failsafe`). A daily call budget "
                      "(`ACTUATOR_MAX_CALLS_PER_DAY`, default 120) blocks further live commands. Every decision is "
                      "appended to data/mpc/actuator_log.jsonl. Needs the `X-MPC-Key` header.\n\n"
                      "**Response.** `decision` is `send`, `noop`, `blocked`, `failsafe`, `unverified` or `error`, with "
                      "`reason`, `calls` (each with `request`, `sent`, `http_status`), `verified` and the masked `gateway`.")
def run_actuator(heatpump_id: int = Path(description="Heat pump ID: 2, 3 or 4", examples=[3]),
                 dry_run: bool = Query(True, description="True (default): report the commands without sending. False: send, "
                                                          "only if the service runs with ACTUATOR_MODE=live."),
                 x_mpc_key: Optional[str] = Header(None, description="Private MPC key (data/mpc/api.key or MPC_API_KEY)")):
    _actuator_hp(heatpump_id, x_mpc_key)
    return actuator.run(heatpump_id, dry_run=dry_run)


@app.get("/actuator/{heatpump_id}/status", tags=["Actuation"], responses=ACTUATOR_RESPONSES,
         summary="Actuator configuration and last known unit state",
         description="Shows the configured mode (`off`, `dry_run` or `live`), the daily call budget, whether "
                     "experimental plans may be actuated, and the last state the actuator believes it sent (separately "
                     "for dry-run and live), including the number of calls used today. Reads local state only and "
                     "makes no call to the pilot or Daikin API. Needs the `X-MPC-Key` header.")
def actuator_status(heatpump_id: int = Path(description="Heat pump ID: 2, 3 or 4", examples=[3]),
                    x_mpc_key: Optional[str] = Header(None, description="Private MPC key (data/mpc/api.key or MPC_API_KEY)")):
    _actuator_hp(heatpump_id, x_mpc_key)
    return actuator.status(heatpump_id)


# === Model management ===

@app.post("/model/load", tags=["Model Management"], summary="Reload models from disk",
          description="Reloads the day-ahead Mamba forecasting model and the per-pump setpoint models from "
                      "data/models without restarting the service. Use it after retraining or recalibrating. Returns the "
                      "model's stored MAE, RMSE and R2. The live MPC baselines (data/calibration/baseline_hp*.pt) are read "
                      "on every request and need no reload. Returns 500 if loading fails.")
def load_model():
    try:
        service.inference.load_model()
    except Exception as exc:
        logger.error("model_load_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Model loading failed: {exc}") from exc
    service.reload_setpoint_models()
    return {
        "status": "success",
        "message": "Model loaded successfully",
        "model_metrics": {k: service.inference.metadata.get(k) for k in ("mae", "rmse", "r2")},
        "setpoint_model_calibrated": "calibrated_at" in service.setpoint_model.p.metadata,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port, reload=False,
                log_level=settings.log_level.lower())
