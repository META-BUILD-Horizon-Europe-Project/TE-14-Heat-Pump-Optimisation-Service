"""One advisory MPC step. Reconstruct feedback from measurements on every call."""
from dataclasses import asdict
from pathlib import Path
import json
import os
import secrets
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests

from .config import PROJECT_ROOT, settings
from .data.api_client import APIClient
from .data.exchange import ZONE, market_day
from .data.registry import get_site
from .data.weather import FORECAST_URL
from .data.prices import PriceUnavailable
from .optimization.dispatch import State, load_site, schedule
from .optimization.room_control import room_limits, meter_state
from .models.baseline import hp2_magnitude, meter_series, predict

ROOT = PROJECT_ROOT / "data/mpc"
STEP = pd.Timedelta(minutes=15)


class Unavailable(Exception):
    pass


def key():
    configured = os.environ.get("MPC_API_KEY")
    if configured:
        return configured
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = ROOT/"api.key"
    if not path.exists():
        with NamedTemporaryFile(dir=ROOT, delete=False) as tmp:
            tmp.write(secrets.token_urlsafe(32).encode())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            pass
        finally:
            Path(tmp.name).unlink()
    return path.read_text().strip()


def horizon(now):
    start = now.tz_convert("UTC").floor("15min")
    midnight = start.tz_convert(settings.timezone).normalize()
    stop = (midnight + pd.DateOffset(days=1)).tz_convert("UTC")
    return pd.date_range(start, stop, freq=STEP, inclusive="left")


def prices(grid):
    folder = ROOT/"dam"
    folder.mkdir(parents=True, exist_ok=True)
    days = grid.tz_convert(ZONE).tz_localize(None).normalize().unique()
    p = pd.concat([market_day(folder, d) for d in days]).reindex(grid)
    if not np.isfinite(p).all():
        raise Unavailable("Incomplete published DAM prices")
    return p.values


def zenith_prices(provider, grid):
    """ZENITH day-ahead predictions on the MPC grid. Never falls back to a synthetic profile."""
    local = grid.tz_convert(settings.timezone)
    if local[0].utcoffset() != local[-1].utcoffset():
        raise Unavailable("ZENITH prices are not supported on clock-change days")
    naive = local.tz_localize(None)
    try:
        result = provider.get(naive[0].normalize(), allow_fallback=False)
    except PriceUnavailable as exc:
        raise Unavailable(f"ZENITH prices unavailable: {exc}") from exc
    p = result.series.reindex(naive)
    if not np.isfinite(p).all():
        raise Unavailable("Incomplete ZENITH prices")
    return p.values


def weather(site, grid):
    response = requests.get(FORECAST_URL, params=dict(latitude=site.latitude, longitude=site.longitude,
        hourly="temperature_2m", timezone="UTC", forecast_days=2), timeout=10)
    response.raise_for_status()
    hourly = response.json()["hourly"]
    s = pd.Series(hourly["temperature_2m"], index=pd.to_datetime(hourly["time"], utc=True))
    out = s.resample("15min").interpolate(limit=3, limit_area="inside").reindex(grid)
    if not out.between(-50, 60).all():
        raise Unavailable("Incomplete outdoor forecast")
    return out.values


def _mass_history(observed, slot):
    """Bridge one stable, bounded interior gap only for the latent mass estimate."""
    grid = pd.date_range(observed.index[0], slot, freq=STEP)
    values = observed.reindex(grid).ffill(limit=8)
    if not values.isna().any():
        return values, None
    # Keep the original hold rule everywhere else. Never extrapolate past a stale sensor.
    gaps = observed.index.to_series().diff()
    long = gaps[gaps > 9*STEP]
    if len(long) != 1 or long.iloc[0] > 16*STEP:
        raise Unavailable("Indoor history has multiple gaps or a gap beyond four hours")
    right = long.index[0]
    left = right - long.iloc[0]
    if abs(observed[right] - observed[left]) > 0.5:
        raise Unavailable("Indoor history gap has inconsistent temperatures")
    span = values.loc[left:right].index
    values.loc[left:right] = np.linspace(observed[left], observed[right], len(span))
    if values.isna().any():
        raise Unavailable("Indoor history gap is not bounded by observations")
    return values, dict(start=left.tz_convert(settings.timezone).isoformat(),
                        end=right.tz_convert(settings.timezone).isoformat(),
                        interpolated_slots=len(span)-2)


def feedback(client, site, models, now, supplied=None, history=None, *, diagnostics=None, room_aware=False):
    el, thermal = models
    slot = horizon(now)[0]
    midnight = slot.tz_convert(settings.timezone).normalize().tz_convert("UTC")
    since = midnight-pd.Timedelta(hours=48)
    args = (site.building_id, since, now)
    net = client.fetch_netatmo(*args, include_rooms=True) if room_aware else client.fetch_netatmo(*args)
    if room_aware:
        readings, ages = [], []
        for series in net.attrs.pop("rooms"):
            valid = series.loc[since:now].dropna()
            readings.append(float(valid.iloc[-1]) if len(valid) else np.nan)
            ages.append((now-valid.index[-1]).total_seconds()/60 if len(valid) else np.inf)
        diagnostics["sensors"] = readings, ages
    if net.empty:
        raise Unavailable("No Netatmo readings")
    temp = pd.Series(net.temperature.values, index=pd.to_datetime(net.timestamp, utc=True)).sort_index()
    temp = temp.loc[since:now].dropna()
    if temp.empty or now-temp.index[-1] > pd.Timedelta(minutes=90) or not 5 <= temp.iloc[-1] <= 40:
        raise Unavailable("Indoor reading invalid or older than 90 minutes")
    # Average asynchronous room sensors within a completed or partial interval.
    observed = temp.resample("15min", origin=slot).mean().dropna()
    if diagnostics is not None:
        latest_bin = temp.loc[observed.index[-1]:]
        spread = float(latest_bin.max()-latest_bin.min())
        if spread >= 1.0:
            diagnostics["indoor_spread_c"] = spread
    if not observed.between(5, 40).all():
        raise Unavailable("Invalid room temperature history")
    # Integrate dTm/dt=(Ta-Tm)/(R_mass*C_mass) from observed air only.
    past = observed.loc[:midnight-STEP]
    if past.empty or midnight-past.index[-1] > pd.Timedelta(hours=2):
        raise Unavailable("No indoor reading near local midnight for reserve")
    mass = float(observed.iloc[0])
    decay = np.exp(-.25/(thermal.r_mass*thermal.c_mass))
    series, gap = _mass_history(observed, slot)
    if gap and diagnostics is not None:
        diagnostics["mass_history_gap"] = gap
    for ts, val in series.items():
        if ts == midnight:
            midnight_mass = mass
        if ts < slot:
            mass = decay*mass+(1-decay)*val
    anchor = (past.iloc[-1]*thermal.c_air + midnight_mass*thermal.c_mass)/(thermal.c_air+thermal.c_mass)
    target = np.clip(anchor, settings.t_comfort_min, (settings.t_comfort_min+settings.t_comfort_max)/2)
    if supplied is not None:
        stamp = pd.Timestamp(supplied["observed_at"])
        if stamp.tzinfo is None or not now-STEP <= stamp <= now or stamp < midnight:
            raise Unavailable("Controller feedback must be timezone-aware and current")
        on, age, starts = supplied["on"], supplied["elapsed"], supplied["starts_today"]
    else:
        measured = history if history is not None else power_history(client, site, midnight, now)
        needed = pd.date_range(midnight-pd.Timedelta(hours=6), slot, freq=STEP, inclusive="left")
        measured = measured.reindex(needed)
        if not np.isfinite(measured).all() or (measured < 0).any():
            raise Unavailable("Missing or negative meter readings. Supply verified compressor feedback.")
        if room_aware:
            on, age, starts, diagnostics["meter_state"] = meter_state(el, measured, midnight)
        else:
            bits = measured > el.threshold
            starts = int((bits & ~bits.shift(fill_value=False)).loc[midnight:].sum())
            on = bool(bits.iloc[-1])
            age = int((bits.values[::-1] == on).cumprod().sum())
    if starts > settings.max_cycles_per_day:
        raise Unavailable("Recorded compressor starts exceed configured daily limit")
    state = State(float(observed.iloc[-1]), float(mass), on, age)
    return state, starts, float(target), temp.index[-1].isoformat()


def power_history(client, site, midnight, now):
    meter = client.fetch_shelly(site.building_id, midnight-pd.Timedelta(days=3), now+pd.Timedelta(days=1))
    readings = meter_series(meter, os.environ.get("MPC_METER_TIMEZONE", settings.timezone))
    return hp2_magnitude(readings, site.heatpump_id)


def comparison(hp, history, grid, outside, price, plan):
    summary = dict(baseline="Mamba", optimized_cost_eur=plan["cost_eur"],
                   optimized_energy_kwh=plan["energy_kwh"], baseline_cost_eur=None,
                   baseline_energy_kwh=None, estimated_savings_eur=None, estimated_savings_pct=None)
    try:
        if history is None:
            raise ValueError("Missing meter history")
        power, validation = predict(hp, history, grid, outside)
    except (OSError, ValueError, RuntimeError, KeyError):
        return dict(summary, status="unavailable"), None
    cost = float(.25 * np.dot(price, power))
    delta = cost-plan["cost_eur"]
    return dict(summary, status="experimental" if hp==2 or validation["r2"]<=0 else "forecast",
                baseline_cost_eur=cost, baseline_energy_kwh=float(.25*power.sum()),
                estimated_savings_eur=delta, estimated_savings_pct=100*delta/cost if cost>1e-6 else None,
                baseline_validation=validation), power.tolist()


def compute(hp, supplied=None, zenith=None, *, room_aware=False):
    now = pd.Timestamp.now(tz="UTC")
    grid = horizon(now)
    site, models = get_site(hp), load_site(hp)
    client = APIClient(timeout=8, max_retries=1)
    try:
        midnight = grid[0].tz_convert(settings.timezone).normalize().tz_convert("UTC")
        try:
            history = power_history(client, site, midnight, now)
        except Exception:
            if supplied is None:
                raise Unavailable("Dedicated meter unavailable")
            history = None
        diagnostics = {}
        initial, starts, target, reading = feedback(client, site, models, now, supplied, history,
                                                     diagnostics=diagnostics, room_aware=room_aware)
        limits = {}
        if room_aware:
            try:
                initial, limits, diagnostics["room_control"] = room_limits(
                    hp, models[1], initial, *diagnostics.pop("sensors"), len(grid))
            except ValueError as exc:
                raise Unavailable("No usable recent room temperatures") from exc
    finally:
        client.session.close()
    price = zenith_prices(zenith, grid) if zenith is not None else prices(grid)
    outside = weather(site, grid)
    plan = schedule(models, initial, outside, price, rolling=True, starts_used=starts, target_c=target, **limits)
    summary, baseline = comparison(hp, history, grid, outside, price, plan)
    end = grid[0]+STEP
    if pd.Timestamp.now(tz="UTC") >= end:
        raise Unavailable("Quarter-hour changed during calculation. Retry.")
    alerts = ["Advisory only. OFF requires separate compressor control."]
    if room_aware:
        info = diagnostics["room_control"]
        alerts.append("Experimental room estimates use one shared heating system. Verify each occupied room.")
        if info["missing_rooms"]:
            alerts.append("Missing or stale room probes excluded. Comfort cannot be assessed in those rooms.")
        if info["conflicting_slots"]:
            alerts.append("Room comfort targets conflict. A single compressor cannot satisfy all limits.")
        if diagnostics.get("meter_state", {}).get("status") == "uncertain":
            alerts.append("Compressor state uncertain. Verify at the controller.")
    if "indoor_spread_c" in diagnostics:
        alerts.append(f"Latest Netatmo readings differ by {diagnostics['indoor_spread_c']:.1f} °C. "
                      "The building average can hide a colder room.")
    if "mass_history_gap" in diagnostics:
        gap = diagnostics["mass_history_gap"]
        alerts.append(f"Estimated building mass temperature using interpolated Netatmo history "
                      f"from {gap['start']} to {gap['end']}. Current air temperature is measured.")
    if not supplied:
        alerts.append("State and starts inferred from meter readings in "+os.environ.get("MPC_METER_TIMEZONE", settings.timezone)+".")
    if zenith is not None:
        alerts.append("Prices are ZENITH day-ahead predictions, not published HEnEx MCP.")
    if hp == 2:
        alerts.append("HP 2 uses power magnitude after the reported polarity reversal. Mixed signs and weak calibration make this experimental.")
    if summary["status"] == "unavailable":
        alerts.append("Mamba comparison unavailable. No replacement baseline used.")
    if plan["shortfall_kwh_th"] > 1e-5:
        alerts.append("Terminal reserve unreachable.")
    if plan["solver_status"]:
        alerts.append("Time-limited feasible solution.")
    return dict(heatpump_id=hp, advisory_only=True, **diagnostics, summary=summary, warnings=alerts, initial=asdict(initial),
                baseline_power_kw=baseline,
                starts_used=starts, indoor_observed_at=reading, requested_at=now.isoformat(),
                valid_until=end.isoformat(), timestamps=grid.tz_convert(settings.timezone).astype(str).tolist(),
                price_source="ZENITH" if zenith is not None else "HEnEx MCP", price_eur_per_kwh=price.tolist(), outdoor_c=outside.tolist(),
                next_action=dict(on=bool(plan["compressor_on"][0]),
                                 supply_c=plan["supply_c"][0] if plan["compressor_on"][0] else None),
                **plan)


def _last_failure(hp, fallback):
    try:
        failure = json.loads((ROOT/f"failure_{hp}.json").read_text())
        if pd.Timestamp(failure["until"]) > pd.Timestamp.now(tz="UTC"):
            return f"{fallback}. Latest worker attempt: {failure['reason']}"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return fallback


def latest(hp):
    path = ROOT/f"hp{hp}.json"
    if not path.exists():
        raise Unavailable(_last_failure(hp, "No worker result yet"))
    result = json.loads(path.read_text())
    if pd.Timestamp(result["valid_until"]) <= pd.Timestamp.now(tz="UTC"):
        raise Unavailable(_last_failure(hp, "Expired MPC result"))
    return result


def _write_cache(path, result):
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as f:
        json.dump(result, f, allow_nan=False)
    Path(f.name).replace(path)


def publish(hp):
    failure = ROOT/f"failure_{hp}.json"
    try:
        result = compute(hp)
    except Exception as exc:
        # Keep diagnostics separate from plan files used by the worker healthcheck.
        reason = str(exc) if isinstance(exc, Unavailable) else "MPC inputs or solver unavailable"
        until = pd.Timestamp.now(tz="UTC").floor("15min") + STEP
        _write_cache(failure, dict(reason=reason, until=until.isoformat()))
        raise
    _write_cache(ROOT/f"hp{hp}.json", result)
    failure.unlink(missing_ok=True)
    return result
