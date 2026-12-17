"""Translate the cached MPC advice into Daikin commands through the pilot gateway API.

Dry-run by default. Commands are only sent when ACTUATOR_MODE=live AND the caller does not ask for a dry run.
Only changes are sent (the Daikin cloud is rate limited) and every sent command is read back and verified.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import fcntl
import math
import json
import logging
import os

import pandas as pd
import requests

from . import mpc
from .config import settings
from .data.api_client import APIClient

log = logging.getLogger("actuator")
MODES = ("off", "dry_run", "live")
HEATING = "heating"
BACKOFF = timedelta(minutes=5)


def mode():
    value = os.environ.get("ACTUATOR_MODE", "off").strip().lower()
    return value if value in MODES else "off"


def budget():
    return int(os.environ.get("ACTUATOR_MAX_CALLS_PER_DAY", "120"))


def allow_experimental():
    return os.environ.get("ACTUATOR_ALLOW_EXPERIMENTAL", "false").strip().lower() == "true"


def _path(hp):
    return mpc.ROOT/f"actuator_hp{hp}.json"


def load_state(hp, key):
    try:
        return json.loads(_path(hp).read_text()).get(key)
    except FileNotFoundError:
        return None


def save_state(hp, key, state):
    mpc.ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        data = json.loads(_path(hp).read_text())
    except FileNotFoundError:
        data = {}
    data[key] = state
    tmp = _path(hp).with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(_path(hp))


def audit(entry):
    mpc.ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(mpc.ROOT/"actuator_log.jsonl", "a") as f:
        f.write(json.dumps(entry)+"\n")


def mask(gw):
    return "…"+gw[-6:] if len(gw) > 6 else "…"


def gateway(hp, client):
    """Daikin gateway id: ACTUATOR_GATEWAYS JSON override, else the pilot database model_id of that heat pump."""
    configured = os.environ.get("ACTUATOR_GATEWAYS")
    if configured:
        found = json.loads(configured).get(str(hp))
        if found:
            return str(found)
    rows = client.get_json("/devices/heatpump/data/").get("heatpump_devices", [])
    for row in rows:
        if row.get("id") == hp and row.get("model_id"):
            return str(row["model_id"])  # Only this field is used. The row also holds credentials.
    raise LookupError(f"No gateway id for heat pump {hp}")


def decide(advice, last):
    """Commands that move the unit from ``last`` to ``advice``. Changes only. Setpoint before ON."""
    on, supply = bool(advice["on"]), advice["supply_c"]
    last = last or {}
    calls = []
    if on:
        if supply is not None and (last.get("on") is not True or last.get("supply_c") != supply):
            calls.append(("temperature", f"/temp/{supply:g}/mode/{HEATING}"))
        if last.get("on") is not True:
            calls.append(("status", "/status/on"))
    elif last.get("on") is not False:
        calls.append(("status", "/status/off"))
    return calls


def usable(plan, hp):
    """Reason the advice must not be applied, or None."""
    if not plan:
        return "no plan"
    if "room_control" in plan:
        return "experimental room advice only"
    if plan.get("mass_history_gap"):
        return "interpolated indoor history: manual advice only"
    action = plan.get("next_action")
    if plan.get("heatpump_id") != hp or not isinstance(action, dict) or type(action.get("on")) is not bool:
        return "invalid plan"
    value = action.get("supply_c")
    if "supply_c" not in action or (not action["on"] and value is not None):
        return "invalid plan"
    if action["on"] and (type(value) not in (int, float) or
                         not settings.supply_sp_min_c <= value <= settings.supply_sp_max_c):
        return "invalid plan"
    expiry = pd.Timestamp(plan["valid_until"])
    if pd.isna(expiry) or expiry.tz is None or expiry <= pd.Timestamp.now(tz="UTC"):
        return "plan expired"
    if (hp == 2 or plan.get("summary", {}).get("status") == "experimental") and not allow_experimental():
        return "experimental model: set ACTUATOR_ALLOW_EXPERIMENTAL=true to actuate"
    return None


def verify(client, gw, expected):
    """Read the unit back through the pilot API. True only if on/off state and setpoint match."""
    state = client.get_json(f"/gateway/{gw}/setup/status/")
    if not isinstance(state, dict) or state.get("status") != ("on" if expected["on"] else "off"):
        return False
    wanted = expected.get("supply_c")
    if wanted is None:
        return True
    try:
        actual = float(state.get("leavingWaterTemperature"))
    except (ValueError, TypeError, OverflowError):
        return False
    return math.isfinite(actual) and abs(actual-wanted) <= 0.5


def run(hp, dry_run=True, client=None):
    """Serialize worker and API attempts, including readback and state updates."""
    mpc.ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _path(hp).with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run(hp, dry_run, client)


def _run(hp, dry_run, client):
    live = mode() == "live" and not dry_run
    key = "live" if live else "dry_run"
    now = datetime.now(timezone.utc)
    last = load_state(hp, key) or {}
    report = dict(heatpump_id=hp, mode=key, at=now.isoformat(), decision="noop", reason=None, calls=[], verified=None)
    try:
        plan = mpc.latest(hp)
        reason = usable(plan, hp)
    except (mpc.Unavailable, ValueError, OSError, TypeError, LookupError, AttributeError):
        reason = "no usable plan"
    if live and last.get("retry_after") and pd.Timestamp(last["retry_after"]) > pd.Timestamp(now):
        report["reason"] = "backing off after a failed or unverified command"
        return report
    if reason:
        report["reason"] = reason
        if (last.get("on") is False or last.get("pending_off")) and (hp != 2 or allow_experimental()):
            # Never leave the unit off without a valid plan: hand control back by switching it on.
            advice, report["decision"] = dict(on=True, supply_c=None), "failsafe"
        else:
            audit(report)
            return report
    else:
        advice, report["decision"] = plan["next_action"], "send"
    calls = decide(advice, last)
    day = pd.Timestamp(now).tz_convert(settings.timezone).date().isoformat()
    used = last.get("calls", 0) if last.get("day") == day else 0
    if not calls:
        report["decision"] = "noop" if report["decision"] == "send" else report["decision"]
        report["reason"] = report["reason"] or "unit already in the advised state"
        audit(report)
        return report
    # Leave room to restore ON and verify it after an OFF interval.
    reserve = 0 if advice["on"] else 2
    if live and used+len(calls)+1+reserve > budget():
        report.update(decision="blocked", reason=f"daily call budget {budget()} would be exceeded")
        audit(report)
        return report

    client = client or APIClient(timeout=15, max_retries=0)
    try:
        gw = gateway(hp, client)
        report["gateway"] = mask(gw)
        def checkpoint():
            # A timeout or process exit may occur after the gateway acts.
            nonlocal used, last
            used += 1
            last = dict(day=day, calls=used, pending_off=not advice["on"] or
                        last.get("on") is False or last.get("pending_off", False),
                        retry_after=(datetime.now(timezone.utc)+BACKOFF).isoformat())
            save_state(hp, key, last)

        for name, suffix in calls:
            entry = dict(command=name, request=f"POST /gateway/{mask(gw)}{suffix}", sent=False)
            report["calls"].append(entry)
            if live:
                if report["decision"] == "send" and usable(plan, hp):
                    raise ValueError("Expired advice")
                checkpoint()
                response = client.session.post(f"{client.base_url}/gateway/{gw}{suffix}", auth=client.auth,
                                               timeout=client.timeout, allow_redirects=False)
                entry.update(http_status=response.status_code)
                response.raise_for_status()
                if not 200 <= response.status_code < 300:
                    raise ValueError("Unexpected gateway status")
                entry.update(sent=True)
        if live:
            checkpoint()
            report["verified"] = verify(client, gw, advice)
            if not report["verified"]:
                report.update(decision="unverified", reason="the unit did not report the commanded state; will retry")
    except (requests.RequestException, LookupError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
        report.update(decision="error", reason=f"Gateway failure ({type(exc).__name__})")
        log.error("HP %d actuation failed: %s", hp, type(exc).__name__)
        if live:
            save_state(hp, key, dict(last, day=day, calls=used, retry_after=(now+BACKOFF).isoformat()))
        audit(report)
        return report
    retry = {}
    if report["verified"] is not False:
        last = dict(on=bool(advice["on"]),
                    supply_c=advice["supply_c"] if advice["supply_c"] is not None else last.get("supply_c"),
                    at=now.isoformat())
    else:
        retry = dict(retry_after=(now+BACKOFF).isoformat())
    save_state(hp, key, dict(last, day=day, calls=used) | retry)
    audit(report)
    return report


def status(hp):
    return dict(heatpump_id=hp, configured_mode=mode(), max_calls_per_day=budget(),
                allow_experimental=allow_experimental(), last_dry_run=load_state(hp, "dry_run"),
                last_live=load_state(hp, "live"))


def run_all():
    """Called by the worker after each planning pass. Does nothing unless ACTUATOR_MODE is dry_run or live."""
    if mode() == "off":
        return
    for hp in (2, 3, 4):
        try:
            result = run(hp, dry_run=False)
            if result["decision"] not in ("noop",):
                log.info("HP %d actuator %s (%s): %s", hp, result["decision"], result["mode"], result["reason"])
        except Exception as exc:
            log.error("HP %d actuator failed: %s", hp, type(exc).__name__)
