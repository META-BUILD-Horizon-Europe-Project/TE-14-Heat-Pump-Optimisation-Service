"""Read-only room and meter estimates for rolling advisory dispatch."""

from dataclasses import replace
import numpy as np
import pandas as pd

from ..config import settings

# P80 absolute two-hour change errors, October-November 2026. scripts.heat_evidence.
BASE_MARGIN = {2: 0.18628, 3: 0.50278, 4: 0.32308}


def meter_state(electrical, series, midnight):
    """Hysteresis for state plus a separate strict inactive indicator."""
    if len(series) < 2 or not np.isfinite(series).all() or (series < 0).any():
        raise ValueError("Incomplete meter history")
    low = (electrical.idle + electrical.threshold) / 2
    high = electrical.threshold
    active = bool(series.iloc[0] > high)
    elapsed = starts = low_run = 0
    for ts, power in series.items():
        low_run = low_run + 1 if power <= low else 0
        old = active
        if power > high:
            active = True
        elif low_run >= 2:
            active = False
        elapsed = elapsed + 1 if old == active else 1
        starts += int(ts >= midnight and active and not old)
    status = "inactive" if low_run >= 2 else ("active" if series.iloc[-1] > high else "uncertain")
    return (
        active,
        elapsed,
        starts,
        dict(
            status=status, low_kw=low, high_kw=high, consecutive_low_slots=low_run, source="Shelly inference"
        ),
    )


def room_limits(hp, thermal, state, readings, ages, slots):
    """Constrain both temperature extremes. The common mass has no initial room offset."""
    readings = np.asarray(readings, dtype=float)
    ages = np.asarray(ages, dtype=float)
    if readings.shape != ages.shape or readings.ndim != 1:
        raise ValueError("Invalid sensor vector")
    mask = (ages >= 0) & (ages <= 90) & (readings >= 5) & (readings <= 40)
    if not mask.any():
        raise ValueError("No current room observation")
    rooms = readings[mask]
    current = float(rooms.mean())
    age = float(ages[mask].max())
    a, _ = thermal.matrices()
    offset = np.array([1.0, 0.0])
    response = np.empty(slots)
    for i in range(slots):
        offset = a @ offset
        response[i] = offset[0]
    low = (rooms.min() - current) * response
    high = (rooms.max() - current) * response
    # Bounded uncertainty allowance, increasing with forecast lead and reading age.
    margin = np.clip(BASE_MARGIN[hp] * np.sqrt((np.arange(1, slots + 1) * 15 + age) / 120), 0.1, 0.85)
    lower = settings.t_comfort_min + margin - low
    upper = settings.t_comfort_max - margin - high
    report = dict(
        room_count=len(rooms),
        sensor_count=len(readings),
        temperatures_c=rooms.tolist(),
        ages_minutes=ages[mask].tolist(),
        missing_rooms=int((~mask).sum()),
        margin_c=float(margin[0]),
        margins_c=margin.tolist(),
        cold_offsets_c=low.tolist(),
        hot_offsets_c=high.tolist(),
        conflicting_slots=int((lower > upper).sum()),
    )
    return replace(state, air=current), dict(comfort_limits=(lower, upper)), report
