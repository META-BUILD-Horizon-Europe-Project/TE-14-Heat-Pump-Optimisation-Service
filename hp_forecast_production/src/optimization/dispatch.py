"""Experimental compressor commands. A water setpoint alone cannot force an OFF state."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.special import expit
from scipy.sparse import csr_matrix

from ..config import settings
from .rc2 import RC2Params
from .setpoint import SetpointModel

STEP = .25
MODEL_FILE = Path(__file__).resolve().parents[2] / "data/calibration/dispatch.json"


@dataclass(frozen=True)
class Electrical:
    idle: float  # mean auxiliary + standby consumption below the activity threshold
    threshold: float
    ceiling: float
    on_coeff: list
    duty_coeff: list
    curve: list

    def supply(self, weather):
        hold = settings.setpoint_hold_intervals
        weather = np.asarray(weather)
        means = np.add.reduceat(weather, np.arange(0, len(weather), hold))
        counts = np.minimum(hold, len(weather)-np.arange(0, len(weather), hold))
        raw = self.curve[0] + self.curve[1]*means/counts
        return np.repeat(SetpointModel.quantise(raw, settings.supply_sp_step_c,
                         settings.supply_sp_min_c, settings.supply_sp_max_c), counts)

    @staticmethod
    def features(sp, weather):
        sp, weather = np.broadcast_arrays(sp, weather)
        return np.stack([np.ones_like(sp), (sp-35.)/10., (10.-weather)/10.], axis=-1)

    def active(self, sp, weather):
        return np.clip(self.features(sp, weather) @ self.on_coeff, self.threshold, self.ceiling)

    def expected(self, sp, weather, air):
        # Unobserved thermostat cycling under setpoint-only control.
        x = SetpointModel.compressor_features(sp, weather, air)
        duty = expit(x @ self.duty_coeff)
        return self.idle + duty*(self.active(sp, weather)-self.idle)


@dataclass(frozen=True)
class State:
    air: float
    mass: float
    on: bool
    elapsed: int  # consecutive 15-minute slots in the current state


def load_site(hp, path=MODEL_FILE):
    data = Path(path)
    entry = json.loads(data.read_text())[str(hp)]
    return Electrical(**entry["electrical"]), RC2Params(**entry["thermal"]).validate()


def simulate(site, initial, outdoor, supply, commands=None):
    """Use only incremental compressor draw for space heat. Bill all electricity."""
    el, thermal = site
    a, b = thermal.matrices()
    state = np.empty((len(outdoor)+1, 2))
    state[0] = initial.air, initial.mass
    power = np.empty(len(outdoor))
    if commands is not None:
        power[:] = np.where(commands, el.active(supply, outdoor), el.idle)
    for i, t in enumerate(outdoor):
        if commands is None:
            power[i] = el.expected(supply[i], t, state[i, 0])
        state[i+1] = a @ state[i] + b @ [t, power[i]-el.idle, 1.]
    return power, state


def carry(initial, commands, last):
    on, elapsed = initial.on, initial.elapsed
    for bit in commands:
        elapsed = elapsed+1 if bit == on else 1
        on = bool(bit)
    return State(float(last[0]), float(last[1]), on, elapsed)


def schedule(site, initial, outdoor, price, reserve=True, *, starts_used=0, target_c=None, rolling=False, comfort_limits=None):
    """MILP with block commands, per-slot air constraints and a terminal stored-heat floor."""
    el, thermal = site
    weather, prices = np.asarray(outdoor, float), np.asarray(price, float)
    slots = weather.size
    if (weather.shape != (slots,) or prices.shape != (slots,) or not np.isfinite([weather, prices]).all()
            or not (1 <= slots <= 100 if rolling else slots == 96)):
        raise ValueError("Invalid dispatch horizon or non-finite inputs")
    if not 0 <= starts_used <= settings.max_cycles_per_day:
        raise ValueError("Invalid daily start count")
    budget = settings.max_cycles_per_day - starts_used
    if initial.elapsed < 1 or not np.isfinite([initial.air, initial.mass]).all():
        raise ValueError("Invalid initial state")
    hold = 1 if rolling else settings.setpoint_hold_intervals
    block = np.arange(slots)//hold
    n = int(block[-1]+1)
    supply = el.supply(weather)
    heat = el.active(supply, weather) - el.idle
    gain = heat[:, None]*np.eye(n)[block]
    # Propagate the affine air/fabric response to each binary decision.
    a, b = thermal.matrices()
    free = np.array([initial.air, initial.mass])
    effect = np.zeros((2, n))
    base, response = np.empty(slots), np.empty((slots,n))
    for k in range(slots):
        free = a @ free + b @ [weather[k], 0., 1.]
        effect = a @ effect + b[:, 1, None]*gain[k]
        base[k], response[k] = free[0], effect[0]

    # Variables are command, start, per-slot comfort slacks and one reserve shortfall.
    size = 2*n+slots+1
    cost = np.zeros(size)
    cost[:n] = STEP * (prices @ gain)
    cost[n:2*n] = 1e-6
    cost[2*n:-1] = 100.*STEP
    cost[-1] = 0.  # Shortfall is bounded by the physically unavoidable deficit.
    lower = np.zeros(size)
    upper = np.full(size, np.inf)
    upper[:2*n] = 1
    integrality = np.zeros(size)
    integrality[:n] = 1
    rows, rhs = [], []

    def limit(row, cap):
        rows.append(row)
        rhs.append(cap)

    unit = np.eye(size)
    ones = unit[:n]
    starts = unit[n:2*n]
    minimum = {True: settings.min_on_time, False: settings.min_off_time}
    remaining = max(0, minimum[initial.on]-initial.elapsed)
    fixed = min(n, (remaining+hold-1)//hold)
    lower[:fixed] = upper[:fixed] = int(initial.on)
    for k in range(n):
        prev = ones[k-1] if k else np.zeros(size)
        prior = 0 if k else int(initial.on)
        # Exact start indicator once commands are integral.
        limit(ones[k]-prev-starts[k], prior)
        limit(starts[k]-ones[k], 0)
        limit(starts[k]+prev, 1-prior)
        for j in range(k+1, min(n, k+(minimum[True]+hold-1)//hold)):
            limit(starts[k]-ones[j], 0)
        for j in range(k+1, min(n, k+(minimum[False]+hold-1)//hold)):
            limit(prev-ones[k]+ones[j], 1-prior)
    limit(starts.sum(axis=0), budget)
    low, high = (np.full(slots, settings.t_comfort_min), np.full(slots, settings.t_comfort_max))
    if comfort_limits is not None:
        low, high = map(np.asarray, comfort_limits)
        if low.shape != (slots,) or high.shape != (slots,) or not np.isfinite([low,high]).all():
            raise ValueError("Invalid room constraints")
    # Shared slack minimises the worst excess when a single pump cannot satisfy both rooms.
    for k, row in enumerate(response):
        coeff = np.zeros(size)
        coeff[:n] = row
        slack = unit[2*n+k]
        limit(coeff-slack, high[k]-base[k])
        limit(-coeff-slack, base[k]-low[k])

    capacity = np.array([thermal.c_air, thermal.c_mass])
    midpoint = (settings.t_comfort_min+settings.t_comfort_max)/2
    target = float(np.clip(capacity @ [initial.air, initial.mass],
                           settings.t_comfort_min*capacity.sum(), midpoint*capacity.sum()))
    if target_c is not None:
        if not settings.t_comfort_min <= target_c <= midpoint:
            raise ValueError("Invalid terminal temperature target")
        target = target_c*capacity.sum()
    if not budget and not initial.on:
        upper[:n] = 0
    if reserve:
        # Positive thermal impulse response. Staying ON after any remaining
        # minimum OFF time reaches the highest possible terminal energy.
        max_energy = float(capacity @ (free + effect @ upper[:n]))
        upper[-1] = max(0., target-max_energy)
        row = np.zeros(size)
        row[:n] = -capacity @ effect
        row[-1] = -1
        limit(row, float(capacity @ free)-target)
    result = milp(cost, integrality=integrality, bounds=Bounds(lower, upper),
                  constraints=LinearConstraint(csr_matrix(rows), -np.inf, rhs),
                  options={"time_limit": 3., "mip_rel_gap": .001})
    if result.x is None or result.status not in (0, 1):
        raise RuntimeError(f"No feasible compressor schedule: {result.message}")
    commands = np.rint(result.x[:n]).astype(int)[block]
    power, states = simulate(site, initial, weather, supply, commands)
    end = carry(initial, commands, states[-1])
    starts_count = int(np.sum(np.diff(np.r_[int(initial.on), commands]) == 1))
    if reserve and target-capacity @ states[-1] > upper[-1]+1e-5:
        raise RuntimeError("Terminal reserve check failed")
    if starts_count > budget:
        raise RuntimeError("Compressor start limit exceeded")
    return dict(compressor_on=commands.tolist(), supply_c=supply.tolist(),
                power_kw=power.tolist(), air_c=states[1:, 0].tolist(), mass_c=states[1:, 1].tolist(),
                end_state=asdict(end), starts=starts_count, cost_eur=float(STEP*prices @ power),
                reserve_enabled=reserve, target_mean_c=target/float(capacity.sum()),
                shortfall_kwh_th=max(0., float(target-capacity @ states[-1])),
                solver_status=int(result.status), mip_gap=float(result.mip_gap),
                energy_kwh=float(STEP*power.sum()),
                cold_hours=float(STEP*np.sum(states[1:, 0] < settings.t_comfort_min-settings.comfort_tolerance_c)),
                hot_hours=float(STEP*np.sum(states[1:, 0] > settings.t_comfort_max+settings.comfort_tolerance_c)))
