"""
Grey-box indoor thermal model:  Tin[t+1] = a*Tin[t] + b*Tout[t] + c*P[t] + d   (15-min steps).

Because the model is linear in the inputs, the whole trajectory is
``Tin[1:] = T_free + G @ P`` with a lower-triangular response matrix ``G``.
That makes simulation a single mat-vec and gives exact optimiser gradients.
"""
import json
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .rc2 import RC2Params, responses
from ..config import settings
from ..data.registry import TRAINING_HEATPUMP_ID
from ..utils.logger import get_logger

logger = get_logger(__name__)

STEP_H = 0.25  # hours per control interval


@dataclass(frozen=True)
class ThermalModelParams:
    """Grey-box parameters (a: persistence, b: outdoor coupling, c: heating gain, d: bias)."""

    a: float
    b: float
    c: float
    d: float

    def validate(self) -> "ThermalModelParams":
        vals = np.array([self.a, self.b, self.c, self.d], dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError("Thermal parameters must be finite")
        if not 0.0 < self.a < 1.0:
            raise ValueError(f"Thermal persistence a={self.a} must lie in (0, 1) for a stable model")
        if self.c <= 0.0:
            raise ValueError(f"Heating gain c={self.c} must be positive")
        return self

    @classmethod
    def default(cls) -> "ThermalModelParams":
        return cls(settings.thermal_a, settings.thermal_b, settings.thermal_c, settings.thermal_d).validate()


ThermalParams = Union[ThermalModelParams, RC2Params]


@lru_cache(maxsize=32)
def _response_matrix(a: float, c: float, n: int) -> np.ndarray:
    """G[t, k] = c * a**(t-k) for k <= t: effect of P[k] on Tin[t+1]."""
    idx = np.arange(n)
    lag = idx[:, None] - idx[None, :]
    return np.where(lag >= 0, c * np.power(a, np.maximum(lag, 0)), 0.0)


@lru_cache(maxsize=32)
def _decay_matrix(a: float, n: int) -> np.ndarray:
    idx = np.arange(n)
    lag = idx[:, None] - idx[None, :]
    return np.where(lag >= 0, np.power(a, np.maximum(lag, 0)), 0.0)


class ThermalModel:
    """Fast simulation of the grey-box model for a fixed horizon."""

    def __init__(self, params: ThermalParams, horizon: int = 96):
        self.params = params.validate()
        self.n = horizon
        if isinstance(params, RC2Params):
            self._initial, self._weather, self.G, self._offset = responses(params, horizon)
            return
        self.G = _response_matrix(params.a, params.c, horizon)
        self._decay = _decay_matrix(params.a, horizon)

    def free_response(self, tin0: float, tout: np.ndarray) -> np.ndarray:
        """Tin[1..n] when P = 0 (a heat-free coast-down from ``tin0``)."""
        p = self.params
        if isinstance(p, RC2Params):
            return self._initial*tin0 + self._weather @ np.asarray(tout)[:self.n] + self._offset.sum(axis=1)
        u = p.b * np.asarray(tout, dtype=float)[: self.n] + p.d
        powers = np.power(p.a, np.arange(1, self.n + 1))
        return powers * tin0 + self._decay @ u

    def simulate(self, power: np.ndarray, tin0: float, tout: np.ndarray) -> np.ndarray:
        """Return Tin[0..n] (n+1 values) for the power schedule."""
        power = np.asarray(power, dtype=float)
        tin = np.empty(self.n + 1)
        tin[0] = tin0
        tin[1:] = self.free_response(tin0, tout) + self.G @ power
        return tin


def load_thermal_params(heatpump_id: Optional[int] = None, path: Optional[Path] = None) -> ThermalParams:
    """Per-heat-pump parameters from ``thermal_params.json`` if present, else the notebook defaults."""
    path = Path(path) if path else settings.thermal_params_path
    try:
        if path.exists():
            data = json.loads(path.read_text())
            entry = data.get(str(heatpump_id)) or data.get("default")
            if entry:
                if entry.get("model") == "2R2C":
                    return RC2Params(**entry["parameters"]).validate()
                return ThermalModelParams(**{k: float(entry[k]) for k in ("a", "b", "c", "d")}).validate()
    except Exception as exc:
        logger.warning("thermal_params_unreadable", path=str(path), error=str(exc))
    return ThermalModelParams.default()


def has_own_thermal_params(heatpump_id: int) -> bool:
    """True if the heat pump has its own thermal parameters (HP 3 owns the notebook defaults)."""
    if int(heatpump_id) == TRAINING_HEATPUMP_ID:
        return True
    try:
        path = settings.thermal_params_path
        return path.exists() and str(heatpump_id) in json.loads(path.read_text())
    except Exception:
        return False


def thermal_params_dict(p: ThermalParams) -> dict:
    return {"model": "2R2C", "parameters": asdict(p)} if isinstance(p, RC2Params) else asdict(p)


def advance(params, air, mass, outdoor, power):
    """Advance the planner state for either thermal model."""
    if isinstance(params, RC2Params):
        a, b = params.matrices()
        return a @ [air, mass] + b @ [outdoor, power, 1.]
    return params.a*air + params.b*outdoor + params.c*power + params.d, mass
