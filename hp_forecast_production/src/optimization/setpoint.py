"""
Physics-based map between heat-pump supply-water setpoint and electrical power.

The controller accepts a supply-water setpoint, not a power, so the optimiser's
power schedule has to be converted. The forward model (setpoint -> power) is

    Q_emit  = K * max(T_sp - dT_hx - T_in, 0) ** n          emitter heat output [kW_th]
              (radiator/under-floor characteristic, EN 442: Q ~ dT^n)
    COP     = eta * T_sp_K / (T_sp - T_out + 2 dT_hx)       Carnot fraction with
              (clipped to [COP_min, COP_max])                heat-exchanger approach dT_hx
    P_hp    = softmin( Q_emit / COP ,  P_cap(T_out) )       compressor capacity limit,
              P_cap = c0 + c1 * max(T_ref - T_out, 0) / T_ref     (grows as it gets colder)
    P_total = P_base + P_hp                                  metered power incl. standby floor

``P_total`` is monotonically non-decreasing in ``T_sp`` for fixed (T_out, T_in), so the
inverse (power -> setpoint) is unique and found by bisection: the *lowest* setpoint that
delivers the requested power. Targets outside the reachable interval saturate at the
setpoint limits and are reported as such - a power schedule is only a valid plan if the
heat pump can actually realise it through its setpoint.

Parameters are calibrated by robust non-linear least squares on pilot measurements
(``calibrate``); ``data/models/setpoint_model.json`` stores the fit and its goodness-of-fit.
"""
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit

from ..config import settings
from ..data.registry import TRAINING_HEATPUMP_ID
from ..utils.logger import get_logger

logger = get_logger(__name__)

COP_MIN, COP_MAX = 1.5, 7.0
T_REF_CAP = 15.0  # outdoor temperature below which compressor capacity grows (degC)


@dataclass
class SetpointModelParams:
    p_base: float = 0.585  # kW  standby / non-modulating metered load
    k_emit: float = 0.071  # kW_th / K^n  emitter conductance
    n_emit: float = 1.2  # emitter exponent (EN 442: radiators 1.2-1.3, floor heating ~1.1)
    eta: float = 0.45  # Carnot fraction of an air-source heat pump
    dt_hx: float = 2.5  # K  heat-exchanger approach (supply-to-mean-water offset)
    cap0: float = 0.243  # kW_el  compressor capacity at T_out >= T_ref
    cap1: float = 0.268  # kW_el  additional capacity at T_out = 0 degC
    softmin_k: float = 25.0  # sharpness of the capacity limit (1/kW)
    hc_intercept: float = 39.0  # heating curve: supply setpoint at T_out = 0 degC (degC)
    hc_slope: float = -0.45  # heating curve slope (K per K)
    metadata: Dict = field(default_factory=dict)
    compressor: Optional[Dict] = None


class SetpointModel:
    """Forward and inverse map between supply-water setpoint (degC) and electrical power (kW)."""

    FITTED = ("p_base", "k_emit", "cap0", "cap1")

    def __init__(self, params: Optional[SetpointModelParams] = None):
        self.p = params or SetpointModelParams()

    # ------------------------------------------------------------ physics
    def cop(self, sp, tout):
        sp, tout = np.asarray(sp, float), np.asarray(tout, float)
        lift = np.maximum(sp - tout + 2.0 * self.p.dt_hx, 1.0)
        return np.clip(self.p.eta * (sp + 273.15) / lift, COP_MIN, COP_MAX)

    def emitter_heat(self, sp, tin):
        sp, tin = np.asarray(sp, float), np.asarray(tin, float)
        return self.p.k_emit * np.maximum(sp - self.p.dt_hx - tin, 0.0) ** self.p.n_emit

    def capacity(self, tout):
        tout = np.asarray(tout, float)
        return self.p.cap0 + self.p.cap1 * np.maximum(T_REF_CAP - tout, 0.0) / T_REF_CAP

    def _softmin(self, a, b):
        k = self.p.softmin_k
        m = np.minimum(a, b)  # stabilised log-sum-exp
        return m - np.log(np.exp(-k * (a - m)) + np.exp(-k * (b - m))) / k

    def hp_power(self, sp, tout, tin):
        """Electrical power drawn by the heat pump itself (kW)."""
        php = self.emitter_heat(sp, tin) / self.cop(sp, tout)
        return self._softmin(php, self.capacity(tout))

    def power(self, sp, tout, tin):
        """Total metered electrical power for supply setpoint ``sp`` (kW)."""
        active = self.p.p_base + self.hp_power(sp, tout, tin)
        if self.p.compressor is None:
            return active
        standby = self.p.compressor["standby_kw"]
        return standby + self.on_probability(sp, tout, tin) * np.maximum(active - standby, 0.)

    @staticmethod
    def compressor_features(sp, tout, tin):
        sp, tout, tin = np.broadcast_arrays(sp, tout, tin)
        return np.stack([np.ones_like(sp), (sp-35.)/10., (10.-tout)/10.,
                         21.-tin, np.maximum(5.-tout, 0.)/5.], axis=-1)

    def on_probability(self, sp, tout, tin):
        """Probability of active operation within a 15-minute interval."""
        if self.p.compressor is None:
            raise ValueError("No compressor model fitted")
        features = self.compressor_features(sp, tout, tin)
        return expit(features @ np.asarray(self.p.compressor["coefficients"]))

    def power_range(self, tout, tin, sp_min: float, sp_max: float) -> Tuple[np.ndarray, np.ndarray]:
        """Reachable metered power interval [P(sp_min), P(sp_max)] per time step."""
        tout = np.asarray(tout, float)
        tin = np.broadcast_to(np.asarray(tin, float), tout.shape)
        return self.power(np.full(tout.shape, sp_min), tout, tin), self.power(np.full(tout.shape, sp_max), tout, tin)

    # ----------------------------------------------------------- inversion
    def invert(self, p_target, tout, tin, sp_min: float, sp_max: float, iters: int = 60) -> np.ndarray:
        """Lowest setpoint in [sp_min, sp_max] whose power reaches ``p_target`` (vectorised bisection)."""
        p_target = np.asarray(p_target, float)
        tout = np.broadcast_to(np.asarray(tout, float), p_target.shape)
        tin = np.broadcast_to(np.asarray(tin, float), p_target.shape)
        lo = np.full(p_target.shape, float(sp_min))
        hi = np.full(p_target.shape, float(sp_max))
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            reached = self.power(mid, tout, tin) >= p_target
            hi = np.where(reached, mid, hi)
            lo = np.where(reached, lo, mid)
        sp = hi
        sp = np.where(self.power(np.full(sp.shape, float(sp_min)), tout, tin) >= p_target, float(sp_min), sp)
        return np.clip(sp, sp_min, sp_max)

    def heating_curve(self, tout, sp_min: Optional[float] = None, sp_max: Optional[float] = None):
        """Weather-compensated supply setpoint used by the existing controller (the 'no-DR' baseline)."""
        sp = self.p.hc_intercept + self.p.hc_slope * np.asarray(tout, float)
        return np.clip(sp, sp_min if sp_min is not None else settings.supply_sp_min_c,
                       sp_max if sp_max is not None else settings.supply_sp_max_c)

    @staticmethod
    def quantise(sp, step: float, sp_min: float, sp_max: float) -> np.ndarray:
        """Round to the controller resolution and clip to its limits."""
        return np.clip(np.round(np.asarray(sp, float) / step) * step, sp_min, sp_max)

    # --------------------------------------------------------- calibration
    @classmethod
    def calibrate(
        cls,
        data: pd.DataFrame,
        test_from: Optional[str] = None,
        base: Optional[SetpointModelParams] = None,
    ) -> "SetpointModel":
        """
        Fit (p_base, k_emit, cap0, cap1) and the heating curve from measurements.

        ``data`` needs columns ``hp_power_kw``, ``supply_water_sp_c``, ``outside_temperature``,
        ``temperature`` (indoor) and a DatetimeIndex. Only heating-season rows with the
        heat pump drawing power are used. If ``test_from`` is given, rows from that date
        on are held out and reported as out-of-sample metrics.
        """
        cols = ["hp_power_kw", "supply_water_sp_c", "outside_temperature", "temperature"]
        df = data[cols].dropna()
        df = df[df.index.month.isin([10, 11, 12, 1, 2, 3, 4]) & (df["hp_power_kw"] > 0.3)]
        if len(df) < 500:
            raise ValueError(f"Only {len(df)} usable heating-season rows; need at least 500 to calibrate")
        test = df[df.index >= pd.Timestamp(test_from)] if test_from else df.iloc[0:0]
        train = df.drop(test.index) if len(test) else df

        model = cls(SetpointModelParams(**{**asdict(base or SetpointModelParams()), "metadata": {}}))

        def predict(theta, d):
            m = cls(SetpointModelParams(**{**asdict(model.p), **dict(zip(cls.FITTED, theta))}))
            return m.power(d["supply_water_sp_c"].values, d["outside_temperature"].values, d["temperature"].values)

        def residual(theta):
            return predict(theta, train) - train["hp_power_kw"].values

        x0 = [getattr(model.p, k) for k in cls.FITTED]
        fit = least_squares(
            residual, x0, bounds=([0.2, 1e-3, 0.05, 0.0], [1.0, 2.0, 2.5, 2.5]),
            loss="soft_l1", f_scale=0.2,
        )
        for name, value in zip(cls.FITTED, fit.x):
            setattr(model.p, name, float(value))

        # Heating curve: the controller's own weather compensation (setpoint vs outdoor temperature).
        slope, intercept = np.polyfit(train["outside_temperature"].values, train["supply_water_sp_c"].values, 1)
        model.p.hc_slope, model.p.hc_intercept = float(slope), float(intercept)

        def metrics(d):
            if not len(d):
                return None
            y, yhat = d["hp_power_kw"].values, model.power(
                d["supply_water_sp_c"].values, d["outside_temperature"].values, d["temperature"].values)
            ss = float(((y - y.mean()) ** 2).sum())
            return {
                "n": int(len(d)),
                "r2": float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else None,
                "mae_kw": float(np.abs(y - yhat).mean()),
                "rmse_kw": float(np.sqrt(((y - yhat) ** 2).mean())),
            }

        model.p.metadata = {
            "calibrated_at": datetime.now().isoformat(timespec="seconds"),
            "train_period": [str(train.index.min()), str(train.index.max())],
            "test_period": [str(test.index.min()), str(test.index.max())] if len(test) else None,
            "train_metrics": metrics(train),
            "test_metrics": metrics(test),
            "note": "Fitted on heating-season rows (Oct-Apr) with HP power > 0.3 kW.",
        }
        return model

    # ---------------------------------------------------------- persistence
    @staticmethod
    def path_for(heatpump_id: int) -> Path:
        """Per-heat-pump calibration file (HP 3, the training building, lives in setpoint_model.json)."""
        return settings.setpoint_model_path.with_name(f"setpoint_model_hp{heatpump_id}.json")

    @classmethod
    def load_for(cls, heatpump_id: int):
        """(model, own_calibration): the heat pump's own fit, else the default (HP 3) fit flagged as borrowed."""
        own = cls.path_for(heatpump_id)
        if own.exists():
            return cls.load(own), True
        return cls.load(), heatpump_id == TRAINING_HEATPUMP_ID

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self.p), indent=2))

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "SetpointModel":
        """Load calibrated parameters; fall back to the built-in defaults (flagged in metadata)."""
        path = Path(path) if path else settings.setpoint_model_path
        try:
            if path.exists():
                raw = json.loads(path.read_text())
                known = {k: v for k, v in raw.items() if k in SetpointModelParams.__dataclass_fields__}
                return cls(SetpointModelParams(**known))
        except Exception as exc:
            logger.warning("setpoint_model_unreadable", path=str(path), error=str(exc))
        model = cls()
        model.p.metadata = {"note": "built-in default parameters (no calibration file found)"}
        return model
