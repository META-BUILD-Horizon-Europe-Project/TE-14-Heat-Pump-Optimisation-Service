"""
Day-ahead heat-pump power optimiser.

Problem (N = 96 intervals of 15 min, linear grey-box thermal model):

    min_P   sum_t 0.25 * price[t] * P[t]
    s.t.    T_min <= Tin[t+1] <= T_max          comfort (all future states, incl. end of day)
            P_lo[t] <= P[t] <= P_hi[t]          what the heat pump can physically deliver
            0.25 * sum_t P[t] >= E_min          energy floor (no "free" savings by freezing the house)

Solved as in the project notebook with multi-start L-BFGS-B on a penalised objective
(now with exact analytic gradients), then cross-checked against the exact LP optimum.
The best candidate by (comfort violations, cost) wins; the LP also serves as a
guaranteed-feasible fallback if the heuristic fails, and gives an optimality gap.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog, minimize

from ..config import settings
from ..utils.logger import get_logger
from .setpoint import SetpointModel
from .thermal import advance, STEP_H, ThermalModel, ThermalParams

logger = get_logger(__name__)

N_STEPS = 96


@dataclass
class OptimizationResult:
    """Result of the direct-power optimisation (kept for API compatibility)."""

    power_schedule: np.ndarray  # kW
    setpoint_schedule: np.ndarray  # degC
    indoor_temp_trajectory: np.ndarray  # degC, N+1 values
    cost_eur: float
    energy_kwh: float
    num_cycles: int
    comfort_violations: int
    baseline_cost_eur: float
    savings_eur: float  # baseline - optimised (positive = money saved)
    savings_pct: float


@dataclass
class PowerPlan:
    """Optimiser output before conversion to setpoints."""

    power: np.ndarray
    tin: np.ndarray  # N+1
    cost_eur: float
    energy_kwh: float
    violations: int
    max_violation_c: float
    method: str
    lbfgsb_cost_eur: Optional[float] = None
    lp_cost_eur: Optional[float] = None
    optimality_gap_pct: Optional[float] = None
    energy_floor_kwh: float = 0.0
    candidates: List[Dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    hold: int = 1  # intervals each power/setpoint value is held
    unavoidable_high: Optional[np.ndarray] = None  # intervals above T_max even at minimum power


class HeatPumpOptimizer:
    """Cost-optimal, comfort-constrained power scheduling."""

    def __init__(
        self,
        thermal_params: ThermalParams,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
        n_steps: int = N_STEPS,
    ):
        self.thermal_params = thermal_params.validate()
        self.n = n_steps
        self.thermal = ThermalModel(thermal_params, n_steps)
        self.T_MIN = settings.t_comfort_min if t_min is None else float(t_min)
        self.T_MAX = settings.t_comfort_max if t_max is None else float(t_max)
        if self.T_MIN >= self.T_MAX:
            raise ValueError("Comfort band is empty: t_min must be below t_max")
        self.tol = settings.comfort_tolerance_c

    # ----------------------------------------------------------- utilities
    def simulate_temperature(self, P_schedule: np.ndarray, Tin_initial: float, Tout_forecast: np.ndarray) -> np.ndarray:
        """Indoor temperature trajectory (N+1 values, t=0..N)."""
        return self.thermal.simulate(P_schedule, Tin_initial, Tout_forecast)

    @staticmethod
    def count_cycles(P_schedule: np.ndarray, threshold: float = 0.1) -> int:
        """Number of compressor starts (off->on transitions; a schedule starting 'on' counts one)."""
        on = np.concatenate([[0], (np.asarray(P_schedule) > threshold).astype(int)])
        return int(np.sum(np.diff(on) == 1))

    def comfort_stats(self, tin: np.ndarray, unavoidable_high: Optional[np.ndarray] = None) -> Tuple[int, float]:
        """
        (# future intervals outside the band beyond tolerance, worst excursion in K).

        ``unavoidable_high`` marks intervals where the house is warmer than the band even at the
        lowest power the heat pump can deliver; a heating system cannot cure those, so they are
        excluded from the violation count.
        """
        t = np.asarray(tin)[1:]
        high = np.maximum(t - self.T_MAX, 0.0)
        if unavoidable_high is not None:
            high = np.where(unavoidable_high, 0.0, high)
        excess = np.maximum(self.T_MIN - t, 0.0) + high
        return int(np.sum(excess > self.tol)), float(excess.max()) if len(excess) else 0.0

    def unavoidable_overheating(self, p_lowest, tin0: float, tout: np.ndarray) -> np.ndarray:
        """Boolean mask of intervals above T_max even when the HP draws its minimum power."""
        tin = self.simulate_temperature(np.asarray(p_lowest, float), tin0, tout)
        return tin[1:] > self.T_MAX + self.tol

    def energy_floor(self, tin0: float, tout: np.ndarray, p_lo, p_hi, baseline_energy_kwh: float) -> float:
        """
        Minimum daily energy: max(thermal floor, frac * baseline), capped by what is deliverable.

        The thermal floor is the energy of the just-in-time (dead-beat) schedule that keeps the house at
        T_min in closed loop - heating any earlier only loses more heat, so no feasible plan uses less.
        """
        schedule = self.reference_power(tin0, tout, np.zeros(self.n), p_hi, self.T_MIN)
        thermal_floor = schedule.sum() * STEP_H
        floor = max(thermal_floor, settings.energy_floor_frac * baseline_energy_kwh)
        return float(min(floor, 0.999 * np.sum(p_hi) * STEP_H))

    # --------------------------------------------------------- reference
    def reference_power(self, tin0: float, tout: np.ndarray, p_lo, p_hi, setpoint_c: Optional[float] = None) -> np.ndarray:
        """Price-blind thermostat: lowest power that keeps Tin at ``setpoint_c`` (dead-beat control)."""
        setpoint_c = 0.5 * (self.T_MIN + self.T_MAX) if setpoint_c is None else setpoint_c
        p = self.thermal_params
        tout = np.asarray(tout, float)
        P = np.empty(self.n)
        tin = mass = tin0
        for t in range(self.n):
            coast, _ = advance(p, tin, mass, tout[t], 0.)
            need = (setpoint_c - coast) / self.thermal.G[0, 0]
            P[t] = np.clip(need, p_lo[t], p_hi[t])
            tin, mass = advance(p, tin, mass, tout[t], P[t])
        return P

    # ------------------------------------------------------------ solvers
    def _blocks(self, hold: int) -> np.ndarray:
        """Aggregation matrix B (n x m): P = B @ Q repeats each block value ``hold`` times."""
        m = int(np.ceil(self.n / hold))
        B = np.zeros((self.n, m))
        B[np.arange(self.n), np.arange(self.n) // hold] = 1.0
        return B

    def _objective(self, price_q, tfree, e_min, Gm, ones_q):
        """Penalised objective over block variables Q with exact gradient (Gm = G @ B)."""
        tmin, tmax = self.T_MIN, self.T_MAX
        lam_c, lam_e = settings.lambda_comfort, settings.lambda_energy

        def fun(Q):
            T = tfree + Gm @ Q
            low, high = np.maximum(tmin - T, 0.0), np.maximum(T - tmax, 0.0)
            deficit = max(e_min - STEP_H * ones_q @ Q, 0.0)
            J = price_q @ Q + lam_c * (low @ low + high @ high) + lam_e * deficit ** 2
            grad = price_q + Gm.T @ (2.0 * lam_c * (high - low)) - 2.0 * lam_e * deficit * STEP_H * ones_q
            return J, grad

        return fun

    def solve_lp(self, price_q, tfree, q_lo, q_hi, e_min, Gm, ones_q) -> Optional[np.ndarray]:
        """Exact optimum of the linear program (comfort softened by a huge slack penalty)."""
        n, m = Gm.shape
        big_m = 1e3
        c = np.concatenate([price_q, np.full(2 * n, big_m)])
        eye = np.eye(n)
        A = np.block([
            [-Gm, -eye, np.zeros((n, n))],
            [Gm, np.zeros((n, n)), -eye],
            [-STEP_H * ones_q[None, :], np.zeros((1, n)), np.zeros((1, n))],
        ])
        b = np.concatenate([tfree - self.T_MIN, self.T_MAX - tfree, [-e_min]])
        bounds = [(float(l), float(h)) for l, h in zip(q_lo, q_hi)] + [(0.0, None)] * (2 * n)
        res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        if res.status != 0 or res.x is None:
            return None
        return np.clip(res.x[:m], q_lo, q_hi)

    def _seeds(self, price, baseline, e_min, B, q_lo, q_hi) -> Dict[str, np.ndarray]:
        n, m = B.shape
        ones_q = B.sum(axis=0)  # slots per block
        to_blocks = lambda v: (B.T @ v) / ones_q  # noqa: E731
        rng = np.random.default_rng(settings.random_seed)
        price_b = to_blocks(np.asarray(price, float))
        order = np.argsort(price_b)
        e_base = float(np.sum(baseline) * STEP_H)
        seeds = {"baseline": to_blocks(baseline), "flat_mean": np.full(m, e_base / (n * STEP_H))}
        for frac in (0.25, 0.5):
            k = max(1, int(round(frac * m)))
            s = np.zeros(m)
            s[order[:k]] = e_min / (STEP_H * ones_q[order[:k]].sum())
            seeds[f"cheap_top{int(frac * 100)}pct"] = s
        inv = 1.0 / (price_b - np.min(price_b) + 1e-2)
        seeds["cheap_weighted"] = inv * (e_min / (STEP_H * (inv * ones_q).sum()))
        for i in range(settings.n_random_starts):
            seeds[f"random_{i}"] = to_blocks(baseline) + rng.normal(0.0, 0.05, m)
        return {k: np.clip(v, q_lo, q_hi) for k, v in seeds.items()}

    def plan(
        self,
        tin0: float,
        tout: np.ndarray,
        price: np.ndarray,
        baseline_power: np.ndarray,
        p_lo,
        p_hi,
        hold: int = 1,
    ) -> PowerPlan:
        """Cost-optimal power schedule within [p_lo, p_hi], piecewise constant over ``hold`` intervals."""
        n = self.n
        tout, price = np.asarray(tout, float)[:n], np.asarray(price, float)[:n]
        baseline_power = np.asarray(baseline_power, float)[:n]
        p_lo = np.broadcast_to(np.asarray(p_lo, float), (n,)).copy()
        p_hi = np.broadcast_to(np.asarray(p_hi, float), (n,)).copy()
        if not (np.all(np.isfinite(tout)) and np.all(np.isfinite(price))):
            raise ValueError("Price and temperature forecasts must be finite")
        if np.any(p_hi < p_lo):
            raise ValueError("Infeasible power bounds (upper < lower)")

        B = self._blocks(max(1, int(hold)))
        ones_q = B.sum(axis=0)
        Gm = self.thermal.G @ B
        # A block value must be deliverable in every slot of its block.
        q_lo = np.array([p_lo[B[:, j] > 0].max() for j in range(B.shape[1])])
        q_hi = np.array([p_hi[B[:, j] > 0].min() for j in range(B.shape[1])])
        q_lo = np.minimum(q_lo, q_hi)

        tfree = self.thermal.free_response(tin0, tout)
        unavoidable = self.unavoidable_overheating(B @ q_lo, tin0, tout)
        e_min = self.energy_floor(tin0, tout, p_lo, p_hi, float(np.sum(baseline_power) * STEP_H))
        e_min = min(e_min, 0.999 * float(STEP_H * ones_q @ q_hi))
        price_q = B.T @ (STEP_H * price)
        fun = self._objective(price_q, tfree, e_min, Gm, ones_q)

        warnings: List[str] = []
        candidates: List[Dict] = []
        pool: List[Tuple[str, np.ndarray]] = []
        seeds = self._seeds(price, np.clip(baseline_power, p_lo, p_hi), e_min, B, q_lo, q_hi)
        for name, seed in seeds.items():
            try:
                res = minimize(
                    fun, seed, jac=True, method="L-BFGS-B", bounds=list(zip(q_lo, q_hi)),
                    options={"maxiter": settings.optimizer_max_iter, "ftol": 1e-12, "gtol": 1e-9},
                )
                q = np.clip(res.x, q_lo, q_hi)
                if np.all(np.isfinite(q)):
                    pool.append((f"lbfgsb:{name}", q))
            except Exception as exc:  # a failing start must never take the service down
                warnings.append(f"L-BFGS-B start '{name}' failed: {exc}")

        score = lambda q: self._score(B @ q, tin0, tout, price, unavoidable)  # noqa: E731
        lbfgsb_best = min((score(q) for _, q in pool), key=lambda s: (s[0], s[2]), default=None)
        lp_q = None
        try:
            lp_q = self.solve_lp(price_q, tfree, q_lo, q_hi, e_min, Gm, ones_q)
        except Exception as exc:
            warnings.append(f"LP solve failed: {exc}")
        if lp_q is not None:
            pool.append(("lp", lp_q))
        if not pool:
            pool.append(("baseline_fallback", np.clip((B.T @ baseline_power) / ones_q, q_lo, q_hi)))
            warnings.append("All solvers failed; returning the clipped baseline schedule.")

        scored = []
        for name, q in pool:
            viol, worst, cost = score(q)
            candidates.append({"method": name, "cost_eur": round(cost, 6), "violations": viol,
                               "max_violation_c": round(worst, 4)})
            scored.append((viol, round(cost, 9), name, q))
        scored.sort(key=lambda s: (s[0], s[1]))
        _, _, name, best_q = scored[0]

        best = B @ best_q
        tin = self.simulate_temperature(best, tin0, tout)
        viol, worst = self.comfort_stats(tin, unavoidable)
        lp_cost = float(price_q @ lp_q) if lp_q is not None else None
        lb_cost = lbfgsb_best[2] if lbfgsb_best else None
        gap = None
        if lp_cost is not None and lb_cost is not None:
            gap = 100.0 * (lb_cost - lp_cost) / max(abs(lp_cost), 1e-9)
        if viol:
            warnings.append(f"Comfort band cannot be fully respected (worst excursion {worst:.2f} K, e.g. cold start).")
        return PowerPlan(
            power=best, tin=tin, cost_eur=float(STEP_H * price @ best), energy_kwh=float(STEP_H * best.sum()),
            violations=viol, max_violation_c=worst, method=name, lbfgsb_cost_eur=lb_cost, lp_cost_eur=lp_cost,
            optimality_gap_pct=gap, energy_floor_kwh=e_min, candidates=candidates, warnings=warnings,
            hold=max(1, int(hold)), unavoidable_high=unavoidable,
        )

    def _score(self, x, tin0, tout, price, unavoidable=None) -> Tuple[int, float, float]:
        tin = self.simulate_temperature(x, tin0, tout)
        viol, worst = self.comfort_stats(tin, unavoidable)
        return viol, worst, float(STEP_H * np.asarray(price) @ x)

    # ------------------------------------------------- backwards compatible API
    def optimize_direct_power(
        self,
        Tin_initial: float,
        Tout_forecast: np.ndarray,
        price_forecast: np.ndarray,
        baseline_power: np.ndarray,
        P_max: float,
        setpoint_model: Optional[SetpointModel] = None,
    ) -> OptimizationResult:
        """Optimise power in [0, P_max] and convert to setpoints with the physical model."""
        plan = self.plan(Tin_initial, Tout_forecast, price_forecast, baseline_power, 0.0, P_max)
        model = setpoint_model or SetpointModel.load()
        sp = model.quantise(
            model.invert(plan.power, Tout_forecast[: self.n], plan.tin[:-1], settings.supply_sp_min_c, settings.supply_sp_max_c),
            settings.supply_sp_step_c, settings.supply_sp_min_c, settings.supply_sp_max_c,
        )
        base_cost = float(STEP_H * np.asarray(price_forecast)[: self.n] @ np.asarray(baseline_power)[: self.n])
        savings = base_cost - plan.cost_eur
        return OptimizationResult(
            power_schedule=plan.power, setpoint_schedule=sp, indoor_temp_trajectory=plan.tin,
            cost_eur=plan.cost_eur, energy_kwh=plan.energy_kwh, num_cycles=self.count_cycles(plan.power),
            comfort_violations=plan.violations, baseline_cost_eur=base_cost, savings_eur=savings,
            savings_pct=(100.0 * savings / base_cost) if base_cost > 0 else 0.0,
        )
