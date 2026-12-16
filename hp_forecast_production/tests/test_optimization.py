"""Thermal model, setpoint conversion, optimiser and planner."""
import numpy as np
import pytest

from src.config import settings
from src.optimization.optimizer import HeatPumpOptimizer
from src.optimization.planner import plan_day, realise
from src.optimization.thermal import ThermalModel, ThermalModelParams


# --------------------------------------------------------------------- thermal
class TestThermalModel:
    def test_matrix_form_equals_recursion(self, thermal_params):
        rng = np.random.default_rng(1)
        P, tout = rng.uniform(0, 1.2, 96), rng.uniform(0, 12, 96)
        tin = ThermalModel(thermal_params).simulate(P, 20.5, tout)
        ref = [20.5]
        for t in range(96):
            ref.append(thermal_params.a * ref[-1] + thermal_params.b * tout[t] + thermal_params.c * P[t] + thermal_params.d)
        np.testing.assert_allclose(tin, ref, atol=1e-9)

    @pytest.mark.parametrize("bad", [dict(a=1.02), dict(a=0.0), dict(c=-0.1), dict(d=float("nan"))])
    def test_rejects_unstable_or_invalid_parameters(self, bad):
        params = dict(a=0.98, b=0.007, c=0.013, d=0.3)
        params.update(bad)
        with pytest.raises(ValueError):
            ThermalModelParams(**params).validate()


# -------------------------------------------------------------------- setpoint
class TestSetpointModel:
    def test_power_is_monotone_in_setpoint(self, setpoint_model):
        sp = np.linspace(25, 50, 60)
        for tout in (-2.0, 5.0, 12.0):
            p = setpoint_model.power(sp, np.full_like(sp, tout), np.full_like(sp, 21.0))
            assert np.all(np.diff(p) >= -1e-9)

    def test_power_has_standby_floor_and_capacity_ceiling(self, setpoint_model):
        p_lo = float(setpoint_model.power(25.0, 5.0, 21.0))
        p_hi = float(setpoint_model.power(50.0, 5.0, 21.0))
        assert p_lo >= setpoint_model.p.p_base
        assert p_hi <= setpoint_model.p.p_base + setpoint_model.capacity(5.0) + 1e-6
        assert p_hi > p_lo

    def test_inverse_round_trips_inside_reachable_range(self, setpoint_model):
        tout, tin = np.full(20, 5.0), np.full(20, 21.0)
        lo, hi = setpoint_model.power_range(tout, tin, 25.0, 50.0)
        # Stay clear of the capacity plateau where the inverse is intentionally "lowest setpoint".
        targets = np.linspace(lo[0] + 0.02, hi[0] - 0.12, 20)
        sp = setpoint_model.invert(targets, tout, tin, 25.0, 50.0)
        np.testing.assert_allclose(setpoint_model.power(sp, tout, tin), targets, atol=2e-3)
        assert np.all(np.diff(sp) >= -1e-9)

    def test_inverse_saturates_outside_reachable_range(self, setpoint_model):
        tout, tin = np.array([5.0, 5.0]), np.array([21.0, 21.0])
        sp = setpoint_model.invert(np.array([0.0, 50.0]), tout, tin, 25.0, 50.0)
        assert sp[0] == 25.0 and sp[1] == 50.0

    def test_quantise_respects_resolution_and_limits(self, setpoint_model):
        sp = setpoint_model.quantise(np.array([24.2, 31.4, 31.6, 55.0]), 1.0, 25.0, 50.0)
        np.testing.assert_array_equal(sp, [25.0, 31.0, 32.0, 50.0])

    def test_calibration_recovers_known_parameters(self, setpoint_model):
        import pandas as pd

        from src.optimization.setpoint import SetpointModel

        rng = np.random.default_rng(0)
        n = 4000
        idx = pd.date_range("2025-11-01", periods=n, freq="15min")
        df = pd.DataFrame({
            "supply_water_sp_c": rng.uniform(26, 48, n),
            "outside_temperature": rng.uniform(-2, 14, n),
            "temperature": rng.uniform(19, 23, n),
        }, index=idx)
        df["hp_power_kw"] = setpoint_model.power(
            df["supply_water_sp_c"].values, df["outside_temperature"].values, df["temperature"].values
        ) + rng.normal(0, 0.02, n)
        fitted = SetpointModel.calibrate(df)
        assert fitted.p.p_base == pytest.approx(setpoint_model.p.p_base, abs=0.03)
        assert fitted.p.metadata["train_metrics"]["r2"] > 0.95


# ------------------------------------------------------------------- optimiser
class TestOptimizer:
    def test_beats_flat_schedule_and_matches_lp(self, thermal_params, winter_day):
        _, price, tout = winter_day
        opt = HeatPumpOptimizer(thermal_params, 19.0, 23.0)
        lo, hi = np.full(96, 0.2), np.full(96, 1.5)
        flat = np.full(96, 0.9)
        plan = opt.plan(21.0, tout, price, flat, lo, hi)
        assert plan.violations == 0
        assert plan.cost_eur < 0.25 * price @ flat
        assert abs(plan.optimality_gap_pct) < 1.0  # heuristic within 1 % of the exact LP
        assert np.all(plan.power >= lo - 1e-9) and np.all(plan.power <= hi + 1e-9)

    def test_shifts_energy_to_cheap_hours_when_comfort_binds(self, thermal_params):
        # Cold day, a 6 h price spike: pre-heat towards the upper bound, then coast through the spike.
        tout = np.full(96, 0.0)
        price = np.where((np.arange(96) >= 40) & (np.arange(96) < 64), 0.50, 0.10)
        opt = HeatPumpOptimizer(thermal_params, 19.0, 23.0)
        plan = opt.plan(21.0, tout, price, np.full(96, 1.5), 0.0, 4.0)
        dear, cheap = plan.power[40:64].mean(), np.delete(plan.power, np.arange(40, 64)).mean()
        assert plan.violations == 0
        assert dear < 0.25 * cheap
        assert plan.tin[1:].min() < 19.3  # coasts down to (but not through) the lower comfort bound

    def test_hold_blocks_are_piecewise_constant(self, thermal_params, winter_day):
        _, price, tout = winter_day
        plan = HeatPumpOptimizer(thermal_params, 19.0, 23.0).plan(21.0, tout, price, np.full(96, 0.9), 0.2, 1.5, hold=4)
        blocks = plan.power.reshape(24, 4)
        assert np.allclose(blocks, blocks[:, :1])

    def test_unavoidable_overheating_is_not_counted_as_violation(self, thermal_params):
        warm = np.full(96, 24.0)  # house stays above the band even with no heating
        opt = HeatPumpOptimizer(thermal_params, 19.0, 23.0)
        plan = opt.plan(24.0, warm, np.full(96, 0.2), np.full(96, 0.5), 0.0, 1.5)
        assert plan.violations == 0
        assert plan.unavoidable_high.any()

    def test_cold_start_is_reported_not_hidden(self, thermal_params):
        opt = HeatPumpOptimizer(thermal_params, 19.0, 23.0)
        plan = opt.plan(12.0, np.full(96, -5.0), np.full(96, 0.2), np.full(96, 0.5), 0.0, 0.3)
        assert plan.violations > 0 and plan.warnings

    @pytest.mark.parametrize("bad", ["price", "tout"])
    def test_rejects_non_finite_inputs(self, thermal_params, winter_day, bad):
        _, price, tout = winter_day
        (price if bad == "price" else tout)[3] = np.nan
        with pytest.raises(ValueError):
            HeatPumpOptimizer(thermal_params).plan(21.0, tout, price, np.full(96, 0.9), 0.0, 1.5)

    def test_rejects_empty_comfort_band(self, thermal_params):
        with pytest.raises(ValueError):
            HeatPumpOptimizer(thermal_params, 23.0, 19.0)

    def test_count_cycles_counts_compressor_starts(self, thermal_params):
        P = np.zeros(96)
        P[0:24] = 1.0
        P[48:72] = 1.0
        assert HeatPumpOptimizer(thermal_params).count_cycles(P) == 2


# --------------------------------------------------------------------- planner
class TestPlanner:
    def _plan(self, winter_day, thermal_params, setpoint_model, **kw):
        index, price, tout = winter_day
        return plan_day(index, price, tout, 21.0, thermal_params, setpoint_model, **kw)

    def test_realised_schedule_is_consistent_and_valid(self, winter_day, thermal_params, setpoint_model):
        index, price, tout = winter_day
        plan = self._plan(winter_day, thermal_params, setpoint_model)
        step, lo, hi = settings.supply_sp_step_c, settings.supply_sp_min_c, settings.supply_sp_max_c

        assert len(plan.setpoint) == 96
        assert np.all((plan.setpoint >= lo) & (plan.setpoint <= hi))
        assert np.allclose(plan.setpoint / step, np.round(plan.setpoint / step))  # controller resolution
        hold = settings.setpoint_hold_intervals
        assert np.allclose(plan.setpoint.reshape(-1, hold), plan.setpoint.reshape(-1, hold)[:, :1])

        # Costs/KPIs describe the realised (setpoint-driven) power, recomputed independently.
        power, tin = realise(plan.setpoint, 21.0, tout, thermal_params, setpoint_model)
        np.testing.assert_allclose(power, plan.power)
        assert plan.kpis["forecasted_cost_eur"] == pytest.approx(0.25 * price @ power)
        assert plan.kpis["cost_saving_eur"] == pytest.approx(plan.kpis["baseline_cost_eur"] - plan.kpis["forecasted_cost_eur"])
        assert plan.kpis["comfort_violations"] == 0
        assert plan.kpis["cost_saving_eur"] >= -1e-6

    def test_power_stays_within_what_the_setpoint_can_deliver(self, winter_day, thermal_params, setpoint_model):
        _, _, tout = winter_day
        plan = self._plan(winter_day, thermal_params, setpoint_model)
        lo, hi = setpoint_model.power_range(tout, plan.tin[:-1], settings.supply_sp_min_c, settings.supply_sp_max_c)
        assert np.all(plan.power >= lo - 1e-6) and np.all(plan.power <= hi + 1e-6)
        assert plan.diagnostics["max_power_realisation_error_kw"] < 0.1

    def test_heating_curve_baseline_is_the_default_reference(self, winter_day, thermal_params, setpoint_model):
        plan = self._plan(winter_day, thermal_params, setpoint_model)
        assert plan.kpis["baseline_source"] == "heating_curve"
        assert plan.baseline_setpoint is not None

    def test_external_baseline_is_used(self, winter_day, thermal_params, setpoint_model):
        plan = self._plan(winter_day, thermal_params, setpoint_model, baseline_power=np.full(96, 1.05), baseline_source="mamba")
        assert plan.kpis["baseline_source"] == "mamba"
        assert plan.kpis["baseline_avg_kw"] == pytest.approx(1.05)

    def test_summer_is_bypassed_unless_forced(self, thermal_params, setpoint_model, winter_day):
        import pandas as pd

        _, price, tout = winter_day
        index = pd.date_range("2026-07-15", periods=96, freq="15min")
        bypassed = plan_day(index, price, tout + 20, 24.0, thermal_params, setpoint_model)
        assert bypassed.kpis["optimization_mode"].startswith("bypassed")
        assert bypassed.kpis["cost_saving_eur"] == pytest.approx(0.0)
        forced = plan_day(index, price, tout + 20, 24.0, thermal_params, setpoint_model, force_optimisation=True)
        assert forced.kpis["optimization_mode"] == "full"

    def test_rejects_wrong_horizon_and_non_finite_inputs(self, winter_day, thermal_params, setpoint_model):
        index, price, tout = winter_day
        with pytest.raises(ValueError):
            plan_day(index[:48], price[:48], tout[:48], 21.0, thermal_params, setpoint_model)
        bad = price.copy()
        bad[0] = np.inf
        with pytest.raises(ValueError):
            plan_day(index, bad, tout, 21.0, thermal_params, setpoint_model)
        with pytest.raises(ValueError):
            plan_day(index, price, tout, float("nan"), thermal_params, setpoint_model)
