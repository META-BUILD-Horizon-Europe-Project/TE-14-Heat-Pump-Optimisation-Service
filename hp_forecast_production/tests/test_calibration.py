"""Per-heat-pump calibration: model selection and the data-quality gates."""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import settings
from src.optimization.setpoint import SetpointModel, SetpointModelParams
from src.optimization.thermal import has_own_thermal_params

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
calibrate_models = importlib.import_module("calibrate_models")


def _frame(power, sp=36.0, months=(12, 1, 2), n=2000):
    idx = pd.date_range("2025-12-01", periods=n, freq="15min")
    return pd.DataFrame({"hp_power_kw": power, "supply_water_sp_c": sp, "temperature": 21.0, "outside_temperature": 5.0}, index=idx)


class TestSetpointModelSelection:
    def test_default_fit_is_borrowed_for_other_heat_pumps(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings, "setpoint_model_path", tmp_path / "setpoint_model.json")
        _, own3 = SetpointModel.load_for(3)
        _, own2 = SetpointModel.load_for(2)
        assert own3 is True and own2 is False

    def test_own_fit_is_preferred_when_present(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings, "setpoint_model_path", tmp_path / "setpoint_model.json")
        SetpointModel(SetpointModelParams(p_base=0.31)).save(SetpointModel.path_for(2))
        model, own = SetpointModel.load_for(2)
        assert own is True and model.p.p_base == pytest.approx(0.31)

    def test_thermal_ownership(self, tmp_path, monkeypatch):
        monkeypatch.setattr(settings, "thermal_params_path", tmp_path / "thermal_params.json")
        assert has_own_thermal_params(3) and not has_own_thermal_params(2)
        (tmp_path / "thermal_params.json").write_text('{"2": {"a": 0.98, "b": 0.01, "c": 0.01, "d": 0.2}}')
        assert has_own_thermal_params(2)


class TestCalibrationGates:
    def test_clean_heat_pump_series_passes(self):
        rng = np.random.default_rng(0)
        assert calibrate_models.power_quality_issues(_frame(rng.uniform(0.55, 1.2, 2000))) == []

    def test_negative_readings_are_rejected(self):
        power = np.where(np.arange(2000) % 5 == 0, -1.5, 0.8)  # PV export / net metering
        assert any("negative" in i for i in calibrate_models.power_quality_issues(_frame(power)))

    def test_idle_meter_is_rejected(self):
        assert any("no measurable" in i for i in calibrate_models.power_quality_issues(_frame(np.full(2000, 0.03))))

    def test_room_setpoint_is_rejected(self):
        issues = calibrate_models.power_quality_issues(_frame(np.full(2000, 0.9), sp=21.0))
        assert any("room setpoint" in i for i in issues)

    def test_too_little_winter_data_is_rejected(self):
        assert calibrate_models.power_quality_issues(_frame(np.full(100, 0.9), n=100))
