"""Shared fixtures: deterministic, network-free building blocks."""
import numpy as np
import pandas as pd
import pytest

from src.optimization.setpoint import SetpointModel, SetpointModelParams
from src.optimization.thermal import ThermalModelParams


@pytest.fixture(scope="session")
def thermal_params():
    return ThermalModelParams(a=0.9815, b=0.0070, c=0.0132, d=0.3158)


@pytest.fixture(scope="session")
def setpoint_model():
    # Built-in defaults: no dependency on the calibration file.
    return SetpointModel(SetpointModelParams())


@pytest.fixture
def winter_day():
    """A cold December day: index, price (cheap midday/night, dear evening), outdoor temp."""
    index = pd.date_range("2026-12-05", periods=96, freq="15min")
    hour = index.hour + index.minute / 60.0
    price = 0.20 + 0.12 * np.sin((hour - 14) / 24 * 2 * np.pi) + 0.05 * (hour >= 18) * (hour < 22)
    tout = 4.0 + 3.0 * np.sin((hour - 9) / 24 * 2 * np.pi)
    return index, price.values, np.asarray(tout)
