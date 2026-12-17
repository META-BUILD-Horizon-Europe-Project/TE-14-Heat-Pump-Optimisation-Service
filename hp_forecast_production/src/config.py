"""
Configuration management for the heat pump forecasting system.
Uses environment variables with validation.
"""
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- Pilot API (TE-12 data: Shelly / Netatmo / SensoryData) -------------
    api_base_url: str = Field(default="http://metabuild.epu.ntua.gr:8001")
    api_username: str = Field(default="")
    api_password: str = Field(default="")
    zenith_username: str = ""
    zenith_password: str = ""
    api_timeout_s: float = Field(default=30.0, gt=0)
    api_max_retries: int = Field(default=3, ge=0, le=10)

    # --- Model artefacts ----------------------------------------------------
    model_path: Path = Field(default=Path("data/models/mamba_model.pt"))
    scaler_path: Path = Field(default=Path("data/models/scaler.pkl"))
    feature_info_path: Path = Field(default=Path("data/models/feature_info.pkl"))
    setpoint_model_path: Path = Field(default=Path("data/models/setpoint_model.json"))
    thermal_params_path: Path = Field(default=Path("data/models/thermal_params.json"))
    device: Literal["auto", "cuda", "mps", "cpu"] = Field(default="auto")

    # --- Comfort and device limits -----------------------------------------
    # Indoor air comfort band (degC) enforced by the optimiser (WP4 slide: 19-23 degC).
    t_comfort_min: float = Field(default=19.0, ge=15.0, le=25.0)
    t_comfort_max: float = Field(default=23.0, ge=20.0, le=30.0)
    # Supply-water setpoint: the quantity the HP controller actually accepts.
    supply_sp_min_c: float = Field(default=25.0, ge=10.0, le=60.0)
    supply_sp_max_c: float = Field(default=50.0, ge=20.0, le=70.0)
    supply_sp_step_c: float = Field(default=1.0, gt=0.0, le=5.0)  # controller resolution
    # Deprecated (room-temperature setpoints). Kept so existing .env files still load.
    sp_min_real: float = Field(default=18.0)
    sp_max_real: float = Field(default=28.0)
    min_on_time: int = Field(default=4, ge=1, le=24)  # 15-min intervals
    min_off_time: int = Field(default=4, ge=1, le=24)
    max_cycles_per_day: int = Field(default=8, ge=1, le=50)
    p_max_kw: float = Field(default=1.2, gt=0.0, le=20.0)  # ~99th pct of observed HP power
    # The controller's setpoint log updates about hourly: hold each setpoint for this many 15-min steps.
    setpoint_hold_intervals: int = Field(default=4, ge=1, le=24)

    # --- Optimiser ----------------------------------------------------------
    energy_floor_frac: float = Field(default=0.70, ge=0.0, le=1.0)
    lambda_comfort: float = Field(default=500.0, ge=0.0)
    lambda_energy: float = Field(default=200.0, ge=0.0)
    n_random_starts: int = Field(default=4, ge=0, le=32)
    random_seed: int = Field(default=0)
    optimizer_max_iter: int = Field(default=500, ge=10, le=10000)
    comfort_tolerance_c: float = Field(default=0.01, ge=0.0, le=1.0)
    waking_hour_start: int = Field(default=7, ge=0, le=23)
    waking_hour_end: int = Field(default=23, ge=1, le=24)

    # --- Grey-box thermal model Tin(t+1)=a*Tin+b*Tout+c*P+d (15-min steps) ----
    thermal_a: float = Field(default=0.9815)
    thermal_b: float = Field(default=0.0070)
    thermal_c: float = Field(default=0.0132)
    thermal_d: float = Field(default=0.3158)

    # --- Location / time ----------------------------------------------------
    default_latitude: float = Field(default=40.6401)
    default_longitude: float = Field(default=22.9444)
    timezone: str = Field(default="Europe/Athens")

    # --- Forecasting --------------------------------------------------------
    max_history_gap_hours: float = Field(default=30.0, gt=0)
    history_fetch_days: int = Field(default=4, ge=2, le=30)

    # --- Database -----------------------------------------------------------
    db_type: Literal["sqlite", "postgresql", "mongodb"] = Field(default="sqlite")
    db_path: Path = Field(default=Path("./data/predictions.db"))
    db_host: str = Field(default="localhost")
    db_port: int = Field(default=5432)
    db_name: str = Field(default="hp_forecast")
    db_user: str = Field(default="")
    db_password: str = Field(default="")

    # --- Logging ------------------------------------------------------------
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO")
    log_file: Path = Field(default=Path("./logs/app.log"))

    # --- API server ---------------------------------------------------------
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1000, le=65535)

    # --- Monitoring ---------------------------------------------------------
    enable_metrics: bool = Field(default=True)
    metrics_port: int = Field(default=9090, ge=1000, le=65535)

    @field_validator("device")
    @classmethod
    def validate_device(cls, v):
        """Resolve 'auto' to the best available device."""
        if v == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return v

    @field_validator("model_path", "scaler_path", "feature_info_path",
                     "setpoint_model_path", "thermal_params_path")
    @classmethod
    def resolve_artifact_path(cls, v: Path) -> Path:
        """Resolve relative artefact paths against the project root, not the CWD."""
        return v if v.is_absolute() else (PROJECT_ROOT / v).resolve()

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.t_comfort_min >= self.t_comfort_max:
            raise ValueError("t_comfort_min must be smaller than t_comfort_max")
        if self.supply_sp_min_c >= self.supply_sp_max_c:
            raise ValueError("supply_sp_min_c must be smaller than supply_sp_max_c")
        if self.waking_hour_start >= self.waking_hour_end:
            raise ValueError("waking_hour_start must be smaller than waking_hour_end")
        return self

    model_config = {
        "env_file": str(PROJECT_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "case_sensitive": False,
        "extra": "ignore",
    }


def get_settings() -> Settings:
    """Build settings from the environment."""
    return Settings()


# Global settings instance
settings = get_settings()
