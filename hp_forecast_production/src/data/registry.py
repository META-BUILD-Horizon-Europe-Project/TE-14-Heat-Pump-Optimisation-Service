"""Heat pump <-> building registry (single source of truth, previously copy-pasted in the API)."""
from dataclasses import dataclass
from typing import Dict, List

from ..config import settings


@dataclass(frozen=True)
class HeatPumpSite:
    heatpump_id: int
    building_id: int
    model_type: str
    latitude: float
    longitude: float


HEATPUMPS: Dict[int, HeatPumpSite] = {
    1: HeatPumpSite(1, 2, "typeA", settings.default_latitude, settings.default_longitude),
    2: HeatPumpSite(2, 3, "typeB", settings.default_latitude, settings.default_longitude),
    3: HeatPumpSite(3, 6, "typeB", settings.default_latitude, settings.default_longitude),
    4: HeatPumpSite(4, 7, "typeA", settings.default_latitude, settings.default_longitude),
}

# The Mamba model and the grey-box thermal model were trained on building 6 (HP 3).
TRAINING_HEATPUMP_ID = 3


def get_site(heatpump_id: int) -> HeatPumpSite:
    try:
        return HEATPUMPS[int(heatpump_id)]
    except (KeyError, TypeError, ValueError):
        raise KeyError(f"Invalid heat pump ID: {heatpump_id}. Valid IDs are: {sorted(HEATPUMPS)}") from None


def valid_ids() -> List[int]:
    return sorted(HEATPUMPS)
