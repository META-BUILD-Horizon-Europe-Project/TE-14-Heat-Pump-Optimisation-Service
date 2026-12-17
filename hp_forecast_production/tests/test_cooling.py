import numpy as np
import pandas as pd
from scripts.validate_cooling import windows, summary
from src.optimization.dispatch import load_site


def test_matched_rooms_nonoverlap_and_missing_power():
    grid = pd.date_range("2026-12-10", periods=26, freq="15min", tz="UTC")
    frame = pd.DataFrame(dict(kw=0.1, mass=21.0, out=5.0), index=grid)
    rooms = pd.DataFrame(np.nan, columns=[0, 1], index=grid)
    rooms.iloc[[1, 9, 17, 25], 0] = [22.0, 21.0, 20.0, 20.0]
    rooms.iloc[1, 1] = 27.0
    result = windows(rooms, frame, load_site(4), 8)
    assert len(result) == 3 and result.iloc[0].observed_drop_c_h == 0.5
    assert summary(result)["n"] == 3 and result.iloc[0].rooms == 1
    frame.iloc[5, 0] = np.nan
    frame.iloc[13, 0] = 2.0
    assert len(windows(rooms, frame, load_site(4), 8)) == 1
    rooms.iloc[25, 0] = np.nan
    rooms.iloc[25, 1] = 21.0
    assert summary(windows(rooms, frame, load_site(4), 8)) == {"n": 0}
