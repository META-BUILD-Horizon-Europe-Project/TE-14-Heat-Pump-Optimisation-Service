"""Validate published Mainland Greece quarter-hour market clearing prices."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import warnings
import requests
import pandas as pd
import numpy as np
from openpyxl import load_workbook

MARKET = "https://www.enexgroup.gr/documents/20126/200106/{}_EL-DAM_Results_EN_v01.xlsx"
ZONE = "Europe/Berlin"  # HEnEx CET/CEST delivery sequence, including 92/100-slot days



def market_day(folder, day):
    key = day.strftime("%Y%m%d")
    path = folder / f"{key}.xlsx"
    if not path.exists():
        r = requests.get(MARKET.format(key), timeout=12)
        r.raise_for_status()
        if not r.content.startswith(b"PK"):
            raise ValueError(f"No exchange workbook for {key}")
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(r.content)
        Path(tmp.name).replace(path)
    start = day.tz_localize(ZONE)
    grid = pd.date_range(start, start+pd.DateOffset(days=1), inclusive="left", freq="15min")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style.*")
        book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book["EL-DAM_Results"]
        sheet.reset_dimensions()
        rows = sheet.values
        columns = list(next(rows))
        prices = {}
        for row in rows:
            rec = dict(zip(columns, row))
            if rec["TARGET"] != "DAM" or rec["BIDDING_ZONE_DESCR"] != "Mainland Greece":
                continue
            slot = int(rec["SORT"])-1
            if str(rec["DDAY"]) != key or rec["DELIVERY_DURATION"] != 15 or not 0 <= slot < len(grid):
                raise ValueError(f"Bad delivery period {key}: {slot}")
            if grid[slot].tz_localize(None) != pd.Timestamp(rec["DELIVERY_MTU"]):
                raise ValueError(f"Clock mismatch {key}: {slot}")
            price = float(rec["MCP"])/1000.
            if not np.isfinite(price) or prices.setdefault(slot, price) != price:
                raise ValueError(f"Inconsistent prices {key}: {slot}")
    finally:
        book.close()
    if len(prices) != len(grid):
        raise ValueError(f"Incomplete DAM prices {key}")
    return pd.Series([prices[i] for i in range(len(grid))], index=grid.tz_convert("UTC"))
