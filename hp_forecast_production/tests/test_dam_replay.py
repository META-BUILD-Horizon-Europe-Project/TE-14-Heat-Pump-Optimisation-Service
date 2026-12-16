import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

from scripts.backtest_dam import market_day, metrics


@pytest.mark.parametrize("date,n", [("2026-03-29",92), ("2026-10-25",100), ("2026-12-01",96)])
def test_market_sequence_and_currency(tmp_path, date, n):
    day = pd.Timestamp(date)
    key = day.strftime("%Y%m%d")
    book = Workbook()
    sheet = book.active
    sheet.title = "EL-DAM_Results"
    sheet.append(["TARGET","BIDDING_ZONE_DESCR","DDAY","DELIVERY_MTU","DELIVERY_DURATION","SORT","MCP"])
    for i, t in enumerate(pd.date_range(date, periods=n, freq="15min", tz="Europe/Berlin")):
        row = ["DAM","Mainland Greece",key,str(t.tz_localize(None)),15,i+1,i-10]
        sheet.append(row)
        sheet.append(row)
    path = tmp_path / (key+".xlsx")
    book.save(path)
    price = market_day(tmp_path,day)
    assert len(price) == n and price.index.is_unique
    assert price.index[0].tz_convert("Europe/Athens").hour == 1
    assert price.iloc[0] == -.01
    sheet.append(row[:-1]+[12345])
    book.save(path)
    with pytest.raises(ValueError):
        market_day(tmp_path,day)


def test_comfort_and_preheat():
    power, air = np.ones(96), np.full(97,21.)
    base = power.copy(), air.copy()
    power[8:16] += .5
    power[16:24] -= .5
    air[16] += .2
    air[30],air[31] = 18.,24.
    m = metrics(np.full(96,.25),power,air,base,16)
    assert m["preheat"] == 1
    assert m["kwh"] == 24 and m["eur"] == 6
    assert m["degree_h"] == .5 and m["cold_h"] == m["hot_h"] == .25
