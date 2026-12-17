from datetime import datetime
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import mpc
from src.config import settings
from src.optimization.dispatch import State, schedule, load_site


@pytest.mark.parametrize("day,n", [("2026-03-29",92),("2026-10-25",100),("2026-12-01",96)])
def test_horizon(day,n):
    grid = mpc.horizon(pd.Timestamp(day,tz="Europe/Athens"))
    assert grid.is_unique and len(grid)==n
    assert len(mpc.horizon(grid[-1]+pd.Timedelta(minutes=14))) == 1
    assert len(mpc.horizon(grid[1])) == n-1


def test_budget_and_lockout():
    site = load_site(3)
    r = schedule(site,State(18,18,False,4),[0.]*10,[.1]*10,rolling=True,
                 starts_used=settings.max_cycles_per_day)
    assert not any(r["compressor_on"]) and r["shortfall_kwh_th"] > 0
    r = schedule(site,State(24,22,True,2),[20.]*8,[.2]*8,rolling=True,
                 starts_used=settings.max_cycles_per_day)
    assert r["compressor_on"][:2]==[1,1] and r["starts"]==0


def test_mpc_feedback():
    now=pd.Timestamp("2026-12-16 17:03",tz="UTC")
    class Sensors:
        def fetch_netatmo(self,*args):
            return pd.DataFrame(dict(timestamp=pd.date_range(end=now.floor("h"),periods=50,freq="h"),
                                     temperature=22.))
        def fetch_shelly(self,*args):
            ts=pd.date_range(end="2026-12-16 18:45",periods=110,freq="15min")
            return pd.DataFrame(dict(timestamp=ts,avgPower=[100.]*(len(ts)-2)+[500.,500.]))
    args=Sensors(),mpc.get_site(3),load_site(3)
    state,used,target,_=mpc.feedback(*args,now)
    assert state.on and state.elapsed==2 and used==1 and target==21
    with pytest.raises(mpc.Unavailable):
        mpc.feedback(*args,now,dict(observed_at=now-pd.Timedelta(hours=1)))
    verified=dict(observed_at=now,elapsed=7,on=False,starts_today=4)
    state,used,_,_=mpc.feedback(*args,now,verified)
    assert not state.on and used==4


def test_live_endpoint(monkeypatch,tmp_path):
    from src.api.main import app
    monkeypatch.setattr(mpc,"ROOT",tmp_path)
    monkeypatch.setenv("MPC_API_KEY","test")
    client=TestClient(app)
    url="/optimize/dispatch"
    payload={"mode":"mpc","heatpump_id":3}
    headers={"X-MPC-Key":"test"}
    assert client.post(url,json=payload).status_code==401
    assert client.get(url+"/3",headers=headers).status_code==503
    monkeypatch.setattr(mpc,"compute",lambda *a:{"valid_until":"2099-12-31T12:00Z","advisory_only":True})
    assert client.post(url,json=payload,headers=headers).json()["advisory_only"]
    mpc.publish(3)
    assert client.get(url+"/3",headers=headers).status_code==200
    (tmp_path/"hp3.json").write_text('{"valid_until":"2000-01-01T00:00Z"}')
    assert client.get(url+"/3",headers=headers).status_code==503


def test_last_slot_does_not_truncate_minimum_run_at_midnight():
    site = load_site(2)
    result = schedule(site,State(20.,20.,True,1),[7.],[.3],rolling=True)
    assert result["compressor_on"] == [1]
    assert result["end_state"]["elapsed"] == 2
    following = schedule(site,State(**result["end_state"]),[18.]*4,[.4]*4,rolling=True)
    assert following["compressor_on"][:2] == [1,1]


def test_mamba_comparison_matches_cost_intervals(monkeypatch):
    grid=mpc.horizon(pd.Timestamp("2026-12-01 23:30",tz="Europe/Athens"))
    monkeypatch.setattr(mpc, "predict",lambda *a:(np.array([.2,.6]),{"r2":.2}))
    result, trace=mpc.comparison(3,[],grid,[5.,5.],np.array([.1,.3]),dict(cost_eur=.06,energy_kwh=.22))
    assert trace==[.2,.6]
    assert result["baseline_cost_eur"]==pytest.approx(.05)
    assert result["estimated_savings_pct"]==pytest.approx(-20)
    missing,_=mpc.comparison(3,None,grid,[5.,5.],np.array([.1,.3]),dict(cost_eur=.06,energy_kwh=.22))
    assert missing["estimated_savings_eur"] is None


def test_polarity_scope_and_raw_preservation():
    raw=pd.Series([-1.,-.24,.12],index=pd.to_datetime(["2026-01-01","2026-10-01","2026-10-02"],utc=True))
    assert mpc.hp2_magnitude(raw,2).tolist()==[-1.,.24,.12]
    assert raw.tolist()==mpc.hp2_magnitude(raw,4).tolist()==[-1.,-.24,.12]


def test_mamba_ignores_future_power():
    grid=mpc.horizon(pd.Timestamp("2026-12-01 23:30",tz="Europe/Athens"))
    idx=pd.date_range(end=grid[-1],periods=18,freq='15min')
    hist=pd.Series(.2,index=idx)
    for hp in [2,3,4]:
        pred,_=mpc.predict(hp,hist,grid,[2.,3.])
        altered=hist.copy()
        altered.loc[grid]=9.
        assert len(pred)==2 and np.isfinite(pred).all()
        np.testing.assert_allclose(pred,mpc.predict(hp,altered,grid,[2.,3.])[0])


def test_zenith_prices_use_local_clock_and_never_fall_back():
    from src.data.prices import PriceResult, PriceUnavailable
    grid = mpc.horizon(pd.Timestamp("2026-12-01 22:00", tz="Europe/Athens"))
    day = pd.date_range("2026-12-01", periods=96, freq="15min")
    class Provider:
        def get(self, start, allow_fallback=True):
            assert not allow_fallback and start == pd.Timestamp("2026-12-01")
            return PriceResult(pd.Series(np.arange(96)/1000., index=day), "dam_api")
    np.testing.assert_allclose(mpc.zenith_prices(Provider(), grid), np.arange(88, 96)/1000.)
    class Missing:
        def get(self, *a, **k):
            raise PriceUnavailable("coverage 0%")
    with pytest.raises(mpc.Unavailable):
        mpc.zenith_prices(Missing(), grid)
    with pytest.raises(mpc.Unavailable):
        mpc.zenith_prices(Provider(), mpc.horizon(pd.Timestamp("2026-10-25 01:00", tz="Europe/Athens")))


def test_zenith_flag_on_live_endpoints(monkeypatch, tmp_path):
    from src.api.main import app, service
    monkeypatch.setattr(mpc, "ROOT", tmp_path)
    monkeypatch.setenv("MPC_API_KEY", "test")
    seen = []
    monkeypatch.setattr(mpc, "compute", lambda *a: seen.append(a) or {"valid_until": "2099-12-31T12:00Z"})
    client, headers = TestClient(app), {"X-MPC-Key": "test"}
    assert client.get("/optimize/dispatch/3?zenith=true", headers=headers).status_code == 200
    assert client.post("/optimize/dispatch", json={"mode": "mpc", "heatpump_id": 3, "zenith": True},
                       headers=headers).status_code == 200
    assert [a[2] for a in seen] == [service.prices, service.prices]
    assert client.post("/optimize/dispatch", json={"mode": "mpc", "heatpump_id": 3}, headers=headers).status_code == 200
    assert len(seen[-1]) == 2


def test_mass_only_interpolation_keeps_measured_air():
    from src import actuator
    now = pd.Timestamp("2026-12-17T11:15Z")
    class Sensors:
        def fetch_netatmo(self, *args):
            idx = pd.date_range("2026-12-16T19:45Z", "2026-12-17T10:45Z", freq="h")
            return pd.DataFrame(dict(timestamp=idx.delete([7, 8, 9]),
                                     temperature=[24.]*7 + [24.1]*5 + [23.6]))
    diag = {}
    verified = dict(observed_at=now, elapsed=4, on=False, starts_today=1)
    state, _, _, stamp = mpc.feedback(Sensors(), mpc.get_site(2), load_site(2), now, verified, diagnostics=diag)
    assert state.air == 23.6 and pd.Timestamp(stamp) == now-pd.Timedelta(minutes=30)
    assert diag["mass_history_gap"]["interpolated_slots"] == 15
    assert "manual advice" in actuator.usable(diag, 2)
    with pytest.raises(mpc.Unavailable, match="90 minutes"):
        mpc.feedback(Sensors(), mpc.get_site(2), load_site(2), now+pd.Timedelta(hours=2), verified)


@pytest.mark.parametrize("hours, temps", [([0,5],[21.,21.]), ([0,4],[21.,22.]), ([0,3,6],[21.,21.,21.])])
def test_unreliable_history_still_blocks(hours, temps):
    idx = pd.Timestamp("2026-12-17T00:00Z")+pd.to_timedelta(hours,unit="h")
    with pytest.raises(mpc.Unavailable):
        mpc._mass_history(pd.Series(temps,index=idx), idx[-1])


def test_failure_diagnostic_never_refreshes_plan(monkeypatch, tmp_path):
    monkeypatch.setattr(mpc, "ROOT", tmp_path)
    path = tmp_path/"hp2.json"
    path.write_text('{"valid_until":"2000-01-01T00:00Z"}')
    before = path.stat().st_mtime_ns
    def fail(hp):
        raise mpc.Unavailable("No Netatmo readings")
    monkeypatch.setattr(mpc,"compute",fail)
    with pytest.raises(mpc.Unavailable):
        mpc.publish(2)
    with pytest.raises(mpc.Unavailable, match="Expired MPC result.*No Netatmo readings"):
        mpc.latest(2)
    assert path.stat().st_mtime_ns == before
    monkeypatch.setattr(mpc,"compute",lambda hp: dict(valid_until="2099-12-31T12:00Z"))
    mpc.publish(2)
    assert not (tmp_path/"failure_2.json").exists()
