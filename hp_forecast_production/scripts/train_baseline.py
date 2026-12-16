"""Per-site Mamba fit. The holdout never contributes to scaling or training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from src.models.baseline import ROOT, LOOKBACK, STEP, ARCH, features, meter_series, MambaForecastModel
from src.config import settings
from scripts.calibrate_rc2 import WINDOWS, fetch
from src.data.api_client import APIClient


def train(hp, raw):
    torch.manual_seed(hp)
    rng = np.random.default_rng(hp)
    _, _, controller, meter = raw
    start, split, end = [pd.Timestamp(d,tz=settings.timezone).tz_convert("UTC") for d in WINDOWS[hp]]
    grid = pd.date_range(start,end,freq=STEP,inclusive="left")
    kw = meter_series(meter, settings.timezone).reindex(grid).values
    temp = pd.Series(controller.outside_temperature.values,
                     index=pd.to_datetime(controller.timestamp,utc=True).dt.floor("15min"))
    temp = temp.groupby(level=0).mean().reindex(grid).ffill(limit=7).values
    valid = np.isfinite(kw) & (kw>=0) & grid.tz_convert(settings.timezone).month.isin([10,11,12,1,2,3,4])
    history = np.lib.stride_tricks.sliding_window_view(kw,LOOKBACK)
    valid_hist = np.lib.stride_tricks.sliding_window_view(valid,LOOKBACK).all(1)
    scale = float(np.quantile(kw[valid & (grid<split)],.95))
    cap = float(np.max(kw[valid & (grid<split)]))
    def samples(train):
        j = np.flatnonzero(valid & np.isfinite(temp) & ((grid<split) if train else (grid>=split)))
        lead = rng.integers(1,101,len(j))
        i = j-lead+1-LOOKBACK
        keep = (i>=0) & valid_hist[i]
        if not train:
            keep &= grid[i+LOOKBACK]>=split
        j,i,lead = j[keep],i[keep],lead[keep]
        x = features(history[i],temp[j],grid[j],lead,scale)
        return torch.from_numpy(x),torch.tensor(kw[j]/scale,dtype=torch.float32)
    model=MambaForecastModel(**ARCH)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(8):
        x,y=samples(True)
        for ix in torch.randperm(len(x)).split(256):
            err=model(x[ix])-y[ix]
            opt.zero_grad()
            err.square().mean().backward()
            opt.step()
    x,y=samples(False)
    model.eval()
    with torch.no_grad():
        pred=torch.cat([model(b) for b in x.split(256)]).numpy()*scale
    observed=y.numpy()*scale
    diff=np.clip(pred,0,cap)-observed
    validation=dict(n=len(y),mae_kw=float(abs(diff).mean()),bias_kw=float(diff.mean()),
                    r2=float(1-np.mean(diff**2)/np.var(observed)),holdout_start=str(split),
                    weather="observed outdoor temperature proxy")
    print(hp,validation,flush=True)
    ROOT.mkdir(exist_ok=True,parents=True)
    torch.save(dict(hp=hp,scale=scale,cap=cap,weights=model.state_dict(),validation=validation),
               ROOT/f"baseline_hp{hp}.pt")


if __name__=="__main__":
    torch.set_num_threads(2)
    client=APIClient()
    for hp in (2,3,4):
        train(hp,fetch(client,hp))
