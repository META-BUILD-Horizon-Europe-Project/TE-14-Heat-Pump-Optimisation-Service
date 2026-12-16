"""
Retrain the Mamba power-forecast model (mirrors sections 3-11.5 of the notebook).

    python scripts/train_model.py --hp-id 3 --start 2025-01-01 --output-dir data/models

Pipeline: pilot data -> 15-min feature frame -> chronological 70/15/15 split -> StandardScaler
(fitted on train only) -> 96-step windows predicting the next step -> AdamW + early stopping
-> test metrics -> checkpoint, scaler and feature_info in the format the service loads.
"""
import argparse
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings  # noqa: E402
from src.data.api_client import APIClient  # noqa: E402
from src.data.history import DEFAULT_FEATURES, POWER_COL, SP_COL, HistoryProvider  # noqa: E402
from src.data.registry import get_site  # noqa: E402
from src.models.mamba_model import MambaForecastModel  # noqa: E402

SEQ_LEN = 96


class WindowDataset(Dataset):
    """Window t..t+95 of scaled features -> power at t+96 (one-step-ahead)."""

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = SEQ_LEN):
        self.X, self.y, self.seq_len = X.astype(np.float32), y.astype(np.float32), seq_len

    def __len__(self):
        return max(len(self.X) - self.seq_len, 0)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i:i + self.seq_len]), torch.tensor(self.y[i + self.seq_len])


def run_epoch(model, loader, device, optim=None):
    model.train(optim is not None)
    preds, trues, losses = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if optim:
            optim.zero_grad(set_to_none=True)
        out = model(xb)
        loss = nn.functional.mse_loss(out, yb)
        if optim:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        losses.append(loss.item())
        preds.append(out.detach().cpu().numpy())
        trues.append(yb.cpu().numpy())
    p, t = np.concatenate(preds), np.concatenate(trues)
    return float(np.mean(losses)), mean_absolute_error(t, p), math.sqrt(mean_squared_error(t, p)), p, t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hp-id", type=int, default=3)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-rows", type=int, default=None, help="use only the last N rows (smoke tests)")
    ap.add_argument("--output-dir", type=Path, default=settings.model_path.parent)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = settings.device
    site = get_site(args.hp_id)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.now().ceil("D")

    print(f"Fetching data for HP {site.heatpump_id} / building {site.building_id} ...")
    df = HistoryProvider(APIClient(), DEFAULT_FEATURES).frame(
        site.heatpump_id, site.building_id, pd.Timestamp(args.start), end, ttl_s=0)
    df = df[df[POWER_COL].notna()]
    X = df.ffill().bfill()[DEFAULT_FEATURES]
    y = df[POWER_COL]
    if args.max_rows:
        X, y = X.iloc[-args.max_rows:], y.iloc[-args.max_rows:]
    if X.isna().any().any() or len(X) < 3 * SEQ_LEN:
        print(f"Not enough clean data ({len(X)} rows) to train.")
        return 1
    print(f"  {len(X)} rows, {X.index.min()} -> {X.index.max()}")

    n = len(X)
    train_end, val_end = int(n * 0.70), int(n * 0.85)
    scaler = StandardScaler().fit(X.iloc[:train_end])  # train statistics only: no leakage
    Xs = scaler.transform(X)
    yv = y.values
    loaders = {
        name: DataLoader(WindowDataset(Xs[a:b], yv[a:b]), batch_size=args.batch_size, shuffle=(name == "train"),
                         drop_last=(name == "train"))
        for name, (a, b) in {"train": (0, train_end), "val": (train_end, val_end), "test": (val_end, n)}.items()
    }

    model = MambaForecastModel(input_dim=len(DEFAULT_FEATURES), hidden_dim=128, num_layers=2).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, wait, best_state = 1e9, 0, None
    for epoch in range(1, args.epochs + 1):
        _, tr_mae, tr_rmse, _, _ = run_epoch(model, loaders["train"], device, optim)
        with torch.no_grad():
            _, va_mae, va_rmse, _, _ = run_epoch(model, loaders["val"], device)
        print(f"Epoch {epoch:02d} | train RMSE={tr_rmse:.4f} MAE={tr_mae:.4f} | val RMSE={va_rmse:.4f} MAE={va_mae:.4f}")
        if best - va_rmse > 5e-4:
            best, wait = va_rmse, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(best_state or model.state_dict())
    with torch.no_grad():
        _, mae, rmse, p, t = run_epoch(model, loaders["test"], device)
    r2 = float(r2_score(t, p))
    print(f"TEST  MAE={mae:.4f} kW  RMSE={rmse:.4f} kW  R2={r2:.3f}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {"input_dim": len(DEFAULT_FEATURES), "hidden_dim": 128, "num_layers": 2, "d_state": 16,
                   "d_conv": 4, "expand": 2, "dropout": 0.1, "model_type": "mamba"},
        "training_metadata": {"best_val_rmse": best, "mae": float(mae), "rmse": float(rmse), "r2": r2,
                              "seq_len": SEQ_LEN, "horizon": 1, "training_date": pd.Timestamp.now().isoformat()},
        "feature_names": DEFAULT_FEATURES,
    }, out / "mamba_model.pt")
    with open(out / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(out / "feature_info.pkl", "wb") as f:
        pickle.dump({"feature_columns": DEFAULT_FEATURES, "n_features": len(DEFAULT_FEATURES),
                     "control_setpoint_col": SP_COL, "setpoint_source": "direct:set_temperature"}, f)
    print(f"Saved model, scaler and feature_info to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
