"""
Calibrate the per-heat-pump models from pilot measurements:

* setpoint model (supply-water setpoint <-> electrical power)  -> data/models/setpoint_model[_hpN].json
* grey-box thermal model Tin(t+1) = a Tin + b Tout + c P + d     -> data/models/thermal_params.json  (--fit-thermal)

    python scripts/calibrate_models.py --hp-id 2 --fit-thermal
    python scripts/calibrate_models.py --all --fit-thermal --test-from 2026-10-01

HP 3 (the training building) is stored in ``setpoint_model.json``; every other heat pump gets its own
``setpoint_model_hp<N>.json``. Heat pumps without an indoor sensor (HP 1) can only be calibrated for the
setpoint model, with a *assumed* indoor temperature (``--assume-indoor-temp``).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings  # noqa: E402
from src.data.api_client import APIClient  # noqa: E402
from src.data.history import HistoryProvider  # noqa: E402
from src.data.registry import HEATPUMPS, get_site  # noqa: E402
from src.optimization.setpoint import SetpointModel  # noqa: E402
from src.optimization.thermal import ThermalModelParams  # noqa: E402


def fit_thermal(df: pd.DataFrame) -> dict:
    """Notebook section 15 (Ridge on [Tin, Tout, P] -> Tin(t+1)) plus a chronological hold-out check."""
    tmp = df[["temperature", "outside_temperature", "hp_power_kw"]].dropna().copy()
    tmp["tin_next"] = tmp["temperature"].shift(-1)
    # Only consecutive 15-min samples are a valid one-step pair.
    tmp = tmp[(tmp.index.to_series().shift(-1) - tmp.index.to_series()) == pd.Timedelta("15min")].dropna()
    if len(tmp) < 2000:
        raise ValueError(f"only {len(tmp)} consecutive samples; need at least 2000")
    feats = ["temperature", "outside_temperature", "hp_power_kw"]

    cut = int(len(tmp) * 0.8)
    holdout = Ridge(alpha=1.0).fit(tmp[feats].values[:cut], tmp["tin_next"].values[:cut])
    y, pred = tmp["tin_next"].values[cut:], holdout.predict(tmp[feats].values[cut:])
    naive = tmp["temperature"].values[cut:]  # persistence: Tin(t+1) = Tin(t)

    ridge = Ridge(alpha=1.0).fit(tmp[feats].values, tmp["tin_next"].values)
    a, b, c = (float(x) for x in ridge.coef_)
    fitted = {"a": a, "b": b, "c": c, "d": float(ridge.intercept_)}
    ThermalModelParams(**fitted).validate()  # raises if unstable / non-physical
    fitted["metrics"] = {
        "n_samples": int(len(tmp)),
        "holdout_mae_c": float(np.abs(y - pred).mean()),
        "persistence_mae_c": float(np.abs(y - naive).mean()),
        "steady_state_at_0kw_10C_outdoor": float((fitted["b"] * 10 + fitted["d"]) / (1 - fitted["a"])),
    }
    return fitted


def power_quality_issues(df: pd.DataFrame) -> list:
    """Reasons why the metered 'HP power' cannot be used to calibrate a heat-pump model."""
    winter = df[df.index.month.isin([11, 12, 1, 2, 3]) & df["hp_power_kw"].notna()]
    if len(winter) < 500:
        return [f"only {len(winter)} winter power readings"]
    issues = []
    negative = float((winter["hp_power_kw"] < -0.05).mean())
    if negative > 0.01:
        issues.append(f"{negative:.0%} of winter power readings are negative (verify meter mapping and polarity)")
    if float(winter["hp_power_kw"].median()) < 0.1:
        issues.append(f"median winter power is {winter['hp_power_kw'].median():.2f} kW (no measurable heat-pump consumption)")
    if float(winter["hp_power_kw"].quantile(0.99)) > 3.0:
        issues.append(f"99th percentile power is {winter['hp_power_kw'].quantile(0.99):.1f} kW (larger loads on the same meter)")
    sp = df.loc[winter.index, "supply_water_sp_c"].dropna()
    if len(sp) and float(sp.median()) < 24.0:
        issues.append(f"median 'supply setpoint' is {sp.median():.0f} degC (looks like a room setpoint, not supply water)")
    return issues


def calibrate_one(hp_id: int, args, provider: HistoryProvider, end: pd.Timestamp) -> bool:
    site = get_site(hp_id)
    print(f"\n=== HP {hp_id} (building {site.building_id}) ===")
    df = provider.frame(site.heatpump_id, site.building_id, pd.Timestamp(args.start), end, ttl_s=0, signed_power=True)
    print(f"  {len(df)} rows; power {int(df['hp_power_kw'].notna().sum())}, setpoint {int(df['supply_water_sp_c'].notna().sum())}, "
          f"indoor temp {int(df['temperature'].notna().sum())}")

    issues = power_quality_issues(df)
    if issues and not args.force:
        print("  REJECTED: the measured data cannot support a calibration:")
        for issue in issues:
            print(f"    - {issue}")
        print("  Fix the metering (a dedicated heat-pump sub-meter) or use --force to fit anyway.")
        return False

    df = df[df["hp_power_kw"] >= 0].copy()
    has_indoor = df["temperature"].notna().sum() > 0
    setpoint_df = df
    assumed = None
    if not has_indoor:
        if args.assume_indoor_temp is None:
            print("  SKIPPED: no indoor-temperature sensor. Re-run with --assume-indoor-temp 21 to calibrate the "
                  "setpoint model with an assumed indoor temperature (thermal model cannot be fitted).")
            return False
        assumed = float(args.assume_indoor_temp)
        setpoint_df = df.assign(temperature=assumed)
        print(f"  no indoor sensor: assuming a constant indoor temperature of {assumed} degC for the setpoint model")

    try:
        if args.test_from:
            validation = SetpointModel.calibrate(setpoint_df, test_from=args.test_from).p.metadata
            model = SetpointModel.calibrate(setpoint_df)
            model.p.metadata["holdout_validation"] = {
                "split_date": args.test_from,
                "train_metrics": validation["train_metrics"],
                "test_metrics": validation["test_metrics"],
            }
        else:
            model = SetpointModel.calibrate(setpoint_df)
    except ValueError as exc:
        print(f"  SKIPPED setpoint model: {exc}")
        return False

    model.p.metadata["heatpump_id"] = hp_id
    if assumed is not None:
        model.p.metadata["indoor_temperature_assumed_c"] = assumed
    # Parameters stuck on a bound mean the data does not identify them: warn loudly.
    stuck = [k for k, (lo, hi) in {"p_base": (0.2, 1.0), "k_emit": (1e-3, 2.0), "cap0": (0.05, 2.5), "cap1": (0.0, 2.5)}.items()
             if min(abs(getattr(model.p, k) - lo), abs(getattr(model.p, k) - hi)) < 1e-6]
    if stuck:
        model.p.metadata["warning"] = f"parameters on fit bounds: {stuck}"
        print(f"  WARNING: parameters on their bounds: {stuck}")

    path = settings.setpoint_model_path if hp_id == 3 else SetpointModel.path_for(hp_id)
    meta = model.p.metadata
    tm = (meta.get("holdout_validation") or {}).get("test_metrics") or meta["train_metrics"]
    print(f"  setpoint model: R2={tm['r2']:.2f} MAE={tm['mae_kw']:.3f} kW "
          f"({'held-out' if meta.get('holdout_validation') else 'in-sample'}), "
          f"p_base={model.p.p_base:.2f} kW, k_emit={model.p.k_emit:.3f}, cap0={model.p.cap0:.2f}, cap1={model.p.cap1:.2f}, "
          f"heating curve {model.p.hc_intercept:.1f}{model.p.hc_slope:+.2f}*Tout")
    if (tm["r2"] is None or tm["r2"] < args.min_r2 or stuck) and not args.force:
        print(f"  setpoint model NOT saved: validation R2 {tm['r2']:.2f} < {args.min_r2}"
              f"{' or parameters on bounds' if stuck else ''} (use --force to save anyway)")
        return False
    if not args.dry_run:
        model.save(path)
        print(f"  saved {path}")

    if args.fit_thermal:
        if not has_indoor:
            print("  thermal model: skipped (no indoor sensor) - default parameters stay in use")
        else:
            try:
                fitted = fit_thermal(df)
                m = fitted["metrics"]
                better = m["holdout_mae_c"] < 0.95 * m["persistence_mae_c"]
                if not (better and fitted["c"] >= 0.005) and not args.force:
                    raise ValueError(f"fit not informative: c={fitted['c']:.4f} (needs >= 0.005) and one-step MAE "
                                     f"{m['holdout_mae_c']:.3f} K vs persistence {m['persistence_mae_c']:.3f} K "
                                     "(needs 5% better)")
            except ValueError as exc:
                print(f"  thermal model: NOT saved ({exc}); default parameters stay in use")
            else:
                m = fitted["metrics"]
                print(f"  thermal model: a={fitted['a']:.4f} b={fitted['b']:.4f} c={fitted['c']:.4f} d={fitted['d']:.4f}; "
                      f"one-step MAE {m['holdout_mae_c']:.3f} K vs persistence {m['persistence_mae_c']:.3f} K")
                if not args.dry_run:
                    existing = json.loads(settings.thermal_params_path.read_text()) if settings.thermal_params_path.exists() else {}
                    existing[str(hp_id)] = fitted
                    settings.thermal_params_path.parent.mkdir(parents=True, exist_ok=True)
                    settings.thermal_params_path.write_text(json.dumps(existing, indent=2))
                    print(f"  saved {settings.thermal_params_path}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hp-id", type=int, action="append", help="heat pump to calibrate (repeatable)")
    ap.add_argument("--all", action="store_true", help="calibrate every registered heat pump")
    ap.add_argument("--start", default="2025-10-01")
    ap.add_argument("--end", default=None, help="default: now")
    ap.add_argument("--test-from", default=None, help="hold out data from this date for validation")
    ap.add_argument("--fit-thermal", action="store_true", help="also fit and store the thermal model")
    ap.add_argument("--assume-indoor-temp", type=float, default=None, help="indoor temperature for sensor-less heat pumps")
    ap.add_argument("--dry-run", action="store_true", help="fit and report, but do not write files")
    ap.add_argument("--min-r2", type=float, default=0.2, help="minimum validation R2 to accept a setpoint model")
    ap.add_argument("--force", action="store_true", help="save even if the data-quality / validation gates fail")
    args = ap.parse_args()

    ids = sorted(HEATPUMPS) if args.all else (args.hp_id or [3])
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.now().ceil("D")
    provider = HistoryProvider(APIClient())
    results = {hp: calibrate_one(hp, args, provider, end) for hp in ids}
    print("\nSummary:", {f"HP{k}": ("ok" if v else "skipped") for k, v in results.items()})
    return 0 if any(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
