# Heat pump optimisation service · TE-14

API **1.3.0** produces advisory schedules for HP 2, HP 3 and HP 4. Every 15 minutes,
model predictive control (MPC) revises the plan through midnight in Athens. A separate
Mamba forecast estimates what the same pump would consume under normal operation.

**No physical commands are sent.** Only `next_action` applies to the current interval.
Check `valid_until` and `warnings` first. An OFF recommendation requires independent
compressor control. The water temperature alone cannot switch the compressor off.

## See the cost in Swagger

1. Open [Swagger UI](http://localhost:8000/docs) and expand **Optimization → GET /optimize/dispatch/{heatpump_id}**.
2. Select **Try it out**. Start with `heatpump_id` **3**.
3. Paste your private key in `x-mpc-key`. With the generated key on macOS, run
   `pbcopy < data/mpc/api.key` from the service directory. If you configured
   `MPC_API_KEY`, use that value instead. Keep keys out of screenshots and shared curl examples.
4. Select **Execute**, then open **Response body → summary**.

| Field in `summary` | What it means |
|---|---|
| `baseline_cost_eur` | Forecast cost of normal operation using Mamba |
| `optimized_cost_eur` | Predicted cost of following the MPC schedule |
| `estimated_savings_eur` | Baseline cost minus optimised cost. Negative means MPC costs more. |
| `estimated_savings_pct` | Savings divided by baseline cost, multiplied by 100. Null if the baseline is zero, negative or negligible. |
| `baseline_energy_kwh`, `optimized_energy_kwh` | Forecast electricity use over the same intervals |
| `status` | `forecast`, `experimental` or `unavailable` |

**These are remaining-day estimates.** At 20:45 the comparison covers 13 quarter-hours
through midnight. At 21:00 it covers 12. Never add overlapping forecasts to calculate
daily savings. Neither forecast measures the savings actually achieved.

Both costs use the same published HEnEx Mainland Greece market clearing prices (MCP).
For each interval, multiply power in kW by 0.25 hours and the price in €/kWh, then sum.
This excludes taxes, network charges and retail adjustments. The separate `POST /prices`
endpoint uses the ZENITH prediction service and may return fallback prices.

## Start the API and worker

Run commands from `hp_forecast_production/`. Configure the pilot connection in
`.env` and ensure the following files are available before building the image.

- `data/calibration/dispatch.json` contains electrical and thermal fits.
- `data/calibration/baseline_hp2.pt`, `baseline_hp3.pt` and `baseline_hp4.pt` contain the per-pump Mamba weights.
- The original day-ahead endpoints use separate artefacts in `data/models/`.

If the dispatch or baseline files are missing, use the local Python setup below and
run `python scripts/fit_dispatch.py` and `python scripts/train_baseline.py` with
pilot data access. Both scripts replace their respective files.

```sh
docker compose up -d --build
docker compose ps
curl --fail-with-body http://localhost:8000/health
```

For local development, create a Python environment and run the API in one terminal.
Start `python -m src.mpc_worker` in a second terminal with the same environment.
Export any custom `MPC_API_KEY` and `MPC_METER_TIMEZONE` in both terminals.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt httpx
python -m pytest -q
python -m uvicorn src.api.main:app --port 8000
```

## Live MPC requests

| Request | Behaviour |
|---|---|
| `GET /optimize/dispatch/{heatpump_id}` | Read the worker’s latest unexpired plan for 2, 3 or 4 |
| `POST /optimize/dispatch` with `"mode":"mpc"` | Recalculate immediately for this request |
| `GET /optimize/dispatch/{heatpump_id}?zenith=true` | Recalculate now with ZENITH prices. Does not read or replace the worker plan. |
| `POST /optimize/dispatch` with `"mode":"mpc","zenith":true` | Recalculate now with ZENITH prices |
| `POST /optimize/dispatch` without `mode` | Simulate 96 caller-supplied intervals with an explicit initial state. This mode has no live Mamba summary. |

The worker recalculates at local
quarter-hour boundaries and retries unavailable sites every 15 seconds for the first 90 seconds, then every two minutes. A
successful schedule is stored atomically under `data/mpc` until the next boundary.
Only one worker should own a data volume. This is a heating advisory service.
It never actuates a compressor.

Configure the same strong `MPC_API_KEY` for both processes, or use the generated
local key in `data/mpc/api.key` (mode 0600). Keep the key private. Protect the
existing API with a trusted network or authenticated TLS gateway. The key
requirement applies to live MPC routes only. Existing simulation routes retain
their previous access behavior. Run this from the service directory with the
generated key, or export the configured key in your shell.

```sh
export MPC_API_KEY="${MPC_API_KEY:-$(cat data/mpc/api.key)}"
curl --fail-with-body -H "X-MPC-Key: $MPC_API_KEY" http://localhost:8000/optimize/dispatch/3
curl --fail-with-body -H "X-MPC-Key: $MPC_API_KEY" -H 'Content-Type: application/json' \
  -d '{"mode":"mpc","heatpump_id":3}' http://localhost:8000/optimize/dispatch
```

### ZENITH prices

By default plans use published HEnEx MCP. The `zenith` flag (query parameter on GET, body field on
POST, default false) prices the plan with the ZENITH day-ahead predictions instead. Both the MPC cost
and the Mamba baseline cost in `summary` use the same ZENITH prices, and the response reports
`price_source` as `ZENITH` with a warning. The worker only caches HEnEx plans, so a ZENITH request is
always computed on demand. The service never substitutes a fallback profile: incomplete ZENITH
coverage, or a daylight-saving changeover day, returns 503. The ZENITH credentials are the existing
`AUTH_USER` / `AUTH_PASS` in `src/api/main.py`.

```sh
curl --fail-with-body -H "X-MPC-Key: $MPC_API_KEY" "http://localhost:8000/optimize/dispatch/3?zenith=true"
curl --fail-with-body -H "X-MPC-Key: $MPC_API_KEY" -H 'Content-Type: application/json' \
  -d '{"mode":"mpc","heatpump_id":3,"zenith":true}' http://localhost:8000/optimize/dispatch
```

GET returns the latest worker plan. POST recomputes immediately and does not
replace the worker plan. The original explicit 96-slot simulation POST is
still supported without mode. A live POST can include a feedback object with
`observed_at` (ISO timestamp with offset, no older than 15 minutes, today),
`on` (boolean), `elapsed` (completed consecutive quarter-hours in this state)
and `starts_today` (actual start count since Athens midnight). Supply all four
from a verified controller if metering is invalid. The worker uses meter
inference and does not assume the previous advice was applied. A 401 indicates
an absent or invalid key. A 503 means no usable advice. Never reuse an expired
plan. The supplied feedback is used only for that request.

Each step uses the current slot through Athens midnight, including 92/100-slot
DST days. It refreshes Open-Meteo weather and uses published HEnEx Mainland
Greece MCP in EUR/kWh. Exchange files are cached by delivery date. Meter data
are interpreted in Europe/Athens by default for live operation, based on the
observed publication clock. Set `MPC_METER_TIMEZONE` if a site uses another
clock. Ambiguous or missing required intervals block inference. The older
backtest follows its original UTC timestamp convention, so its savings are
not estimates for this rolling controller.

Air temperature is the latest available Netatmo quarter-hour mean. A reading
can be reused for at most 90 minutes. Mass temperature is estimated from up
to 48 hours of preceding room measurements and the calibrated fabric time
constant. The midnight reserve anchor comes from observed history. No future
room readings or predicted compressor states are treated as measurements.
Compressor starts, lockouts and remaining start budget follow observed feedback.
ON/OFF decisions can change each quarter-hour subject to minimum run/rest
durations. Supply temperatures are recommendations for ON periods only.

### Actuation: from advice to Daikin commands

`src/actuator.py` translates the worker's cached `next_action` into commands for the pilot gateway API
(TE-12, which wraps the Daikin Onecta cloud). It is **dry-run by default**.

| Advice | Commands sent (only on change) |
|---|---|
| ON with `supply_c` | `POST /gateway/{gw}/temp/{supply_c}/mode/heating`, then `POST /gateway/{gw}/status/on` |
| OFF | `POST /gateway/{gw}/status/off` |

The gateway id is the pilot database `model_id` of the heat pump (or `ACTUATOR_GATEWAYS`). Each live
command is read back from `GET /gateway/{gw}/setup/status/`. An unverified or failed command is retried
after 5 minutes and is never recorded as applied.

| Variable | Default | Meaning |
|---|---|---|
| `ACTUATOR_MODE` | `off` | `off`: the worker never actuates. `dry_run`: the worker logs what it would send. `live`: the worker sends. |
| `ACTUATOR_MAX_CALLS_PER_DAY` | `120` | Live pilot calls per pump per Athens day, including read-backs. The Daikin cloud is rate limited, so confirm the real limit. |
| `ACTUATOR_ALLOW_EXPERIMENTAL` | `false` | HP 2 and plans with `summary.status = experimental` are never actuated unless `true`. |
| `ACTUATOR_GATEWAYS` | unset | Optional JSON such as `{"3":"<gateway id>"}` to override the lookup. |

Safety rules: nothing is sent for a missing or expired plan. If the unit was last switched OFF and no
valid plan is available, it is switched back ON (`decision: failsafe`) so a service failure cannot leave
a building unheated. Note that "ON" means the unit is enabled with a setpoint. It still modulates and
cycles by itself. The setpoint only takes effect if the unit uses leaving-water-temperature control, so
check `/gateway/{gw}/setup/status/` per unit first. Every decision is appended to
`data/mpc/actuator_log.jsonl` (gateway ids are masked).

| Request | Behaviour |
|---|---|
| `POST /actuator/{heatpump_id}/run` | One step. `dry_run=true` by default. Sends only if `ACTUATOR_MODE=live` **and** `dry_run=false`. |
| `GET /actuator/{heatpump_id}/status` | Configuration and the last state the actuator believes it sent. Local only. |

Recommended rollout: run with `ACTUATOR_MODE=dry_run` for several days and compare the logged commands
with what you expect, test one unit manually through the pilot Swagger, then switch one pump to `live`
with a small `ACTUATOR_MAX_CALLS_PER_DAY`.

```sh
curl --fail-with-body -X POST -H "X-MPC-Key: $MPC_API_KEY" "http://localhost:8000/actuator/3/run"
```

### Read the schedule

- `timestamps` gives interval starts with local UTC offsets. `air_c` and `mass_c` give predicted temperatures **at the end** of each interval.
- `price_eur_per_kwh`, `baseline_power_kw` and `power_kw` let you check the comparison interval by interval.
- `compressor_on` uses 1 for ON and 0 for OFF. `supply_c` applies only while ON. Standby and auxiliary consumption can keep `power_kw` positive while OFF.
- `cold_hours` and `hot_hours` count predicted time outside the comfort band. `shortfall_kwh_th` measures missing thermal energy at midnight.
- `starts_used` counts prior starts today. `starts` counts planned additional starts. `elapsed` counts consecutive 15-minute slots in the current state.

### Baseline quality and HP 2 polarity

Each live Mamba model uses 16 completed meter intervals, local delivery time,
weather and forecast lead time. It does not see proposed commands. The following
held-out results use observed outdoor temperatures as a proxy for forecast weather.
The live response includes the model's own metrics in `summary.baseline_validation`.

| Pump | Building | Shelly meter | Power MAE | R² |
|---|---|---|---|---|
| HP 2 | 3 | 2 | 149 W | −0.076 |
| HP 3 | 6 | 8 | 63 W | 0.423 |
| HP 4 | 7 | 10 | 457 W | 0.183 |

A `forecast` status means the calculation completed. It does not guarantee accuracy.
HP 2 and models with nonpositive validation R² receive `experimental` status.
For HP 2 only, live inference uses the magnitude of dedicated-meter power from
29 April 2026 at 13:45 Athens time following a reported polarity reversal.
Raw readings retain their signs. Both signs occur on the same day. Verify the meter
against a known load before relying on HP 2 recommendations. Historical calibration
and backtests retain their original data filters.

### Troubleshooting

| Symptom | What to check |
|---|---|
| 401 | Send the same `X-MPC-Key` used by the running service. |
| 422 | Check the pump ID and request shape. A live POST needs `mode` set to `mpc`. |
| 503 or “No worker result yet” | Run `docker compose logs --tail 50 mpc-worker`. Check the pump-specific error and retry after fresh data arrive. A healthy API does not guarantee a current plan for every pump. |
| 200 with `summary.status` equal to `unavailable` | Check the last four hours of meter history and that pump's model file. Baseline and savings fields remain null. The service does not substitute a different baseline. |

## Original day-ahead API

The following endpoints use the original setpoint planner and forecasting pipeline.
Their prices, models and response fields differ from live MPC. In particular,
`POST /optimize` returns `kpis` and defaults to the heating curve. Selecting
`baseline="mamba"` there uses the original day-ahead model.

### Season replay (`/optimize/winter-season`)

`POST /optimize/winter-season` replays consecutive heating-season days (Oct–Apr) for HP 2, 3 and 4. It
no longer uses the setpoint planner. Each day compares two policies, each carrying its own indoor and
compressor state into the next day:

* **baseline:** the weather-compensation heating curve with the fitted duty model.
* **optimised:** the binary ON/OFF dispatch MILP with the end-of-day heat reserve, using the same
  limits as the live MPC (4-slot minimum ON/OFF, at most 8 starts).

| Request field | Behaviour |
|---|---|
| `start_date`, `end_date` | Default: the last 30 days up to today (Athens). At most 62 heating days per request. |
| `heatpump_ids` | Subset of 2, 3, 4 (default all). HP 1 has no dispatch calibration. |
| `zenith` | `false` (default) prices with published HEnEx MCP. `true` uses ZENITH predictions. |
| `tin_initial` | Starting air and fabric temperature (default 21 °C) for the first day and after any gap. |
| `include_daily` | Adds a per-day table. |
| `comfort_min_c`, `comfort_max_c` | Accepted only if equal to the configured `T_COMFORT_MIN` / `T_COMFORT_MAX`. |

Unknown fields, including the removed `power_mode`, return 422. Days without prices or weather, days
on which the solver fails, and clock-change days are skipped and listed under `period.failed_days`.
A skipped day restarts both policies from `tin_initial`. Nothing is substituted: ZENITH history is only
available for part of the year, so a `zenith=true` request over unavailable dates returns 503.
Results are model comparisons. The same outdoor series drives the plan and the evaluation, so they
are not measured savings. Costs are wholesale energy only. HP 2 remains experimental.

```sh
curl --fail-with-body -H 'Content-Type: application/json' \
  -d '{"start_date":"2026-12-01","end_date":"2026-12-04","heatpump_ids":[3],"zenith":true}' \
  http://localhost:8000/optimize/winter-season
```

### Day-ahead pipeline

| Step | What happens | Code |
|---|---|---|
| 1. Inputs | Pilot data (Netatmo, SensoryData, Shelly), DAM day-ahead prices (ZENITH), Open-Meteo weather | `src/data/` |
| 2. Forecast & models | Mamba SSM 15-min power forecast; grey-box (Ridge) indoor-temperature model; physics-based setpoint model | `src/models/`, `src/optimization/thermal.py`, `setpoint.py` |
| 3. Optimise | Multi-start L-BFGS-B (exact analytic gradients) cross-checked against the exact LP optimum | `src/optimization/optimizer.py` |
| 4. Control output | Power → supply-water setpoint, quantised to controller resolution, re-simulated in closed loop, repaired if needed; JSON / CSV | `src/optimization/planner.py` |

### Power → setpoint (physical model)

The controller accepts a supply-water setpoint, not a power. `SetpointModel` maps one to the other:

```
Q_emit = K · max(T_sp − ΔT_hx − T_in, 0)^n        emitter output (EN 442: Q ∝ ΔT^n)
COP    = η · T_sp,K / (T_sp − T_out + 2·ΔT_hx)    Carnot fraction
P_hp   = softmin( Q_emit / COP ,  P_cap(T_out) )  compressor capacity limit
P      = P_base + P_hp                            metered power incl. standby floor
```

`P` is monotone in `T_sp`, so the inverse is unique (bisection: the lowest setpoint that delivers the target power).
The optimiser is **bounded to the power the heat pump can reach through its setpoint** (`power_mode="achievable"`), subject to the fitted model and controller resolution. Costs, energy and comfort KPIs are computed on the
*realised* schedule (quantised setpoints pushed back through both models).

Calibration (`scripts/calibrate_models.py`) on building 6, validated on a held-out period (Oct–Dec 2026):
**R² 0.43, MAE 0.13 kW** out-of-sample (a plain linear fit scores R² 0.33). Fitted: standby floor ≈ 0.57 kW,
compressor capacity, emitter conductance, and the controller's own weather-compensated heating curve.

> Because of the standby floor and capacity limit, the original HP 3 model predicts modulation between roughly
> 0.6 and 1.1 kW through its setpoint. Savings therefore come mostly from running a bit cooler inside the comfort band
> and, secondarily, from shifting to cheaper hours. Every response reports both (`energy_change_pct`,
> `avg_price_paid_eur_per_kwh` vs `baseline_avg_price_paid_eur_per_kwh`).

### Baseline

Savings are measured against the **existing weather-compensated controller** (heating curve fitted from the pilot data)
simulated with the same models (`baseline="heating_curve"`, default), or against the Mamba forecast
(`baseline="mamba"` / `"auto"`).

### Day-ahead endpoints and utilities

| Endpoint | Purpose |
|---|---|
| `GET /`, `GET /health` | Service info, health (model loaded, calibration present, dependencies) |
| `POST /prices` | 96 DAM prices (EUR/kWh) with `source`, `coverage`, `warnings` |
| `POST /forecasts/weather` | 96 outdoor temperatures (Open-Meteo forecast or archive) |
| `POST /forecasts/power` | Mamba rolling day-ahead forecast (physical-model fallback, flagged) |
| `POST /optimize` | Optimised setpoint schedule + KPIs (`?format=csv` for the schedule as CSV) |
| `POST /optimize/winter-season` | Binary-dispatch season replay for HP 2, 3 and 4 (see [Season replay](#season-replay-optimizewinter-season)) |
| `POST /model/load` | Reload Mamba + setpoint model from disk |
| `POST /optimize/winter` | Deprecated: force optimisation outside the heating season |

`POST /optimize` body (all optional): `target_date` (YYYY-MM-DD, default tomorrow), `heatpump_id` (1–4, default 3),
`tin_initial` (default: latest Netatmo reading, else 21 °C),
`baseline` (`heating_curve` | `mamba` | `auto`), `comfort_min_c`/`comfort_max_c`, `power_mode` (`achievable` | `free`).

Response: `optimized_setpoint_c` (controller input), `optimized_power_kw` (realised), `planned_power_kw`,
`baseline_power_kw`, `indoor_temperature_c`, `price_eur_per_kwh`, `kpis`, `diagnostics`
(optimiser used, optimality gap vs LP, realisation error), `metadata` (data sources, models, `warnings`).
Timestamps are local time (`Europe/Athens`), ISO without offset.

### Transparency: data sources and fallbacks

Nothing is silently invented. `metadata.data_sources` and `metadata.warnings` state what was used:

| Input | Primary | Fallbacks (flagged) |
|---|---|---|
| DAM prices | `dam_api` (EUR/MWh ÷ 1000, duplicates averaged) | `dam_recent_profile` → `static_profile` |
| Weather | `open_meteo_forecast` / `open_meteo_archive` | `climatology_fallback` |
| Power baseline | `mamba` (needs sensor history < 30 h old) | `heating_curve` physical model |
| Initial indoor temp | request → Netatmo | 21 °C default |

Outside the heating season (May–Sep) `/optimize` is bypassed and comfort is not evaluated.

### Comfort KPIs

* `comfort_violations` – intervals outside the band (default 19–23 °C) beyond 0.01 K.
* `unavoidable_overheating_intervals` – above the band even at the heat pump's minimum power (shoulder season).
  These are reported separately because a heating system cannot cure them.
* If the band cannot be held at the available power (e.g. a very tight band on a cold day) violations are reported with a warning.

## Configuration (`.env`)

```bash
API_BASE_URL=http://metabuild.epu.ntua.gr:8001
API_USERNAME=<pilot username>
API_PASSWORD=<pilot password>
T_COMFORT_MIN=19.0            # indoor comfort band (degC)
T_COMFORT_MAX=23.0
SUPPLY_SP_MIN_C=25.0          # supply-water setpoint limits and controller resolution
SUPPLY_SP_MAX_C=50.0
SUPPLY_SP_STEP_C=1.0
```

Further knobs (`src/config.py`): setpoint hold (`SETPOINT_HOLD_INTERVALS`, default 4 = hourly), energy floor,
penalty weights, number of random starts, history staleness limit, thermal parameters, model paths.
Dispatch and MPC also use `MIN_ON_TIME`, `MIN_OFF_TIME` (default 4 intervals each) and `MAX_CYCLES_PER_DAY` (default 8).
The DAM client credentials live in `src/api/main.py` (`AUTH_USER` / `AUTH_PASS`).

Two variables are read directly from the environment by both the API and the worker:

| Variable | Purpose |
|---|---|
| `MPC_API_KEY` | Key required in `X-MPC-Key` for live MPC routes. If unset, a random key is created in `data/mpc/api.key`. |
| `MPC_METER_TIMEZONE` | Clock of the Shelly meter timestamps for live inference. Default `Europe/Athens`. |

### Docker

`docker-compose.yml` starts two services from one image (`hp-optimisation:mpc-local`):
`api` (Uvicorn) and `mpc-worker` (`python -m src.mpc_worker`). Both mount `./data` and read `.env`
through `env_file`. The image no longer bakes in `.env`. `.dockerignore` also keeps `data/` out of the
build context except `data/calibration/dispatch.json` and `baseline_hp*.pt`, so models in
`data/models/` and the MPC state arrive through the volume. The worker healthcheck passes while
an `hp*.json` plan in `data/mpc` has been rewritten within the last 20 minutes.
`data/mpc/` and `data/backtest/` are git-ignored.

## Maintenance scripts

Run from the service directory. Scripts that fetch pilot data need API credentials in `.env`.

| Script | Purpose | Output |
|---|---|---|
| `calibrate_models.py --hp-id 3 --start 2025-10-01 --test-from 2026-10-01` | Original setpoint model (`--fit-thermal` adds the thermal model) | `data/models/setpoint_model.json` |
| `train_model.py --hp-id 3 --start 2025-01-01` | Retrain the original day-ahead Mamba (notebook-equivalent) | `data/models/` |
| `calibrate_bayesian.py` | Bayesian power and thermal fits on dedicated meters, ON/OFF comparison | `data/calibration/bayesian_candidates.json`, `hp3_continuous_candidate.json` |
| `calibrate_rc2.py` | Bayesian 2R2C thermal validation | `data/calibration/rc2_validation.json`, `rc2_candidates.json` |
| `fit_dispatch.py` | Electrical and thermal fits used by the dispatch MILP and live MPC | `data/calibration/dispatch.json` |
| `train_baseline.py` | Per-pump Mamba baseline for the live cost comparison | `data/calibration/baseline_hp{2,3,4}.pt` |
| `backtest_dam.py` | Historical DAM replay of setpoint planners | `data/backtest/daily.csv`, `exclusions.csv` |
| `backtest_dispatch.py` | Historical replay of curve, current and binary dispatch policies | `data/backtest/dispatch_daily.csv`, `dispatch_trace.csv`, `dispatch_excluded.csv` |

`fit_dispatch.py`, `train_baseline.py` and both backtests reuse the data windows and loaders
from `calibrate_rc2.py`, and `backtest_dispatch.py` reuses helpers from `backtest_dam.py`.
`python -m pytest -q` runs the offline test suite (109 tests, no network or pilot access).

## Project layout

```
src/
  api/main.py            FastAPI endpoints, validation, MPC key check, error handling, /metrics
  service.py             orchestration for the original day-ahead API: inputs, fallbacks, forecast, optimise, season analysis
  mpc.py                 one live MPC step: feedback from measurements, HEnEx prices, weather, schedule, Mamba comparison, atomic plan files
  mpc_worker.py          scheduler process that republishes the plan for HP 2, 3 and 4 each quarter-hour
  actuator.py            dry-run-by-default translation of the advice into pilot/Daikin gateway commands
  config.py              settings (env-driven, validated)
  data/                  api_client, history (feature engineering), prices, exchange (HEnEx workbooks), weather, registry
  models/                mamba_model (selective SSM), forecaster (day-ahead), baseline (per-pump live baseline)
  optimization/          thermal, setpoint, optimizer, planner (day-ahead); rc2 (2R2C dynamics), dispatch (binary MILP with reserve), season (dispatch replay)
scripts/                 calibration, training and backtest scripts (see above)
tests/                   offline unit and API tests (service, optimisation, dispatch, rc2, mpc, bayesian, calibration, DAM replay)
data/models/             mamba_model.pt, scaler.pkl, feature_info.pkl, setpoint_model.json (day-ahead API)
data/calibration/        dispatch.json, baseline_hp{2,3,4}.pt, Bayesian and 2R2C candidates (live MPC and review)
data/mpc/                worker plans hp{2,3,4}.json, api.key, dam/ price cache (runtime, git-ignored)
data/backtest/           replay outputs and HEnEx workbook cache (git-ignored)
```

## Original day-ahead limitations

* The Mamba model, thermal model and setpoint model were fitted on **heat pump 3 / building 6**. Other buildings run the
  same parameters (flagged in `warnings`); run the calibration script per building. HP 1 has no Netatmo sensor, so its
  Mamba forecast falls back to the physical model.
* Mamba test R² on training-time data was 0.40 (MAE 0.059 kW). Day-ahead rolling forecasts are close in daily energy
  but nearly flat within the day; treat them as a baseline, not a point forecast.
* The grey-box thermal model is first-order and was fitted on all seasons, so it overstates indoor temperature on
  mild days (see unavoidable overheating).
* Days are 96 local-time intervals; the two daylight-saving changeover days are not specially handled.
* These original routes lack authentication and rate limiting. CORS is open.

## Dedicated Shelly meters and Bayesian calibration

The history client selects a single Shelly device tagged `heatpump` in the building.
It treats missing or ambiguous mappings as unavailable power. Duplicate timestamps
are averaged. Negative readings are missing in forecasting and training. The
calibration scripts request signed history explicitly to check data quality.

Run from the production directory with the existing Python environment.

```sh
python scripts/calibrate_bayesian.py
```

The script saves `data/calibration/bayesian_candidates.json` outside the live model
directory. HP 3 is fitted independently on meter 8. For HP 2 and HP 4 the script jointly fits HP 3 with each target.
It uses only data before that target's split. Gaussian deviations link target
parameters to HP 3 in log coordinates for positive parameters, logit for thermal
persistence and linear coordinates for the thermal intercept. Student-t residuals
allow occasional outliers. SciPy finds the posterior mode. Approximate 95% marginal
intervals use a local Laplace approximation. Correlated 15-minute observations can
make these intervals too narrow. They are parameter intervals, not forecast bands.

The initial audit covers October 2025 through December 16, 2026. In building 3
both meters changed sign around April 29. Meter 2 remained negative overnight as
well as during the day. In building 7, meter 10 stopped reporting negative readings
on February 13. Confirm the metering configuration and direction against a known
load before interpreting suspect readings. Absolute values could distort consumption.

| HP | Building | Meter | Reviewed interval (end excluded) | Test starts |
|---|---|---|---|---|
| 3 | 6 | 8 | 2025-10-01 to 2026-12-17 | 2026-10-01 |
| 2 | 3 | 2 | 2025-10-01 to 2026-04-29 | 2026-03-01 |
| 4 | 7 | 10 | 2026-02-14 to 2026-12-17 | 2026-10-01 |

Review the date constants in the script before extending this historical analysis.
It uses October through April and removes a one-hour buffer before interval ends.
The power fits use supply settings of 24–65 °C. The separate active fit also
requires measured power above 0.3 kW, so it only evaluates periods already known
to be active. Power MAE is in kW. Temperature MAE is in °C for the next 15 minutes.
Reference MAE uses the paired HP 3 estimate. Power validation requires R² ≥ 0.2.
Thermal validation requires 2,000 training pairs, gain ≥ 0.005 and over 5% lower
MAE than carrying forward the current temperature. Both must also improve on the
reference. The script never activates candidates. Original day-ahead HP 3 models
and Mamba weights predate the meter selection fix and should be revalidated before
relying on absolute power or savings estimates.

### Compressor model comparison

The script compares continuous power with a probabilistic ON/OFF model on
identical all-interval test rows per site. Power above 0.3 kW is a proxy for
operation, not a sensor-confirmed compressor state. A regularised logistic
model predicts activity from supply setpoint and outdoor and indoor temperature.
Its setpoint coefficient is nonnegative so inversion remains monotonic.
Expected power combines the mean OFF draw and the active Bayesian fit, weighted
by the probability of operation. No test power is used as a predictor.
This estimates 15-minute average demand and does not issue start/stop commands.

The compressor candidate must reach R² ≥ 0.2 and lower MAE versus the continuous
model. The legacy diagnostic can overlap the old model's training dates. Do
not use it for model selection. An accepted standalone HP 3 power fit is exported
to `data/calibration/hp3_continuous_candidate.json`. The service continues using
its existing production models until separately activated.

### Bayesian 2R2C thermal validation

Run `python scripts/calibrate_rc2.py` from the service directory. Outputs in
`data/calibration` are `rc2_validation.json` and `rc2_candidates.json`. The latter
uses the optional per-site 2R2C format accepted by the planner. The script does
not change live parameters. The comparison loads the current service configuration
and, when available, the previous single-state Bayesian estimates from
`bayesian_candidates.json`. Keep that file and the historical splits aligned.

The two resistances connect outdoor air to indoor air and indoor air to the
building mass. The two capacities represent effective indoor and mass storage.
The exact 15-minute transition assumes constant inputs during each interval.
Both states start at measured room temperature. Each pump has an independent
log-normal prior with the same hyperparameters. COP is fixed at 3 and internal
heat gain is constant. These assumptions limit physical interpretation.
The fit uses a Student-t composite likelihood downweighted to four effective
observations per day, MAP estimation and approximate Laplace parameter intervals.

The backtest selects one non-overlapping 24-hour window at most per local day,
starting before 06:00, within the reviewed seasonal splits above. It requires all
96 nonnegative power inputs, at least 18 measured temperature targets and a
measured final target. Indoor observations are rounded up to quarter-hour bins.
Outdoor observations are carried forward for at most seven 15-minute steps.
Time steps use UTC to preserve elapsed time through daylight saving changes.
Only the initial indoor reading is available to the simulation. Recorded weather
and electrical power isolate thermal response from forecast and dispatch error.
Daily MAEs receive equal weight. Six-hour breakdowns pool available observations.
Paired bootstrap intervals resample complete days and ignore correlation between
days. The fitted models are for offline review before any change to live control.

### Historical DAM backtest

Run `python scripts/backtest_dam.py` from this directory after both calibration
scripts. It writes daily comparisons and exclusions under `data/backtest`.
The exchange workbooks are cached in its dam subdirectory. The script uses v01
Mainland Greece MCP data from HEnEx, indexed by delivery sequence in CET/CEST
and converted to Athens time. No price interpolation or fallback is used.
The solver sees the Open-Meteo previous-day hourly forecast at the configured
pilot location, interpolated to 15 minutes. Each local midnight starts a new
simulation with the last indoor measurement up to an hour old. Clock-change
days, incomplete weather, missing starts and incomplete or negative meter
days are excluded. Costs are wholesale energy only.

The four planner labels are curve (unoptimised weather compensation), current
(service defaults), 2R2C (new thermal model only) and site_2R2C (new thermal
and site power candidates). The latter uses continuous power for HP 3 and
probabilistic ON/OFF for HP 2 and HP 4. Every schedule is replayed with measured
outdoor temperature under three alternative assumptions. The rc2 evaluator
uses new thermal and service power, legacy uses both service models, and
site_power uses new thermal and candidate power. Compare planners within one
evaluator only. Never sum the repeated meter references across scenarios.

Comfort totals include all excursions beyond the 19–23 °C limits with the
configured tolerance, even when unavoidable. Preheating requires extra draw
above 0.01 kWh in the preceding two hours, a temperature lift above 0.01 °C
at peak start and at least 0.01 kWh reduction during the peak, all relative
to the heating curve. The peak is the highest-priced consecutive two-hour
window starting at or after 02:00, allowing a full lead-in. Each day is
independent. Results are simulations, not measured savings.

### Stateful binary dispatch and end-of-day heat reserve

The explicit 96-slot simulation mode of `POST /optimize/dispatch` uses dedicated meter fits for HP 2,
3 and 4. The existing `/optimize` endpoint remains the setpoint-only comparator.
The new endpoint never sends commands. A separate verified enable interface is
required to implement OFF. Passing the water temperature alone will not do so.

Run in the service directory with dependencies from requirements.txt.

```sh
python scripts/fit_dispatch.py
python scripts/backtest_dispatch.py
python -m pytest -q
```

The first command replaces the local candidate file `data/calibration/dispatch.json`.
The second uses the same dates, price workbooks, local clock, archived weather and
filters as the historical DAM replay above. It writes `dispatch_daily.csv`,
`dispatch_trace.csv` and `dispatch_excluded.csv` in `data/backtest`.

Example with 96 quarter-hour values in input order. Substitute the current state,
weather and EUR/kWh prices for the target day.

```python
import requests

body = dict(heatpump_id=4, initial=dict(air=21, mass=21, on=False, elapsed=4),
            outdoor_c=[5.0]*96, price_eur_per_kwh=[0.1]*48 + [0.25]*48)
r = requests.post("http://localhost:8000/optimize/dispatch", json=body, timeout=15)
r.raise_for_status()
plan = r.json()
print(plan["compressor_on"], plan["end_state"], plan["shortfall_kwh_th"])
```

State temperatures are in °C. Elapsed is the consecutive number of quarter-hours
in the current ON/OFF state. Supply temperatures apply only during ON intervals.
The endpoint returns projected end state. Use updated measurements where available.
A time-limited feasible solution is flagged with solver_status and mip_gap.

Electrical calibration uses the training window only. Two power clusters estimate
low-state consumption and an activity threshold. A constrained regression predicts
active power from outdoor and supply temperature. A logistic model estimates duty
for the existing setpoint-only schedules. These states are inferred from 15-minute
averages. They are not verified compressor telemetry. The low-state mean is billed
in both modes. Only incremental power heats the refitted 2R2C model.
The effective COP is fixed at three. HP 2 still has negative holdout power R².

The MILP selects ON/OFF blocks at the controller hold resolution, with the
site weather-compensation curve supplying water temperatures. Default minimum
ON/OFF times are four slots each and at most eight starts per day. Elapsed time
carries across midnight. Comfort deviations incur a penalty of €100 per degree-hour.
The capacity-weighted mean of room and fabric temperature at midnight must be
at least its initial value clipped to the range 19–21 °C under default settings.
Only a physically unreachable target is relaxed, to the level reached by heating
continuously after any remaining lockout. Weather errors can still cause shortfalls.
The reserve prevents deliberate depletion below that target and allows surplus heat
above the midpoint to dissipate.

The replay compares curve, current, binary without reserve, and reserve. Every
policy uses the same fitted electrical and thermal evaluator. Each uninterrupted
segment starts at measured room temperature, equal assumed fabric temperature and
OFF with lockout complete. Subsequent days carry each policy's own simulated air,
mass and, for binary policies, compressor state. Gaps start new segments.
Preheating is assessed relative to a heating-curve replay from the same start
each day. Metered costs and kWh repeat across scenarios and should be counted once.
Deficit columns show the storage gap to the same target even if reserve is disabled.
The trace includes both binary policies. These are model comparisons, not evidence
of savings delivered on site. Do not compare totals to the older independent-day
replay without accounting for the changed evaluator and state handling.
