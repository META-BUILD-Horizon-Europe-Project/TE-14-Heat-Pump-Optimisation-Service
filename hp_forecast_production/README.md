# Heat pump optimisation service · TE-14

API **1.9.0** produces advisory schedules for HP 2, HP 3 and HP 4. Every 15 minutes,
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

Run commands from `hp_forecast_production/`. Copy `.env.example` to `.env` on first install, set the pilot credentials and ensure the following files are available before building the image.

- `data/calibration/dispatch.json` contains electrical and thermal fits.
- `data/calibration/baseline_hp2.pt`, `baseline_hp3.pt` and `baseline_hp4.pt` contain the per-pump Mamba weights.
- The original day-ahead endpoints use separate artefacts in `data/models/`.

Restore the matching dispatch and three baseline files from this release as a set.
The legacy fitting scripts overwrite live files. Use the isolated recalibration procedure below.

```sh
docker compose up -d --build
docker compose ps
curl --fail-with-body http://localhost:8000/health
```

For the tested Python 3.10 Linux ARM64 dependency versions, use `requirements-linux-arm64.lock`
in place of `requirements.txt` in a clean build directory. The standard Dockerfile uses compatible
version ranges for portability. The base image and OS packages can change between builds.
Only deploy on a trusted network. Keep the generated key, meter history and logs outside Git.

For local development, create a Python environment and run the API in one terminal.
Start `python -m src.mpc_worker` in a second terminal with the same environment.
Export any custom `MPC_API_KEY` and `MPC_METER_TIMEZONE` in both terminals.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m uvicorn src.api.main:app --port 8000
```

## Read a schedule for manual use

Open [Swagger](http://localhost:8000/docs), choose **Optimization → GET /optimize/schedule**,
select **Try it out**, enter the private `X-MPC-Key` and select **Execute**.
Expand `schedules`, choose a pump, then open `intervals` for every quarter-hour or `periods` for the grouped view. For one pump use
`GET /optimize/schedule/{heatpump_id}` with ID 2, 3 or 4.
Both routes default to the cached HEnEx worker plan. Select `controller=rooms` for a fresh room-aware calculation. Neither route sends commands or changes pump settings.

| Example period (Athens time) | Recommendation |
|---|---|
| 18:00–19:00 | ON · 35 °C supply water |
| 19:00–19:30 | ON · 36 °C supply water |
| 19:30–21:00 | OFF |

A temperature change starts a new ON period. Adjacent OFF slots merge even if the underlying
heating curve changes. OFF has `supply_c: null` and requires separate enable/disable control.
The temperature is a heating-curve recommendation for water leaving the pump, not the room
thermostat setting. The unit may still cycle under its own controller.

**Check `valid_until` before using the advice.** The first period begins at the current
quarter-hour boundary, which may have already passed. Refresh at the next quarter-hour even
when that period extends further. Later periods through midnight are provisional. Always
read the pump's `warnings` and `summary.status`.

```sh
# Run from the service folder. Set MPC_API_KEY first if you configured your own key.
key="${MPC_API_KEY:-$(cat data/mpc/api.key)}"
curl --fail-with-body -H "X-MPC-Key: $key" http://localhost:8000/optimize/schedule
curl --fail-with-body -H "X-MPC-Key: $key" http://localhost:8000/optimize/schedule/3
```

The single-pump response includes `heatpump_id`, `advisory_only`, `timezone`, `valid_until`,
`price_source`, `summary`, `warnings`, `analysis`, `intervals` and `periods`. One example period is shown below.

```json
{
  "start": "2026-12-17T18:00:00+02:00",
  "end": "2026-12-17T19:00:00+02:00",
  "state": "ON",
  "supply_c": 35,
  "duration_minutes": 60,
  "label": "18:00–19:00 · ON · 35 °C"
}
```

Starts are inclusive and ends exclusive. Use the ISO timestamps for dates and UTC offsets,
especially at midnight and clock changes. The all-pump response has `advisory_only: true`,
a `schedules` list of these pump responses and an `unavailable` list with pump IDs and reasons.
Missing or expired advice is omitted. HTTP 503 means no requested pump has a usable schedule.
When available, a 503 includes the latest worker failure for this quarter-hour. Never apply an expired plan.
An invalid key returns 401 and an unsupported integer pump ID returns 400.

### Room-aware advisory schedules

In [Swagger](http://localhost:8000/docs), choose **GET /optimize/schedule**, select **Try it out**, set `controller` to `rooms`, enter the private `X-MPC-Key` and execute. Use `GET /optimize/schedule/3?controller=rooms` to inspect HP 3 alone. IDs 2 and 4 work identically. Both views include `intervals` and `periods` through Athens midnight. Refresh at `valid_until`. Only the first quarter-hour is current advice.

- `current` is the default v1.8 control logic, served from the HEnEx worker cache. Mamba remains the normal-operation forecast baseline.
- `rooms` recomputes on demand. It never replaces a worker plan. The actuator rejects a plan containing `room_control`. Both Compose services have physical control disabled.
- Check `analysis.rooms` for current temperatures, ages, missing probes and conflicting slots. Check `analysis.meter_state` for inferred activity. Each interval shows `coldest_room_c`, `warmest_room_c` and `comfort_margin_c`. These are estimates for recently reporting probes only. A missing probe or conflicting targets require a manual room check.
- Each probe contributes its latest 5–40 °C reading up to 90 minutes old. The model propagates each room's difference from the mean through the building's 2R2C response with shared thermal mass. One compressor serves all rooms. The solver penalises the worst buffered violation each quarter-hour. These soft limits cannot guarantee comfort or independently regulate rooms.
- The margin uses the October–November 80th percentile absolute two-hour change error (0.186, 0.503 and 0.323 °C for HP 2, 3 and 4). Multiply by the square root of (oldest reading age plus forecast lead) divided by 120 minutes, then clamp to 0.10–0.85 °C. This is a heuristic allowance.
- Shelly power above the calibrated threshold indicates activity. Inactivity requires two consecutive completed quarters at or below the midpoint between idle and threshold. Ambiguous readings retain the prior estimate with an uncertainty warning. HP 2 uses magnitude for reversed polarity. Pump status and standby power cannot prove compressor operation.

### Rolling comparison, 1–16 December 2026

All times use Europe/Athens. Each policy re-solves the remaining day at every quarter-hour and uses only its first decision. Historical HEnEx MCP is in EUR/kWh. Costs exclude retail charges. Historical Open-Meteo weather proxies the forecast available at decision time, so forecast uncertainty is understated. These are retrospective diagnostics on the pilot data, with no field actuation or verified savings.

**Recorded-feedback replay.** All three Shelly series cover 1,536 quarters each. Netatmo typically reported hourly. Decisions use completed power intervals and readings timestamped by the decision, without looking ahead or assuming a new indoor measurement every quarter. The two policies produced advice on the same 2,259 of 4,608 pump intervals. The other 2,349 were blocked by indoor history gaps (2,044) or stale readings (305). No solver failed on accepted intervals. Each replay decision returns to actual historical operation at the next step, so the partial totals cannot indicate achievable savings.

| HP | Actual energy / HEnEx cost, full period | Paired decisions | Current → rooms cost of paired actions |
|---|---|---:|---:|
| 2 | 78.91 kWh / €22.33 | 771 | €10.17 → €10.67 |
| 3 | 139.36 kWh / €40.13 | 605 | €11.11 → €10.15 |
| 4 | 406.23 kWh / €113.79 | 883 | €25.11 → €17.79 |

**Continuous simulation.** To assess actions that change later temperatures, carry compressor state, minimum run times and thermal state across all 16 days. Reset daily start counts at midnight. After each decision, propagate the 2R2C temperature difference driven by simulated versus metered heating power. Add this difference to available recorded room temperatures. During gaps simulate forward even when live advice would be withheld. The same model estimates policy effects and optimises actions, so this scenario needs independent field validation.

| HP | Cost € | Energy kWh | ON hours | Starts | Cold hours | Hot hours | Hours assessed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 18.33 → 18.33 | 64.05 → 64.05 | 0 → 0 | 0 → 0 | 0 → 0 | 318 → 318 | 345.25 |
| 3 | 32.18 → 35.97 | 117.00 → 125.02 | 278 → 311.75 | 47 → 45 | 306 → 300.25 | 68.25 → 89 | 363.25 |
| 4 | 89.34 → 89.41 | 382.22 → 377.75 | 186 → 183 | 53 → 56 | 11.25 → 7 | 16 → 5.75 | 366.50 |

Arrows compare current → rooms. Count a quarter if any available end-of-interval room estimate is below 19 °C or above 23 °C, with no tolerance. Both can occur simultaneously. Exclude quarters without room data. The final midnight is outside the input grid. Estimated cumulative midnight reserve deficits in kWh thermal were 0 → 0, 26.51 → 24.67 and 7.62 → 16.20 respectively. HP 3 had 6 → 13 time-limited feasible solutions. Repeated runs may vary slightly.

**Decision.** Keep the current controller as default. Continuous cost rose €139.85 → €143.71 and energy rose 563.27 → 566.83 kWh. Reinitialising from measurements every midnight instead gave €93.17 → €98.69, demonstrating sensitivity to state assumptions. HP 2 had only one reporting probe and modelled standby consumption even when OFF. Restore the second probe before relying on extended OFF periods. HP 3 reduced cold severity but increased overheating. Check probe locations, zoning and compressor telemetry with the pilot operator. HP 4 improved both comfort counts, but the midnight reserve deficit increased.

**Other heat sources.** Adding shortwave radiation to a regression on two-hour temperature-change residuals gave December MAE of 0.219 → 0.227 °C (HP 2), 0.478 → 0.284 °C (HP 3) and 0.266 → 0.239 °C (HP 4). Diagnostics used 132, 156 and 147 December windows with same-probe observations near each endpoint, after fitting on October–November. Solar association does not establish a causal gain. No temperature rise above 0.5 °C was seen in 13, 0 and 32 dark low-power windows respectively. HP 3 had no eligible evidence. Independent heater metering or operating logs are needed to distinguish auxiliary heating and occupancy. No solar or auxiliary heat credit is used for control.

Run from the service directory with pilot credentials, network access and a new output directory.

```bash
python -m scripts.rolling_replay --output data/backtest/rolling-dec16 --workers 4
```

The fixed-period run writes `comparison.csv`, `evidence.json` and daily traces. Plain filenames represent recorded-feedback decisions, `closed_` resets daily and `continuous_` carries state. Trace times are UTC. Power and meter values are kW. Multiply by 0.25 h and the interval price for cost. Blank replay actions indicate unavailable advice. A zero is an actual OFF recommendation. Keep pilot traces private.

### Detailed intervals and explanations

Both GET routes return both views in the same response. Each `intervals` entry covers
15 minutes. A 13:15 plan has 43 entries through midnight even if `periods` has only one.
The first entry covers the entire current quarter-hour, including elapsed minutes.
Here is the first HP 4 interval from December 17, 2026, rounded for display.

```json
{
  "start": "2026-12-17T13:15:00+02:00",
  "end": "2026-12-17T13:30:00+02:00",
  "state": "OFF",
  "supply_c": null,
  "indoor_end_c": 22.0591,
  "outdoor_c": 8.125,
  "price_eur_per_kwh": 0.21022,
  "power_kw": 0.06874,
  "energy_kwh": 0.017185,
  "cost_eur": 0.003613,
  "reason": "No heating needed to meet the modelled lower limit and midnight reserve."
}
```

`indoor_end_c` is predicted air temperature at the end of the interval. `indoor_observed_at`
dates the initial sensor observation. `energy_kwh` is average electrical kW × 0.25 h,
including standby. Multiply by `price_eur_per_kwh` to obtain wholesale `cost_eur`.
The API verifies the energy and cost sums against `summary` before serving the schedule.

`reason` describes relevant conditions such as minimum run/rest, exhausted starts, heating
need or the price relative to the remaining intervals. It is an interpretation of the plan.
It does not prove a unique solver motive. `analysis` shows starting air and thermal mass
temperatures, the comfort range, predicted extremes, cold/hot hours and reserve shortfall.
The continuous-OFF comparison starts from the same state and uses the same weather.
It may violate real equipment constraints. The midnight reserve uses the heat-capacity-weighted
mean of air and mass. It is separate from the air-temperature comfort limit.
A long OFF period triggers a warning. A spread of at least 1 °C in the latest Netatmo bin
also triggers a warning on newly computed plans. Review individual rooms and refresh the plan.

### Cooling check for the 13:15 Athens schedule, 17 December 2026

All 43 prices were positive (€0.20000–0.43877/kWh). With no starts required, each building
retained enough modelled heat to exceed its 21 °C midnight reserve. None fell below 19 °C.
HP 2 was already warm. All 10.75 hours were predicted above 23 °C even with heating disabled.
A heating-only controller cannot remove that excess heat.

| Pump | Initial air | Midnight air | Weighted midnight | Standby kWh | Cost |
|---|---:|---:|---:|---:|---:|
| HP 2 | 23.60 °C | 23.57 °C | 23.92 °C | 1.793 | €0.60 |
| HP 3 | 22.75 °C | 20.33 °C | 21.32 °C | 1.421 | €0.48 |
| HP 4 | 22.10 °C | 20.47 °C | 21.16 °C | 0.739 | €0.25 |

Run `python -m scripts.validate_cooling` from the service folder. It reads Shelly power,
Netatmo observations and Open-Meteo weather. Results go to `data/backtest/cooling/`.
The script compares 2, 4 and 10.75 hour windows (±30 min) using matched room sensors
at both endpoints, with no interpolation of endpoint temperatures. It estimates initial mass
from prior observations only. Windows do not overlap within a period, threshold and horizon.
The main test requires complete meter coverage at or below each pump's compressor threshold.
The sensitivity test lowers this threshold to halfway between idle and active threshold.
Positive rates mean cooling. The results below pool 1 Dec 2025–30 Mar 2026 and 1 Oct–16 Dec 2026
for windows close to 10.75 hours with mean outdoor temperature from 2.8 to 8.8 °C.

| Pump | Windows | Measured °C/h | Predicted °C/h | Mean absolute endpoint error |
|---|---:|---:|---:|---:|
| HP 2 | 23 | 0.025 | 0.010 | 0.53 °C |
| HP 3 | 7 | 0.064 | 0.108 | 0.91 °C |
| HP 4 | 4 | 0.133 | 0.134 | 0.33 °C |

Only HP 2 had comparable long windows on 1–16 December 2026 (11, falling to one at the
stricter threshold). One HP 3 window ended at 18.80 °C against a predicted 19.96 °C.
The two latest HP 3 readings in the 13:15 snapshot were 20.7 and 24.8 °C.
HP 4 had only four long matches, averaging 8.0 °C outdoors versus the plan's 5.8 °C.
Low electrical power infers compressor inactivity. It cannot rule out partial operation,
other heating or solar gains. These periods overlap fitting and model selection. This is
a retrospective check, not a guarantee of comfort or measured savings.

## Live MPC requests

| Request | Behaviour |
|---|---|
| `GET /optimize/schedule` | Read detailed and grouped advisory schedules for HP 2, 3 and 4 |
| `GET /optimize/schedule/{heatpump_id}` | Read detailed and grouped advisory schedules for one pump |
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
coverage, or a daylight-saving changeover day, returns 503. Set `ZENITH_USERNAME` and `ZENITH_PASSWORD` in `.env`.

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
constant. The midnight reserve anchor requires a real observation near midnight.
The mass estimator normally holds observations for up to eight missing 15-minute slots.
For manual advice it can bridge one longer internal gap with linear interpolation when
the bounding quarter-hour bins are at most four hours apart and their means differ by
at most 0.5 °C. These are engineering limits for the estimator. They do not establish
the actual room temperature during the gap. The latest air reading must still be fresh.
The dispatch response includes `mass_history_gap` and both views include a warning.
The actuator rejects the interpolated plan. Longer, multiple extended or unstable gaps
block advice. The separate historical comparison keeps its original coverage rules. No future
room readings or predicted compressor states are treated as measurements.
Compressor starts, lockouts and remaining start budget follow observed feedback.
ON/OFF decisions can change each quarter-hour subject to minimum run/rest
durations. Supply temperatures are recommendations for ON periods only.

### Actuation: from advice to Daikin commands

`src/actuator.py` translates the worker's cached `next_action` into commands for the pilot gateway API
(TE-12, which wraps the Daikin Onecta cloud). Both Compose services force **ACTUATOR_MODE=off** regardless of `.env`. The worker skips actuation and manual requests only simulate changes.

| Advice | Commands sent (only on change) |
|---|---|
| ON with `supply_c` | `POST /gateway/{gw}/temp/{supply_c}/mode/heating`, then `POST /gateway/{gw}/status/on` |
| OFF | `POST /gateway/{gw}/status/off` |

The gateway id is the pilot database `model_id` of the heat pump (or `ACTUATOR_GATEWAYS`). In live mode a
per-pump lock serialises the worker and manual requests. The gateway must report the requested status
and, when commanded, a finite leaving-water temperature within 0.5 °C. Failed and uncertain attempts
consume the budget and trigger a five-minute backoff before the next eligible attempt. An OFF
request reserves two calls for recovery. A process failure can still prevent recovery.

| Variable | Default | Meaning |
|---|---|---|
| `ACTUATOR_MODE` | `off` | `off`: the worker never actuates. `dry_run`: the worker logs what it would send. `live`: the worker sends. |
| `ACTUATOR_MAX_CALLS_PER_DAY` | `120` | Live pilot calls per pump per Athens day, including read-backs. The Daikin cloud is rate limited, so confirm the real limit. |
| `ACTUATOR_ALLOW_EXPERIMENTAL` | `false` | HP 2 and plans with `summary.status = experimental` are never actuated unless `true`. |
| `ACTUATOR_GATEWAYS` | unset | Optional JSON such as `{"3":"<gateway id>"}` to override the lookup. |

A missing or expired plan cannot trigger a new schedule. In live mode an earlier confirmed or
uncertain OFF may trigger an ON recovery attempt, subject to budget, HP 2 restrictions and backoff.
Note that "ON" means the unit is enabled with a setpoint. It still modulates and
cycles by itself. The setpoint only takes effect if the unit uses leaving-water-temperature control, so
check `/gateway/{gw}/setup/status/` per unit first. Every decision is appended to
`data/mpc/actuator_log.jsonl` (gateway ids are masked).

| Request | Behaviour |
|---|---|
| `POST /actuator/{heatpump_id}/run` | One step. `dry_run=true` by default. Sends only if `ACTUATOR_MODE=live` **and** `dry_run=false`. |
| `GET /actuator/{heatpump_id}/status` | Configuration and the last state the actuator believes it sent. Local only. |

Use this dry run to inspect the proposed commands. The gateway lookup needs pilot access.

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

Both rolling and seasonal forecasts blend the v1.5 Mamba with a Mamba trained to predict
deviations from recent mean load. The load level averages the preceding 24-hour and 72-hour
means over available valid samples. All 16 most recent quarter-hours are required.
Inputs stop before the forecast origin. The table shows December 1–16 midnight forecasts.
The live response exposes these historical metrics under `summary.baseline_validation`.

| Pump | Building | Shelly meter | Power MAE | R² |
|---|---|---|---|---|
| HP 2 | 3 | 2 | 62 W | −0.026 |
| HP 3 | 6 | 8 | 52 W | −0.180 |
| HP 4 | 7 | 10 | 704 W | 0.169 |

A `forecast` status means the calculation completed. It does not guarantee accuracy.
HP 2 and models with nonpositive validation R² receive `experimental` status.
For HP 2 only, live inference uses the magnitude of dedicated-meter power from
29 April 2026 at 13:45 Athens time following a reported polarity reversal.
Raw readings retain their signs. Both signs occur on the same day. Verify the meter
against a known load before relying on HP 2 recommendations. Historical calibration
scripts predating v1.6 retain their original data filters.

### Reproducing the v1.6 comparison

Run `python -m scripts.refit_pilot data/backtest/refit-v16` from the service checkout with pilot access.
Choose a new destination. The script writes candidate checkpoints and `comparison.json` there.
It leaves active files unchanged. The v1.5 reference set is in `data/calibration/reference_v15/`.
Reverting requires restoring all four reference files together and restarting the API and worker.

The residual model trains on 6-hourly origins in October through 16 November 2026.
November 17–30 determines the epoch, residual scale and blend weights. The Bayesian 2R2C update
uses the previous fit as a log-normal prior and robust one-day and overlapping seven-day errors.
It uses October–November observations for all sites and 120 additional cold-season calendar days
starting December 1, 2025 for HP 3. COP stays at 3 and the electrical model stays fixed.
Shelly uses Athens timestamps and the HP 2 polarity correction. Netatmo readings are averaged
within quarter-hour buckets. Thermal errors use measured power and observed temperature targets.
Daily runs reset both thermal states from the latest available measurement at midnight.
The continuous check initialises once. Dispatch separately starts at 21 °C and carries state.

| Pump | 24 h temperature MAE, old → new | Continuous MAE, old → new |
|---|---|---|
| HP 2 | 0.581 → 0.336 °C | 3.964 → 1.124 °C |
| HP 3 | 1.102 → 1.098 °C | 1.460 → 1.093 °C |
| HP 4 | 0.520 → 0.493 °C | 0.890 → 0.588 °C |

December 1–16, 2026 informed candidate selection. Treat these retrospective scores as provisional.
The measured reference cost was €176.25. Simulated cost went from €155.67 to €155.17.
Validate on new cold days before relying on predicted comfort, particularly for HP 2 and HP 3.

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

`POST /optimize/winter-season` replays consecutive heating-season days (Oct–Apr) for HP 2, 3 and 4. Both
policies carry separate indoor air and fabric temperatures between consecutive days. Dispatch also
carries compressor state. Each comparison uses the same 96 quarter-hour prices and outdoor values.

* **baseline:** Mamba forecasts a full day from up to 72 hours of history before Athens midnight.
  The 2R2C simulation converts power above idle into heat for an estimate of comfort. Missing history
  or weights exclude the pump-day from both totals. There is no automatic switch to the curve.
* **optimised:** the binary ON/OFF dispatch MILP with the end-of-day heat reserve, using the same
  limits as the live MPC (4-slot minimum ON/OFF, at most 8 starts).

| Request field | Behaviour |
|---|---|
| `baseline` | `mamba` (default) or `heating_curve` for the fitted weather-compensation controller. |
| `start_date`, `end_date` | Default: the last 30 completed days through yesterday (Athens). At most 62 heating days per request. |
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
  -d '{"start_date":"2026-12-01","end_date":"2026-12-04","heatpump_ids":[2,3,4],"include_daily":true}' \
  http://localhost:8000/optimize/winter-season
```

Check `metadata.baseline`, `period.failed_days`, `cost_totals`, `energy_totals`, `comfort` and
`buildings.details`. Select `"baseline":"heating_curve"` to reproduce the previous comparison.
On 1–4 December 2026 HEnEx prices, Mamba estimated €35.92 and 150.73 kWh for all three pumps.
Dispatch estimated €32.74 and 160.91 kWh with zero cold or hot hours. The curve estimated €42.88.
Historical dates can overlap training. HP 4 drove most of the estimated savings.

### Independent historical validation

Use `POST /optimize/winter-season` with `{"start_date":"2026-12-01","end_date":"2026-12-17","include_daily":true}`.
Dates are inclusive in Europe/Athens. Current and future dates go in `period.pending_days`.
An entirely pending request returns HTTP 200 without totals. A single completed day is valid.
If no completed day can be simulated, HTTP 503 includes the available validation and failure reasons.
Clock-change days retain measured energy but are excluded from the fixed 96-slot comparison.

The existing cost and energy totals use the selected baseline (default Mamba) and price source.
The separate `validation` object always values available measurements at HEnEx wholesale prices,
including when a ZENITH schedule is being evaluated. Consult `by_heatpump` for each site.

| Field under validation | Interpretation |
|---|---|
| `measured` | Shelly kWh across valid slots, HEnEx cost across priced slots and both interval counts. HP 2 uses the existing time-bounded polarity correction. |
| `three_way` | Measured, Mamba and optimised energy and cost on identical priced intervals. Positive savings mean dispatch costs less than measured operation. |
| `mamba_validation` | Quarter-hour MAE, RMSE and signed forecast-minus-meter bias in kW, plus R² over all matched predictions in this request, independent of price or solver availability. Null R² indicates missing or constant observations. Fleet scores pool all samples and can obscure poor site accuracy. |
| `measured.netatmo` | Latest Netatmo reading at interval end, up to 75 minutes old. Direct interval count, covered hours and unknown hours are separate. No comfort claim is made for unknown hours. |
| `matched_comfort` | Netatmo and both simulated temperatures compared on common intervals, with the configured tolerance. |
| `by_heatpump[].daily` | Date-keyed validation for each completed day with `include_daily=true`. Inspect `missing_slots` and `forecast_issues` for coverage, history and model problems. |

Historical Mamba predictions use observed weather as a proxy and only pre-midnight meter history.
Meter-based active hours use an electrical threshold and cannot confirm the compressor state.
For HP 3, run `python -m scripts.diagnose_hp3` for the December 1–16 sensitivity study.
It varies the terminal reserve and assumed heat per electrical kWh in memory. It never writes
calibration or gateway commands. Modelled thermal capacity requires pilot verification.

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
Keep `.env` private. Set `ZENITH_USERNAME` and `ZENITH_PASSWORD` for the prediction service.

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
| `benchmark_forecasters.py <mamba_run_dir>` | Offline day-ahead benchmark of the Mamba against slot-mean, yesterday, previous-24 h and gradient-boosting forecasts (reads the notebook's `inputs.csv`) | `data/backtest/forecast_benchmarks/<run>/metrics.csv`, `predictions.csv` |
| `backtest_dam.py` | Historical DAM replay of setpoint planners | `data/backtest/daily.csv`, `exclusions.csv` |
| `backtest_dispatch.py` | Historical replay of curve, current and binary dispatch policies | `data/backtest/dispatch_daily.csv`, `dispatch_trace.csv`, `dispatch_excluded.csv` |

`fit_dispatch.py`, `train_baseline.py` and both backtests reuse the data windows and loaders
from `calibrate_rc2.py`, and `backtest_dispatch.py` reuses helpers from `backtest_dam.py`.
`python -m pytest -q` runs the offline test suite (150 tests, no network or pilot access).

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

Legacy v1.5 reproduction only. Use a disposable checkout to avoid overwriting the deployed thermal models.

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
