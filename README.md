## **General Information and Purpose**

**TE ID & Name:** TE-14 - Demand Response, Grid interaction & Flexibility Planning (Heat Pump Optimisation Service), API version 1.9.0

For setup, credentials and examples see the [service guide](hp_forecast_production/README.md).

**Description and purpose:** A **model predictive control (MPC)** service that decides, every **15 minutes**, whether each heat-pump compressor should be **ON or OFF from the current interval until midnight (Europe/Athens)**, and at which supply-water temperature while ON, for **HP 2, HP 3 and HP 4**. The service **minimises the heat-pump electricity cost** (sum of kW × 0.25 h × price) at the published **HEnEx Mainland Greece day-ahead market clearing prices (MCP)**, or at **ZENITH price predictions** on request, while **enforcing** indoor comfort (19-23 °C by default), compressor limits (minimum 4 intervals ON and OFF, at most 8 starts per day) and an **end-of-day heat reserve** so that the building is not left depleted at midnight. A per-pump **Mamba** model forecasts what the same pump would consume under normal operation, which gives a forecast cost saving at identical prices.

The service is **advisory by default**: only `next_action` applies to the current interval, and only until `valid_until`. An **actuator** can turn the advice into Daikin commands through the pilot gateway API (TE-12). Both Compose containers force **ACTUATOR_MODE=off**. Manual actuator requests can only simulate commands in this deployment. The original **day-ahead setpoint planner** (`/optimize`) and an offline **season replay** (`/optimize/winter-season`) are kept for analysis. Domestic hot water is not modelled.

The system runs as two containers sharing one data volume: the **API** (FastAPI) and the **MPC worker**, which recomputes the plans at every quarter-hour boundary and optionally calls the actuator.

**Lead partner/Contact Information:**

- Lead (TE-14): **ZENITH**.
- Optimisation methodology & implementation: **ICCS**.

**Target Front Runners/Pilots:** FR4 - **Greece** (Greek pilot): HP 2 (building 3), HP 3 (building 6), HP 4 (building 7)


## **Functional Requirements**

- **Rolling MPC Schedule:** Every quarter-hour, compute an ON/OFF compressor plan with supply temperatures from the current interval to Athens midnight (96 intervals, or 92/100 on clock-change days) using current prices, weather and the measured building state. Only the first interval is advised for action.
- **State Estimation from Measurements:** Infer indoor air temperature (Netatmo, at most 90 min old), building fabric temperature (estimated from 48 h of room data and a fitted time constant) and the compressor state, run time and starts today (from the dedicated Shelly meter). A verified controller state can be supplied per request instead.
- **Comfort & Heat-Reserve Enforcement:** Keep indoor air within the comfort band, with a high penalty for violations, and require the stored heat at midnight to reach a target derived from the observed state.
- **Plant Constraint Handling:** Minimum ON and OFF time (4 intervals each), at most 8 starts per day, lockouts carried across midnight, start budget from observed starts.
- **Cost Minimisation:** Minimise the sum of electrical energy × price, as a mixed-integer programme on a calibrated 2R2C thermal model and per-pump electrical fit. Prices are HEnEx MCP by default or ZENITH predictions with the `zenith` flag. No synthetic price profile is ever substituted.
- **Baseline & Savings Forecast:** Forecast normal operation with a per-pump Mamba model and report baseline cost, optimised cost and estimated saving at the same prices. Flag results as `forecast`, `experimental` (HP 2 or R² ≤ 0) or `unavailable`.
- **Advisory & Automatic Modes:** Publish plans for human/EMS approval, or let the actuator send commands to the Daikin heat pump through the TE-12 gateway API. The actuator is dry-run by default, sends only changes, verifies every command by read-back, and never actuates HP 2 or experimental plans unless explicitly allowed.
- **Fail-safe Operation:** Return 503 instead of a stale or partial plan. Only in live mode, attempt to restore ON after a confirmed or uncertain OFF if the plan becomes unavailable. Apply a daily command budget and back off after unverified commands.
- **Offline Analysis:** Day-ahead setpoint planner, and a chronological season replay comparing per-pump Mamba forecasts (default) or the weather-compensation curve with binary dispatch.
- **Calibration & Validation:** Scripts to fit the dispatch model (2R2C and electrical), train the per-pump baselines, run Bayesian calibration and replay historical days against published prices.
- **KPI & Compliance Reporting:** Expected € saving, energy, compressor starts, cold and hot hours, reserve shortfall, solver status and optimality gap, and an audit log of every actuator decision.

## **Non-Functional Requirements**

- **Performance:**
- MILP solve limited to **3 s** per plan; the three pumps are planned in parallel at each quarter-hour boundary.
- Reading the cached plan (`GET /optimize/dispatch/{id}`) is a local file read.
- Season replay limited to **62 heating days** per request.
- **Reliability and Availability:**
- The worker retries unavailable pumps every **15 s** for the first 90 s of a quarter-hour, then every 2 min; plans are written atomically and expire at `valid_until`.
- The worker container reports healthy while a plan file was updated within the last 20 minutes; both containers restart automatically.
- Fallbacks: an expired or missing plan is never reused (503); physical recovery is disabled in this deployment, and baseline control is the unit's own control.
- **Security (authentication, authorisation, data encryption, data privacy):**
- **Authentication:** `X-MPC-Key` header for the live MPC and actuator endpoints (constant-time comparison; key from `MPC_API_KEY` or a generated file with mode 0600). The pilot API uses HTTP Basic authentication.
- **Authorisation:** One shared key. The original day-ahead routes have no authentication and CORS is open, so the service must run on a trusted network or behind an authenticated TLS gateway.
- **Encryption:** TLS is not terminated by the service; use a gateway. Responses of live endpoints are sent with `Cache-Control: no-store`.
- **Privacy:** Operational telemetry only (temperatures, power, prices). No personal data. Gateway identifiers are masked in responses and logs.

## **Service Interfaces**

#### **API Endpoints**

Interactive documentation with the full description of every endpoint is served at `/docs` (Swagger UI). The live MPC, actuator and season-replay endpoints are specified below. Supporting endpoints: `GET /` and `GET /health` (service and dependency health), `POST /prices` (ZENITH price predictions for a day), `POST /forecasts/weather` (outdoor temperature, Open-Meteo), `POST /forecasts/power` (day-ahead Mamba power forecast), `POST /optimize` (original day-ahead setpoint planner, `?format=csv` for a table), `POST /model/load` (reload models).

### Detailed and grouped schedules for manual use

Use **GET `/optimize/schedule`** for HP 2, 3 and 4 together, or **GET `/optimize/schedule/{heatpump_id}`** for one pump. Both require the private `X-MPC-Key` header and default to the cached HEnEx plan. They provide advice only. No settings are applied automatically.

For an experimental room-aware calculation use `GET /optimize/schedule?controller=rooms` or append the same query to a single-pump URL. It reports probe ages, missing rooms, predicted extremes, adaptive margins and inferred compressor activity. The worker retains the current controller. In the [16-day rolling comparison](hp_forecast_production/README.md#rolling-comparison-116-december-2026), simulated cost increased from €139.85 to €143.71 and HP 3 overheated more often. Netatmo readings were roughly hourly. Live safeguards permitted advice at 2,259 of 4,608 historical decisions. No pump settings were changed.

Each pump returns `intervals` for every remaining quarter-hour and `periods` for grouped actions. The detailed view includes ON/OFF, supply-water temperature, predicted indoor temperature at interval end, outdoor temperature, HEnEx price, electrical power, energy, cost and a plain-language reason. The `analysis` object shows comfort and reserve diagnostics and the projected effect of leaving heating OFF.

The [cooling validation](hp_forecast_production/README.md#cooling-check-for-the-1315-athens-schedule-17-december-2026) found limited evidence for extended OFF periods. HP 3 had one historical case below the 19 °C lower limit despite a warmer prediction. Check individual rooms and refresh the advice every quarter-hour. Predicted savings require pilot verification.

The user sees periods such as **18:00–19:00 · ON · 35 °C** and **19:00–20:30 · OFF**.
The temperature is the recommended supply-water temperature from the heating curve. A change in that value starts a new ON period. OFF has no temperature. Confirm which settings the pilot controller exposes before applying a recommendation manually.

Read `periods[].label` for display, `start` and `end` for local timestamps and `valid_until` for the next refresh. The schedule covers the current quarter-hour through Athens midnight and can change every 15 minutes. The combined response lists usable pumps under `schedules` and missing pumps under `unavailable`. If none are available, the API returns 503. Check the latest worker reason and the Netatmo history. The service flags limited interpolation for building mass estimation in `warnings` and restricts those plans to manual advice. See the [request examples and response fields](hp_forecast_production/README.md#read-a-schedule-for-manual-use).

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 1&nbsp;</strong></p></th><th><p><strong>Get Live MPC Advice</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/optimize/dispatch/{heatpump_id}</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>GET</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Returns the latest unexpired plan computed by the worker at the last quarter-hour boundary: ON/OFF schedule from now to midnight at HEnEx prices, with the forecast cost against normal operation. With <code>zenith=true</code> the plan is computed on demand with ZENITH price predictions and the cached plan is left untouched. Advisory only.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>X-MPC-Key: &lt;private key&gt;</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>heatpump_id (path, required): 2, 3 or 4</li><li>zenith (query, optional, default false): recalculate now with ZENITH prices</li></ul></td></tr><tr><td><p><strong>Request</strong><br><strong>Example</strong></p></td><td><pre>GET /optimize/dispatch/3
X-MPC-Key: &lt;key&gt;</pre></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>next_action (object): on (bool), supply_c (°C, null when OFF). The only part to act on now</li><li>valid_until, requested_at (ISO-8601), indoor_observed_at</li><li>timestamps, compressor_on, supply_c, power_kw, air_c, mass_c, price_eur_per_kwh, outdoor_c, baseline_power_kw (arrays per interval; air_c and mass_c are temperatures at the end of each interval)</li><li>initial (object): air, mass, on, elapsed; starts_used, starts</li><li>summary (object): baseline, baseline_cost_eur, optimized_cost_eur, baseline_energy_kwh, optimized_energy_kwh, estimated_savings_eur, estimated_savings_pct, status (forecast | experimental | unavailable), baseline_validation (n, mae_kw, bias_kw, r2, holdout_start, weather)</li><li>cost_eur, energy_kwh, target_mean_c, shortfall_kwh_th, cold_hours, hot_hours, end_state, solver_status, mip_gap, reserve_enabled</li><li>price_source (HEnEx MCP | ZENITH), warnings (array), advisory_only (true)</li></ul></td></tr><tr><td><p><strong>Response</strong><br><strong>Example</strong></p></td><td><pre>{
  "heatpump_id": 3,
  "advisory_only": true,
  "summary": {
    "baseline": "Mamba",
    "optimized_cost_eur": 0.1212,
    "optimized_energy_kwh": 0.2975,
    "baseline_cost_eur": 0.3130,
    "baseline_energy_kwh": 0.7678,
    "estimated_savings_eur": 0.1919,
    "estimated_savings_pct": 61.3,
    "status": "forecast",
    "baseline_validation": {"n": 7258, "mae_kw": 0.0633, "r2": 0.4225}
  },
  "warnings": ["Advisory only. OFF requires separate compressor control.",
               "State and starts inferred from meter readings in Europe/Athens."],
  "initial": {"air": 21.75, "mass": 20.34, "on": true, "elapsed": 23},
  "starts_used": 3,
  "requested_at": "2026-12-16T19:45:18+00:00",
  "valid_until": "2026-12-16T20:00:00+00:00",
  "timestamps": ["2026-12-16 21:45:00+02:00", "2026-12-16 22:00:00+02:00", "..."],
  "price_source": "HEnEx MCP",
  "price_eur_per_kwh": [0.45239, 0.46314, "..."],
  "next_action": {"on": false, "supply_c": null},
  "compressor_on": [0, 0, 0, 0, 0, 0, 0, 0, 0],
  "supply_c": [36, 36, "..."],
  "power_kw": [0.1322, 0.1322, "..."],
  "air_c": [21.47, 21.21, "..."],
  "end_state": {"air": 20.02, "mass": 20.35, "on": false, "elapsed": 9},
  "starts": 0, "cost_eur": 0.1212, "energy_kwh": 0.2975,
  "target_mean_c": 20.03, "shortfall_kwh_th": 0,
  "solver_status": 0, "mip_gap": 0, "cold_hours": 0, "hot_hours": 0
}</pre></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>401 Unauthorized: {"detail": "Valid X-MPC-Key required"}</li><li>400 Bad Request: {"detail": "Expected heat pump 2, 3 or 4"}</li><li>503 Service Unavailable: {"detail": "No worker result yet"} | "Expired MPC result" | incomplete meter, weather, price or indoor data | ZENITH prices unavailable or clock-change day</li></ul></td></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 2</strong></p></th><th><p><strong>Recalculate Live MPC Now / Simulate a 96-slot Day</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/optimize/dispatch</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>POST</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p><strong>Live mode</strong> (<code>mode: "mpc"</code>): recalculates immediately from current measurements, weather and prices without replacing the worker's cached plan. An optional verified compressor state replaces the meter-inferred state for this request. <strong>Simulation mode</strong> (no <code>mode</code>): plans 96 caller-supplied quarter-hours from an explicit initial state, with caller-supplied temperatures and prices, and no live data.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>Content-Type: application/json</li><li>X-MPC-Key: &lt;private key&gt; (live mode only)</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>Live: mode (string, "mpc"), heatpump_id (2 | 3 | 4), feedback (object, optional): observed_at (ISO-8601 with offset, today, at most 15 min old), on (bool), elapsed (int, completed quarter-hours in this state), starts_today (int); zenith (bool, optional, default false)</li><li>Simulation: heatpump_id (2 | 3 | 4), initial (object): air (°C), mass (°C), on (bool), elapsed (int); outdoor_c (array of 96 floats, °C); price_eur_per_kwh (array of 96 floats)</li></ul></td></tr><tr><td><p><strong>Request</strong><br><strong>Example</strong></p></td><td><pre>{
  "mode": "mpc",
  "heatpump_id": 3,
  "zenith": false,
  "feedback": {
    "observed_at": "2026-12-16T21:45:00+02:00",
    "on": true, "elapsed": 1, "starts_today": 0
  }
}</pre></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>Live: same as Endpoint 1, computed now</li><li>Simulation: heatpump_id, advisory_only, warnings and the plan fields (compressor_on, supply_c, power_kw, air_c, mass_c, end_state, starts, cost_eur, energy_kwh, target_mean_c, shortfall_kwh_th, solver_status, mip_gap, cold_hours, hot_hours) without summary</li></ul></td></tr><tr><td><p><strong>Response</strong><br><strong>Example</strong></p></td><td><pre>{
  "heatpump_id": 3, "advisory_only": true,
  "summary": {"optimized_cost_eur": 0.2019, "baseline_cost_eur": 0.3130,
              "estimated_savings_pct": 35.5, "status": "forecast"},
  "initial": {"air": 21.75, "mass": 20.34, "on": true, "elapsed": 1},
  "starts_used": 0,
  "next_action": {"on": true, "supply_c": 36},
  "compressor_on": [1, 1, 1, 0, 0, 0, 0, 0, 0],
  "valid_until": "2026-12-16T20:00:00+00:00",
  "warnings": ["Advisory only. OFF requires separate compressor control."]
}</pre></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>401 Unauthorized (live mode): {"detail": "Valid X-MPC-Key required"}</li><li>422 Unprocessable Entity: invalid body (unknown field, wrong array length, heatpump_id outside 2-4)</li><li>400 Bad Request (simulation): invalid horizon or non-finite inputs</li><li>503 Service Unavailable: missing meter, weather, price or indoor data; feedback not timezone-aware or current; solver failure</li></ul></td></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 3</strong></p></th><th><p><strong>Apply Advice to a Heat Pump (Actuator)</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/actuator/{heatpump_id}/run</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>POST</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Takes the cached advice and computes the Daikin commands that move the unit from its last known state to the advised state, sending only changes: ON sets the leaving-water setpoint (<code>POST /gateway/{gw}/temp/{supply_c}/mode/heating</code>) then switches on (<code>/status/on</code>); OFF uses <code>/status/off</code>. <strong>Dry-run by default.</strong> Commands are sent only if the service runs with <code>ACTUATOR_MODE=live</code> and the request sets <code>dry_run=false</code>. Each live command sequence is checked from <code>/gateway/{gw}/setup/status/</code> and verified. Nothing is sent for a missing or expired plan, or for HP 2 / experimental plans unless <code>ACTUATOR_ALLOW_EXPERIMENTAL=true</code>. A unit last switched OFF may receive a recovery ON request in live mode if no valid plan exists (failsafe). A daily call budget applies.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>X-MPC-Key: &lt;private key&gt;</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>heatpump_id (path, required): 2, 3 or 4</li><li>dry_run (query, optional, default true)</li></ul></td></tr><tr><td><p><strong>Request</strong><br><strong>Example</strong></p></td><td><pre>POST /actuator/3/run?dry_run=true
X-MPC-Key: &lt;key&gt;</pre></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>heatpump_id, mode (dry_run | live), at (ISO-8601)</li><li>decision: send | noop | blocked | failsafe | unverified | error</li><li>reason (string or null)</li><li>calls (array): command, request, sent (bool), http_status</li><li>verified (bool or null), gateway (masked)</li></ul></td></tr><tr><td><p><strong>Response</strong><br><strong>Example</strong></p></td><td><pre>{
  "heatpump_id": 3,
  "mode": "dry_run",
  "at": "2026-12-16T20:25:01+00:00",
  "decision": "send",
  "reason": null,
  "calls": [
    {"command": "status",
     "request": "POST /gateway/…abc123/status/off",
     "sent": false}
  ],
  "verified": null,
  "gateway": "…abc123"
}</pre></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>401 Unauthorized: {"detail": "Valid X-MPC-Key required"}</li><li>400 Bad Request: {"detail": "Expected heat pump 2, 3 or 4"}</li><li>Failures of the pilot or Daikin API are reported in the body as decision "error" or "unverified" (retried after 5 minutes), not as an HTTP error</li></ul></td></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 4</strong></p></th><th><p><strong>Actuator Status</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/actuator/{heatpump_id}/status</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>GET</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Shows the configured actuator mode, the daily call budget, whether experimental plans may be actuated, and the last state the actuator believes it sent (separately for dry-run and live). Reads local state only; no call to the pilot or Daikin API.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>X-MPC-Key: &lt;private key&gt;</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>heatpump_id (path, required): 2, 3 or 4</li></ul></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>heatpump_id, configured_mode (off | dry_run | live), max_calls_per_day, allow_experimental</li><li>last_dry_run, last_live (objects or null): on, supply_c, at, day, calls, retry_after</li></ul></td></tr><tr><td><p><strong>Response</strong><br><strong>Example</strong></p></td><td><pre>{
  "heatpump_id": 3,
  "configured_mode": "off",
  "max_calls_per_day": 120,
  "allow_experimental": false,
  "last_dry_run": {"on": false, "supply_c": null,
                   "at": "2026-12-16T20:25:01+00:00",
                   "day": "2026-12-16", "calls": 0},
  "last_live": null
}</pre></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>401 Unauthorized</li><li>400 Bad Request (heat pump outside 2-4)</li></ul></td></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 5</strong></p></th><th><p><strong>Season Replay (simulate historical days)</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/optimize/winter-season</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>POST</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Chronological replay of consecutive heating-season days (Oct-Apr) for HP 2, 3 and 4. Compares a daily Mamba power forecast or the heating curve with binary ON/OFF dispatch and end-of-day heat reserve. Both carry separate 2R2C states. Mamba requires 16 completed meter intervals and uses up to 72 hours of preceding readings. Missing Mamba inputs exclude that pump-day from both totals. Prices are HEnEx MCP, or ZENITH predictions with <code>zenith=true</code>. Days without real prices or weather are skipped and listed, never invented. A model comparison, not measured savings.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>Content-Type: application/json</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>start_date, end_date (YYYY-MM-DD, optional): default the last 30 completed days through yesterday; at most 62 heating days</li><li>heatpump_ids (array of 2 | 3 | 4, optional): default all</li><li>tin_initial (°C, optional, default 21): initial air and fabric temperature</li><li>baseline (optional): mamba (default) or heating_curve</li><li>zenith (bool, optional, default false)</li><li>include_daily (bool, optional): per-day table</li><li>comfort_min_c, comfort_max_c: accepted only if equal to the configured band</li></ul></td></tr><tr><td><p><strong>Request</strong><br><strong>Example</strong></p></td><td><pre>{
  "start_date": "2026-12-01",
  "end_date": "2026-12-04",
  "heatpump_ids": [2, 3, 4],
  "zenith": false
}</pre></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>period: dates, days analysed and failed, failed_days (reason per day)</li><li>buildings.details (per pump): totals in kWh and €, total_savings_eur, savings_pct, compressor_starts, compressor_on_hours, cold_hours, hot_hours (baseline and optimised)</li><li>energy_totals, cost_totals, daily_averages_per_building, comfort</li><li>metadata: price_source, runtime_s, warnings</li></ul></td></tr><tr><td><p><strong>Response</strong><br><strong>Example</strong></p></td><td><pre>{
  "period": {"start_date": "2026-12-01", "end_date": "2026-12-04",
             "total_days_analyzed": 12, "total_days_failed": 0,
             "failed_days": {}},
  "buildings": {"heatpump_ids": [2, 3, 4],
    "details": [
      {"heatpump_id": 2, "savings_pct": -20.7, "compressor_starts": 13},
      {"heatpump_id": 3, "savings_pct": 2.6, "compressor_starts": 7},
      {"heatpump_id": 4, "savings_pct": 18.0, "compressor_starts": 12}]},
  "cost_totals": {"baseline_total_eur": 35.92, "optimized_total_eur": 32.74,
                  "total_savings_eur": 3.18, "savings_pct": 8.9},
  "metadata": {"baseline": "mamba", "price_source": "HEnEx Mainland Greece MCP",
               "warnings": ["Model comparison, not measured savings: ..."]}
}</pre></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>400 Bad Request: start not before end, no heating-season days, more than 62 days, unsupported comfort band</li><li>422 Unprocessable Entity: unknown field (for example the removed power_mode) or heat pump outside 2-4</li><li>503 Service Unavailable: no day could be analysed because prices or weather are unavailable (ZENITH history is only available for part of the year)</li></ul></td></tr></tbody></table></div>

#### **UI Mockups (if applicable)**

No dedicated user interface exists yet. The service is operated through the Swagger UI at `/docs` (tags Optimization and Actuation). Proposed views for the HEMS/dashboard, based on the live response:

- **Advisory card:** big ON/OFF badge with supply temperature from `next_action`, countdown to `valid_until`, planned ON/OFF strip for the rest of the day over the price curve, forecast cost against baseline, `warnings`, and **Approve / Snooze / Reject** when the actuator is not automatic.
- **Compliance view:** predicted against measured indoor temperature and power, compressor starts today, actuator decisions (sent, verified, blocked, failsafe), and alerts for any comfort excursion or unverified command.

## **Data Model**

- **Entities and relationships:**
- **Site**(heatpump_id, building_id, latitude, longitude) 1-1 **DispatchModel**(electrical fit, 2R2C thermal parameters) and 1-1 **BaselineModel**(Mamba weights, scale, validation metrics)
- **Plan**(heatpump_id, requested_at, valid_until, price_source) 1-N **Interval**(timestamp, price, outdoor temperature, compressor_on, supply_c, power_kw, air_c, mass_c)
- **Plan** 1-1 **Summary**(baseline and optimised cost and energy, savings, status, baseline_validation)
- **Measurement**(heatpump_id, ts, indoor temperature, meter power) feeds **State**(air, mass, on, elapsed, starts_today); optional **CompressorFeedback**(observed_at, on, elapsed, starts_today)
- **ActuatorState**(heatpump_id, mode, on, supply_c, at, day, calls, retry_after) 1-N **ActuatorLogEntry**(decision, reason, calls, verified)

- **Storage (files on the shared data volume, no database):**
- data/mpc/hp{2,3,4}.json: latest plan per pump, replaced atomically each quarter-hour
- data/mpc/actuator_hp{2,3,4}.json: last sent state per mode, daily call counter and back-off time
- data/mpc/actuator_log.jsonl: append-only audit log of actuator decisions
- data/mpc/api.key (mode 0600) and data/mpc/dam/: access key and cached HEnEx price workbooks
- data/calibration/: dispatch.json (electrical and 2R2C fits), baseline_hp{2,3,4}.pt (per-pump Mamba), candidate and validation reports
- data/models/: models of the original day-ahead API

## **Data Requirements**

| Data Category | Data Description | Source Type | Temporal Granularity | Spatial Scope | Historical Depth | Access Mode |
| --- | --- | --- | --- | --- | --- | --- |
| Day-ahead Prices (default) | HEnEx Mainland Greece MCP, EUR/MWh converted to EUR/kWh | HEnEx published results workbook, cached by delivery day | 15-min (92/96/100 per day) | Country | Current day (live); any published day (replay) | Read-only |
| Day-ahead Prices (zenith flag) | ZENITH day-ahead price predictions | Pilot API historicaldam/predictions | 15-min | Country | Partial since Apr 2026, gaps | Read-only |
| Weather Forecast | Outdoor temperature | Open-Meteo forecast (live) or archive (replay) | hourly → 15-min | Site (Thessaloniki) | 2 days ahead; archive for replay | Read-only |
| Indoor Temperature | Room air temperature | Netatmo via pilot API | Irregular → 15-min mean; reading at most 90 min old | Dwelling | 48 h before the current slot | Read-only |
| HP Electrical Power | Dedicated heat-pump meter (Shelly meters 2, 8, 10 for HP 2, 3, 4) | Shelly via pilot API | 15-min | Dwelling | 6 h before midnight plus 16 intervals for the baseline | Read-only |
| Compressor Feedback (optional) | Verified on/off state, elapsed intervals, starts today | Controller / HEMS, in the request body | Per request | Device | Today | Request body |
| Calibration & Models | Dispatch fit, 2R2C parameters, per-pump Mamba weights | Fitted offline from pilot data (scripts) | n/a | Dwelling | Oct 2025 - Dec 2026 audit windows per pump | Read-only |
| Control Signals | onOffMode and leaving-water-temperature setpoint | Pilot gateway API (TE-12) to Daikin Onecta | Event-based, only on change | Device | n/a | Read-write (actuator) |

## **Integration and Dependencies**

- **External dependencies:** HEnEx day-ahead results (published workbooks); Open-Meteo; ZENITH price predictions through the pilot API.
- **System dependencies:** Pilot data/control API of TE-12 (`metabuild.epu.ntua.gr:8001`): Netatmo and Shelly history, heat-pump sensory data, gateway control. A TE-10 canonical mapping (HeatPump, PriceSignal, EnergyForecast) is planned but not implemented.
- **Third-party integrations:** Daikin Onecta cloud API, reached only through the TE-12 gateway endpoints (`/gateway/{gw}/status/{on|off}`, `/gateway/{gw}/temp/{T}/mode/heating`, `/gateway/{gw}/setup/status/`). The Daikin cloud is rate limited.
- **Edge/Cloud integration:** Docker Compose with two services from one image, `api` and `mpc-worker`, sharing the `data/` volume. Only one worker should own a volume. Configuration through `.env` and environment variables (`MPC_API_KEY`, `MPC_METER_TIMEZONE`, `ACTUATOR_MODE`, `ACTUATOR_MAX_CALLS_PER_DAY`, `ACTUATOR_ALLOW_EXPERIMENTAL`, `ACTUATOR_GATEWAYS`).
- **Data space integration:** Planned: plan and KPI JSON schemas mapped to the TE-10 canonical model for dashboards and FR reporting.

## **Security and Privacy**

- **Data Sensitivity:** Operational telemetry (temperatures, power), prices and plans for pseudonymous heat-pump IDs. No personal data.
- **Access Control:** `X-MPC-Key` for live MPC and actuator endpoints; HTTP Basic authentication towards the pilot API; Daikin credentials stay inside the TE-12 service. The original day-ahead routes are unauthenticated: deploy behind a trusted network or TLS gateway. Actuation is off unless `ACTUATOR_MODE=live`, and each request must also set `dry_run=false`.
- **Audit Logs:** Every actuator decision (sent, noop, blocked, failsafe, unverified, error) is appended to `data/mpc/actuator_log.jsonl` with masked gateway ids; each plan file stores its inputs (initial state, prices, outdoor temperatures), solver status and warnings. Service events are logged to `logs/app.log`.

## **Current Status**

This section summarises the outcomes of the data-driven experimentation conducted with pilot data. All savings are model forecasts or replays, not measured savings.

**Pilot data & models:**

- Three Greek-pilot pumps are covered: HP 2 (building 3), HP 3 (building 6), HP 4 (building 7), each with a dedicated Shelly meter, Netatmo room temperature and its own fitted dispatch model (2R2C thermal model and electrical model).
- Live MPC runs every quarter-hour for all three pumps with HEnEx or ZENITH prices. The service, worker and actuator are implemented and covered by 150 offline tests.
- Metering audit: in building 3 both meters changed sign around 29 April 2026; HP 2 therefore uses meter magnitude after that date and is flagged `experimental`. Building 7's meter stopped reporting negative values on 13 February 2026.

**Independent historical validation (1–16 December 2026)**

The seasonal response includes `validation.three_way` and `validation.by_heatpump`.
Across 4,608 matched quarter-hours, Shelly recorded 624.50 kWh (€176.25 at HEnEx prices).
Mamba forecast 632.23 kWh (€175.34). Dispatch simulated 637.05 kWh (€155.17).
The estimate against the meter is 12.0% lower cost and 2.0% higher energy.

**December 1–16 retrospective comparison (weather proxy, period used to select candidates):**

| Pump | Power MAE | R² | Status |
| --- | --- | --- | --- |
| HP 2 | 62 W | -0.026 | experimental |
| HP 3 | 52 W | -0.180 | experimental |
| HP 4 | 704 W | 0.169 | forecast |

**Results (offline replay, stateful, published HEnEx prices, binary dispatch with reserve):**

- Earlier calibration, heating-curve reference, replay of 44 (HP 2), 69 (HP 3) and 68 (HP 4) days between March and December 2026: model-estimated wholesale cost lower by **22.0 %**, **17.3 %** and **36.2 %** respectively, with energy also lower. Comfort and reserve are evaluated on the same fitted models.
- On 1–4 December 2026 the curve estimated €42.88, Mamba €35.92 and dispatch €32.74. Measured load cost €38.07. HP 2 dispatch exceeded its Mamba baseline by 20.7%.
- Live example (HP 3, 16 December 2026, 21:45): remaining-day forecast cost 0.12 € against 0.31 € for normal operation; the plan switches the compressor OFF for the rest of the day while keeping the room at 20-21.5 °C and meeting the heat reserve.

**Actuation:**

- The actuator has been run in dry-run mode against the real pilot API: it resolved the heat-pump gateway and reported the Daikin call it would make. No command has been sent to a unit yet.

**Limitations:**

- Compressor state is inferred from 15-minute meter power, not from verified compressor telemetry; "ON" means the unit is enabled with a supply setpoint, and the unit still modulates and cycles by itself.
- The leaving-water setpoint only has an effect if the unit is in leaving-water-temperature control; this must be checked per unit. The Daikin cloud call limit must be confirmed.
- HP 2 has weak held-out accuracy and negative baseline R²; HP 4 has large baseline errors. Costs are wholesale energy only.
- ZENITH price history covers only part of 2026, so ZENITH replays over missing dates return 503.

**Next steps:**

- Extend offline validation and refine the Mamba power model and the grey-box thermal calibration.
- Complete end-to-end integration with TE-12/HEMS (and TE-4): test commands on one unit, confirm control mode and call limits, then run `ACTUATOR_MODE=dry_run` for several days before `live`.
- Move from offline optimisation to closed-loop pilot operation, starting with HP 3 and a low daily call budget.
- Evaluate pilot performance against baseline operation using metered days (for example alternating MPC and normal days), not model estimates.
- Map plan and KPI outputs to the TE-10 canonical model.
