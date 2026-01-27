## **General Information and Purpose**

**TE ID & Name:** TE-14 - Demand Response, Grid interaction & Flexibility Planning (Heat Pump Optimisation Service)

**Description and purpose:** Day-ahead (D-1) optimisation that computes a **15-minute set-point plan (96 intervals)** for a dwelling's space-heating loop and DHW tank for Day D. The service **minimises the heat-pump electricity cost** (sum of kWh × price) while **enforcing** occupant comfort, hot-water availability and equipment limits (power, minimum on/off, cycling). It operates in **advisory** (user/EMS confirms) or **automatic** mode (controller writes set-points, with manual override), logs all decisions, and outputs expected savings, shifted kWh and compliance evidence.

**Lead partner/Contact Information:**

- Lead (TE-14): **ZENITH**.
- Optimisation methodology & implementation: **ICCS**.

**Target Front Runners/Pilots:** FR4 - **Greece** (Greek pilot)

**Architecture Diagram:**
![Model](methodology.png)

## **Functional Requirements**

Describe the core capabilities of the TE and the functions it provides.  
Focus on what the TE does, not how it is implemented.

- **D-1 Schedule Computation:** Generate a 96×15-minute set-point schedule for Day D from day-ahead inputs (price, weather, initial states).
- **Comfort & Availability Enforcement:** Keep indoor temperature within a configured band (e.g., 20-22 °C) and DHW tank within min-max (e.g., 45-55 °C).
- **Plant Constraint Handling:** Respect heat-pump and emitter limits (Pmax, Qmax, minimum on/off times, max starts, optional ramp limits).
- **Cost Minimisation:** Objective equals with Price = MCP-indexed forecast or applicable tariff.
- **Advisory & Automatic Modes:** Publish schedules for human/EMS approval or push directly to controller; always allow manual override.
- **Short-Horizon Correction (optional):** Re-plan the next 1-4 intervals on Day D using live telemetry if deviations occur.
- **KPI & Compliance Reporting:** Expected € saving, shifted kWh/peak shaving, comfort/tank/operational compliance, audit trail.
- **Parameter Calibration:** Fit simple grey-box models (single-zone RC for indoor, first-order balance for tank, COP surface) per site.
- **Fail-safe Operation:** On missing feeds or device errors, revert to last valid schedule or baseline control and raise alerts.

## **Non-Functional Requirements**

- **Performance:**
- D-1 optimisation runtime: **≤ 60 s per dwelling** (96 intervals, single-zone model) on commodity cloud.
- Short-horizon correction: **≤ 10 s** for next 1-4 intervals.
- API latency (schedule fetch): **p95 < 500 ms**.
- **Reliability and Availability:**
- Service availability target: **≥ 99.5%** during heating season.
- Fallbacks: cached Day-D schedule; baseline control on missing price/telemetry; automatic resume when feeds recover.
- **Security (authentication, authorisation, data encryption, data privacy):**
- **Authentication:** OAuth2/JWT for APIs; mutual TLS for system-to-system.
- **Authorisation:** Role-based (pilot ops, integrator, read-only).
- **Encryption:** TLS 1.2+ in transit; AES-256 at rest.
- **Privacy:** GDPR-aligned; data minimisation; purpose-bound retention; pseudonymisation for analytics.

## **Service Interfaces**

#### **API Endpoints**

For each exposed endpoint:

- Request Parameters
- Request Example
- Response Parameters
- Response Example
- Error Handling

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 1&nbsp;</strong></p></th><th><p><strong>Calculate Day-Ahead Schedule (96×15')</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/optimisation/day-ahead</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>POST</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Computes the Day-D 15-minute set-point plan for space heating and DHW tank, minimising cost (∑ kWh × price) while enforcing comfort, tank and device constraints. Returns schedule, KPIs and compliance.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>Content-Type: application/json</li><li>Authorization: Bearer &lt;token&gt;</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>site_id (string, required): Pilot/site identifier</li><li>day (string, required): Target day (ISO date, Europe/Athens), e.g. 2026-02-15</li><li>price (array&lt;float&gt;, required): 96 values in €/kWh for Day D (15-minute resolution)</li><li>weather (object, required): Arrays per 15': tout (°C), rh (%), optional ghi (W/m²)</li><li>initial_state (object, required): T_indoor (°C), T_tank (°C) measured at end of D-1</li><li>constraints (object, required): T_in_min (°C), T_in_max (°C), T_tank_min (°C), T_tank_max (°C), Pmax (kW), Qmax (kW_th), min_on (min), min_off (min), max_starts (int)</li><li>options (object, optional): smoothness_penalty (float), enable_receding_fix (boolean)</li></ul></td></tr><tr><td><p><strong>Request</strong><br><strong>Example</strong></p></td><td><p>Example {<br>"site_id": "gr-fr4-001",<br>"day": "2026-02-15",<br>"price": [0.121, 0.118, 0.115, 0.113, 0.112, 0.112, 0.114, 0.120, 0.145, 0.168, 0.182, 0.190,<br>0.195, 0.201, 0.208, 0.210, 0.205, 0.198, 0.176, 0.155, 0.140, 0.132, 0.128, 0.125,<br>/* ... total 96 values ... / 0.122],<em><br></em>"weather": {<em><br></em>"tout": [7.4, 7.1, 6.9, 6.8 / ...96... /],<em><br></em>"rh": [62, 63, 64, 65 / ...96... /],<em><br></em>"ghi": [0, 0, 0, 0 / ...96... /]<em><br></em>},<em><br></em>"initial_state": { "T_indoor": 21.1, "T_tank": 50.2 },<em><br></em>"constraints": {<em><br></em>"T_in_min": 20.0, "T_in_max": 22.0,<em><br></em>"T_tank_min": 45.0, "T_tank_max": 55.0,<em><br></em>"Pmax": 2.8, "Qmax": 7.0, "min_on": 15, "min_off": 15, "max_starts": 8<em><br></em>},<em><br></em>"options": { "smoothness_penalty": 0.05, "enable_receding_fix": true }<em><br></em>}</p></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>schedule (array of 96 objects): Each object has ts (ISO-8601), setpoint_room (°C), setpoint_tank (°C)</li><li>kpi (object): expected_saving_eur (float), shifted_kwh (float), peak_kw (float)</li><li>compliance (object): comfort_violations (int), tank_violations (int), starts (int)</li><li>run_meta (object): solver (string), runtime_ms (int), model_version (string), inputs_hash (string)</li><li>message (string): Status message of the operation</li><li>status (string): Current status (e.g., "calculated")</li><li>timestamp (string): ISO 8601 timestamp when the operation was performed</li></ul></td></tr><tr><td><p><strong>Response</strong><br><strong>Example</strong></p></td><td><p>Example {<em><br></em>"schedule": [<em><br></em>{"ts":"2026-02-15T00:00:00+02:00","setpoint_room":21.8,"setpoint_tank":55.0},<em><br></em>{"ts":"2026-02-15T00:15:00+02:00","setpoint_room":21.8,"setpoint_tank":55.0}<em><br></em>/ ... 96 entries ... */<br>],<br>"kpi": { "expected_saving_eur": 2.75, "shifted_kwh": 4.2, "peak_kw": 1.9 },<br>"compliance": { "comfort_violations": 0, "tank_violations": 0, "starts": 6 },<br>"run_meta": { "solver": "nlp-1.4", "runtime_ms": 480, "model_version": "rc1_tank1_cop_2026.01", "inputs_hash": "abf9e..." },<br>"message": "Day-ahead schedule generated.",<br>"status": "calculated",<br>"timestamp": "2026-01-28T19:05:00+02:00"<br>}</p></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>400 Bad Request:<br>{<br>"error": "ValidationError",<br>"message": "price must contain 96 values (€/kWh)."<br>}</li><li>401 Unauthorized:<br>{<br>"error": "Unauthorized",<br>"message": "Invalid token"<br>}</li><li>409 Conflict:<br>{<br>"error": "TimezoneMismatch",<br>"message": "day must be Europe/Athens local date"<br>}</li><li>422 Unprocessable Entity:<br>{<br>"error": "Infeasible",<br>"message": "Constraints infeasible; minimal relaxation suggested",<br>"relaxation": { "T_in_min": 19.8 }<br>}</li><li>503 Service Unavailable:<br>{<br>"error": "UpstreamUnavailable",<br>"message": "ZENITH price feed missing for Day D"<br>}</li></ul></td></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 2</strong></p></th><th><p><strong>Get Day-Ahead Schedule (with KPIs)</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/schedule/{site_id}/{day}</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>GET</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Returns the latest computed Day-D schedule (96×15'), KPIs and compliance for a site/day.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>Authorization: Bearer &lt;token&gt;</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>site_id (string, required): Pilot/site identifier</li><li>day (string, required): Target day (ISO date, Europe/Athens), e.g. 2026-02-15</li></ul></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>site_id (string), day (string)</li><li>schedule (array of 96 objects): ts (ISO-8601), setpoint_room (°C), setpoint_tank (°C)</li><li>kpi (object): expected_saving_eur (float), shifted_kwh (float), peak_kw (float)</li><li>compliance (object): comfort_violations (int), tank_violations (int), starts (int)</li><li>status (string), timestamp (string)</li></ul></td></tr><tr><td><p><strong>Response</strong><br><strong>Example</strong></p></td><td><p>Example<em><br></em>{<br>"site_id":"gr-fr4-001",<br>"day":"2026-02-15",<br>"schedule":[ /* 96 entries */ ],<br>"kpi":{"expected_saving_eur":2.75,"shifted_kwh":4.2,"peak_kw":1.9},<br>"compliance":{"comfort_violations":0,"tank_violations":0,"starts":6},<br>"status":"ready","timestamp":"2026-01-28T19:06:00+02:00"<br>}</p></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>404 Not Found: {"error":"NotFound","message":"No schedule for site/day"}</li><li>401 Unauthorized: {"error":"Unauthorized","message":"Invalid token"}</li></ul></td></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 3</strong></p></th><th><p><strong>Ingest Telemetry (optional, for short-horizon correction)</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/telemetry/ingest</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>POST</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Stores recent measurements (indoor/tank temperatures, HP power). Enables optional receding-window corrections for the next intervals.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>Content-Type: application/json</li><li>Authorization: Bearer &lt;token&gt;</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>site_id (string, required)</li><li>samples (array, required): each has ts (ISO-8601), T_indoor (°C, optional), T_tank (°C, optional), hp_power_kw (kW, optional)</li></ul></td></tr><tr><td><p><strong>Request</strong><br><strong>Example</strong></p></td><td><p>Example {<br>"site_id":"gr-fr4-001",<br>"samples":[<br>{"ts":"2026-02-15T08:15:00+02:00","T_indoor":21.3,"T_tank":49.1,"hp_power_kw":0.95},<br>{"ts":"2026-02-15T08:30:00+02:00","T_indoor":21.2,"hp_power_kw":0.00}<br>]<br>}</p></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>ingested (int)</li><li>applied_receding_fix (bool)</li><li>updated_intervals (array&lt;string&gt;)</li><li>message (string)</li></ul></td></tr><tr><td><p><strong>Response</strong><br><strong>Example</strong></p></td><td><p>Example {<em><br></em>"ingested":2,<br>"applied_receding_fix":true,<br>"updated_intervals":["2026-02-15T08:45:00+02:00","2026-02-15T09:00:00+02:00"],<br>"message":"Telemetry stored; next-interval correction applied."<br>}</p></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>400 Bad Request: {"error":"ValidationError","message":"samples[].ts must be ISO-8601"}</li><li>413 Payload Too Large: {"error":"TooManySamples","message":"max 288 samples"}</li><li>401 Unauthorized: {"error":"Unauthorized","message":"Invalid token"}</li></ul></td></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 4</strong></p></th><th><p><strong>Update Constraint Profile (comfort/tank/device limits)</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/constraints/{site_id}</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>PUT</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Updates the constraint profile used by optimisation (comfort band, tank bounds, plant limits, cycling).</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>Content-Type: application/json</li><li>Authorization: Bearer &lt;token&gt;</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>site_id (path, required)</li><li>body (object, required): T_in_min, T_in_max, T_tank_min, T_tank_max, Pmax, Qmax, min_on, min_off, max_starts</li></ul></td></tr><tr><td><p><strong>Request</strong><br><strong>Example</strong></p></td><td><p>Example {<br>"T_in_min":20.0,"T_in_max":22.0,<br>"T_tank_min":45.0,"T_tank_max":55.0,<br>"Pmax":2.8,"Qmax":7.0,"min_on":15,"min_off":15,"max_starts":8<br>}</p></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>site_id (string)</li><li>version (string)</li><li>effective_from (ISO-8601)</li><li>message (string)</li></ul></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>400 Bad Request (schema/values)</li><li>401 Unauthorized404 Not Found (unknown site)</li></ul></td></tr></tbody></table></div>

<div class="joplin-table-wrapper"><table><tbody><tr><th><p><strong>Endpoint 5</strong></p></th><th><p><strong>Run Back-Test (simulate historical day)</strong></p></th></tr><tr><td><p><strong>Url</strong></p></td><td><p>/backtest/run</p></td></tr><tr><td><p><strong>Method</strong></p></td><td><p>POST</p></td></tr><tr><td><p><strong>Description</strong></p></td><td><p>Runs the optimiser on a historical day using recorded prices/weather to produce KPIs vs measured baseline.</p></td></tr><tr><td><p><strong>Headers</strong></p></td><td><ul><li>Content-Type: application/json</li><li>Authorization: Bearer &lt;token&gt;</li></ul></td></tr><tr><td><p><strong>Request Parameters</strong></p></td><td><ul><li>site_id (string, required)</li><li>day (string, required, ISO date)</li><li>options (object, optional): baseline_policy, report_level</li></ul></td></tr><tr><td><p><strong>Request</strong><br><strong>Example</strong></p></td><td><p>Example {<br>"site_id":"gr-fr4-001","day":"2025-12-10","options":{"baseline_policy":"flat_21C"}<em><br></em>}</p></td></tr><tr><td><p><strong>Response Parameters</strong></p></td><td><ul><li>kpi (object): saving_eur, saving_%, shifted_kwh, peak_shaving_kw</li><li>compliance (object)</li><li>report_url (string)</li></ul></td></tr><tr><td><p><strong>Error Handling</strong></p></td><td><ul><li>404 Not Found (missing historical feeds)</li><li>401 Unauthorized</li></ul></td></tr></tbody></table></div>

#### **UI Mockups (if applicable)**

- **Advisory card:** Day-D plan heatmap (96 slots), expected € saving, shifted kWh, "Pre-heat period" badge, comfort band overlay, **Approve / Snooze / Reject**.
- **Compliance view:** predicted vs measured indoor/tank temps, peak shaving and starts count, alerts for any violation (should be zero).

## **Data Model**

- **Entities and relationships:**
- **Site**(site_id) 1-N **Device**(device_id, type=HP)
- **Schedule**(schedule_id, site_id, day) 1-N **Setpoint**(ts, setpoint_room, setpoint_tank)
- **Forecast**(site_id, day, price\[96\], weather\[96\])
- **Measurement**(site_id, ts, T_indoor, T_tank, hp_power_kw, …)
- **ConstraintProfile**(site_id, comfort band, tank bounds, plant limits)
- **KPIReport**(schedule_id, expected_saving_eur, shifted_kwh, peak_kw, compliance fields)

- **Database schema:**
- schedules: {schedule_id, site_id, day, created_at, mode, run_meta}
- setpoints: {schedule_id, ts, setpoint_room, setpoint_tank}
- forecasts: {site_id, day, price\[96\], tout\[96\], rh\[96\], ghi\[96\]}
- measurements_15m: {site_id, ts, T_indoor, T_tank, hp_power_kw}
- constraint_profiles: {site_id, T_in_min, T_in_max, T_tank_min, T_tank_max, Pmax, Qmax, min_on, min_off, max_starts}
- kpi_reports: {schedule_id, expected_saving_eur, shifted_kwh, peak_kw, comfort_violations, tank_violations, starts}

## **Data Requirements**

| Data Category | Data Description | Source Type | Temporal Granularity | Spatial Scope | Historical Depth | Access Mode |
| --- | --- | --- | --- | --- | --- | --- |
| Day-ahead Prices | 96 values €/kWh for Day D (MCP-indexed or tariff) | ZENITH Market API | 15-min | Country/Supplier | ≥12 months | Read-only |
| Weather Forecast | Outdoor T, RH, optional GHI for Day D | TE-10 Weather wrapper | 15-min / hourly→15m | Site/Region | ≥12 months | Read-only |
| Indoor Temperature | Main zone indoor temperature | TE-10 (Netatmo/BMS) | 1-5 min → 15-min | Dwelling | ≥90 days | Read-only |
| Tank Temperature | DHW tank temperature | TE-10 (sensor/BMS) | 1-5 min → 15-min | Dwelling | ≥90 days | Read-only |
| HP Electrical Power | Heat-pump electrical power/energy | TE-10 (Shelly/sub-meter/BMS) | 1 min → 15-min | Dwelling | ≥90 days | Read-only |
| Asset Metadata | HP model, capacity, set-point range, min on/off, Pmax/Qmax | OEM/BMS registry | On change | Dwelling | Full | Read-only |
| User Preferences | Comfort band, DHW minimum, operational policy | Dashboard/HEMS | On change | Dwelling | Not required | Read-write |
| Control Signals | Set-point schedule, mode, on/off | HEMS → HP controller | Event-based | Device | N/A | Read-write |

## **Integration and Dependencies**

- **External dependencies:** ZENITH **price API** (96 values/day); optional TSO/DSO signals.
- **System dependencies:** **TE-10** data layer for weather, telemetry, historical storage; Time-series DB.
- **Third-party integrations:** Heat-pump **OEM APIs** or BMS (REST/Modbus/BACnet); optional PV inverter APIs.
- **Edge/Cloud integration:** HEMS at edge (controller), optimisation service in cloud; secure MQTT/REST to TE-10; TLS mTLS for OEM clouds.
- **Data space integration:** Inputs/outputs mapped to TE-10 canonical model; schedule/KPI JSON schemas exposed for dashboards and FR reporting.

## **Security and Privacy**

- **Data Sensitivity:** Operational telemetry (temps, power), price/forecast, schedules; pseudonymous site IDs.
- **Access Control:** OAuth2/JWT; RBAC (ops, integrator, read-only); least-privilege service accounts.
- **Audit Logs:** Every optimisation run records inputs hashes, parameters, solver settings, outputs, and any constraint relaxation; immutable logs retained for the pilot period plus reporting window.

## **Current Status**

This section summarizes the outcomes of the initial data-driven experimentation conducted. It focuses on verifying the core functionality of the system using pilot data and controlled use cases.

**Test case & data:**

One dwelling from FR4 Greece. Two sources ingested and aligned to **15-minute** resolution (Europe/Athens):

- Shelly/BMS stream (set temperature, indoor/outdoor temperature, HP power/status).
- Netatmo indoor temperature, humidity, CO₂.  
    Combined **time range:** 16-Apr-2025 → 23-Jan-2026 (with gaps).  
    Availability (entire period): HP power **~68%**, Netatmo indoor **~73%**, Shelly indoor **~57%** (post-alignment).

**Method check (physics & parameters):**

- Preferred indoor signal: **Netatmo** (more complete).
- Estimated **natural cooling rate** when HP OFF and heating conditions hold (indoor ≥ outdoor + 3 °C): **median −0.43 °C/h** (IQR −0.78 to −0.23 °C/h). This supports pre-heating sizing in the optimiser (e.g., 5-hour expensive window → target ≈ +2.2 °C above minimum before peak).
- Last 7-day snapshot in logs: total HP energy ≈ **2.04 kWh**, mean power when ON ≈ **0.105 kW** (light-load shoulder period).

**Results (prototype, offline):**

- The optimiser (grey-box models + cost objective) **produces feasible 96-interval schedules** that respect comfort/tank limits given the configured bands and device constraints.
- The pipeline outputs **expected € savings**, **shifted kWh**, and **compliance metrics**; advisory-mode payload (JSON/CSV) matches the proposed API schema.
- Next steps: parameter pack finalisation per site; ZENITH price API SLA alignment to D-1 cut-off; HEMS schedule ingestion & ACK path tests; optional short-horizon correction service for robustness.
