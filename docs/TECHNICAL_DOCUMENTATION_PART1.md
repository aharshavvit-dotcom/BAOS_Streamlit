# ⚓ BAOS AI — Maritime Berth Optimization & Decision Intelligence Platform

## Complete Technical Design Document & Architecture Guide

**Version:** 3.0 | **Classification:** Engineering Reference | **Last Updated:** May 2026

---

# 1️⃣ PROJECT OVERVIEW

## 1.1 Problem Statement

Global seaports process thousands of vessel arrivals annually. Each vessel must be assigned to a **specific berth** — a physical docking slot defined by length, depth, draft capacity, and cargo-handling equipment. The berth assignment problem is a **combinatorial optimization challenge** constrained by:

- **Physical capacity** — Vessel LOA, beam, and draft must fit within berth dimensions
- **Temporal conflicts** — No two vessels can occupy the same berth simultaneously
- **Resource scarcity** — Tugs, pilots, and channel slots are shared across all vessels
- **Tidal windows** — Deep-draft vessels can only berth during high-tide periods
- **Commercial obligations** — SLA contracts impose penalties for excessive waiting
- **Regulatory mandates** — Government-priority vessels require immediate service

### Why Manual Planning Fails

| Approach | Limitation |
|----------|-----------|
| **Manual spreadsheet** | Cannot model constraint interactions; O(n!) complexity for n vessels |
| **Rule-based (FCFS)** | Ignores vessel-berth compatibility; creates suboptimal queues |
| **Heuristic greedy** | Finds local optima; misses cost savings from global rearrangement |

### Why AI + Optimization is Required

BAOS AI combines **machine learning** (predictive intelligence) with **constraint programming** (prescriptive optimization):

- **ML predicts**: service time, delay probability, berth suitability
- **CP-SAT optimizes**: vessel-berth assignments minimizing total cost subject to 17 constraints
- **Monte Carlo quantifies**: risk under ETA uncertainty, weather, equipment failures
- **Explainer reasons**: structured justifications for every decision

### Business & Economic Impact

- **Demurrage reduction**: Every hour of unnecessary waiting costs $500–$2,000/vessel
- **Throughput increase**: Optimal scheduling can increase berth utilization by 15–25%
- **SLA compliance**: Automated constraint enforcement prevents contract violations
- **Decision transparency**: Explainable AI builds trust with port operators

---

# 2️⃣ SYSTEM OBJECTIVES

## 2.1 Functional Objectives

| Objective | Description | Implementation |
|-----------|-------------|----------------|
| Vessel-to-berth assignment | Single-vessel ML recommendation | `decision_engine/recommender.py` |
| Multi-vessel optimization | N-vessel CP-SAT scheduling | `optimization_engine/constraint_model.py` |
| Feasibility validation | Pre-solve constraint checking | `optimization_engine/feasibility_checker.py` |
| Cost minimization | Demurrage + fuel + SLA penalty minimization | `cost_engine/cost_model.py` |
| KPI generation | 20+ operational/financial metrics | `kpi_engine/kpi_calculator.py` |
| What-if simulation | Scenario comparison with delta analysis | `explanation_engine/explainer.py` |
| Confidence scoring | 4-factor calibrated confidence (0–100%) | `decision_engine/confidence.py` |
| AI explanations | Structured feature-level reasoning | `explanation_engine/structured_explanation.py` |
| Uncertainty modeling | Monte Carlo simulation (N=200 scenarios) | `uncertainty_engine/monte_carlo.py` |

## 2.2 Non-Functional Objectives

| Objective | Target | Mechanism |
|-----------|--------|-----------|
| Scalability | 1–20 vessels, 5–50 berths | CP-SAT with configurable time limits |
| Explainability | Every recommendation has structured reasoning | 4-category explanation engine |
| Real-time responsiveness | < 30s for full optimization | Warm-start, rolling horizon |
| Constraint safety | Zero physical constraint violations | Hard constraints enforced in solver |
| Extensibility | Per-berth, per-ship-type config granularity | `BerthSchedulerConfig` 4-level lookup |

---

# 3️⃣ HIGH-LEVEL ARCHITECTURE

## 3.1 Ten-Layer Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    BAOS AI — 10-Layer Architecture               │
├─────────────┬──────────────┬──────────────┬─────────────────────┤
│ Layer 1     │ Layer 2      │ Layer 3      │ Layer 4             │
│ DATA        │ TRAINING     │ DECISION     │ OPTIMIZATION        │
│ Ingestion   │ ML Pipeline  │ Recommender  │ CP-SAT Solver       │
├─────────────┼──────────────┼──────────────┼─────────────────────┤
│ Layer 5     │ Layer 6      │ Layer 7      │ Layer 8             │
│ COST        │ KPI          │ UNCERTAINTY  │ SIMULATION          │
│ Economics   │ Metrics      │ Monte Carlo  │ Digital Twin        │
├─────────────┼──────────────┼──────────────┼─────────────────────┤
│ Layer 9     │ Layer 10     │              │                     │
│ EXPLANATION │ UI / API     │              │                     │
│ Reasoning   │ Interaction  │              │                     │
└─────────────┴──────────────┴──────────────┴─────────────────────┘
```

## 3.2 Data Flow Between Layers

```
Historical Excel ──► Data Layer ──► Training Engine ──► Trained Models (.pkl)
                                                              │
User Input ──► Decision Engine ◄─── ML Inference ◄───────────┘
                    │
                    ▼
              Feasibility Checker ──► CP-SAT Constraint Model
                                            │
                                            ▼
                                     Solver Result
                                     ┌────┴────┐
                              Cost Engine    KPI Engine
                                     │          │
                              Explanation Engine │
                                     │          │
                              Uncertainty Engine │
                                     └────┬────┘
                                     UI / API Layer
```

## 3.3 Dependency Graph

| Engine | Depends On |
|--------|-----------|
| Training Engine | Data Layer |
| Decision Engine | Training Engine, Data Layer |
| Optimization Engine | Vessel Type Knowledge |
| Cost Engine | (standalone) |
| KPI Engine | Optimization Engine, Cost Engine |
| Uncertainty Engine | Optimization Engine, Scheduler |
| Simulation Engine | Optimization Engine, Scheduler |
| Explanation Engine | Optimization Engine, Cost Engine |
| Confidence Engine | (standalone, receives check results) |
| API Layer | All engines |

---

# 4️⃣ COMPLETE ML PIPELINE

## 4.1 Data Ingestion Pipeline

### Raw Data Flow

```
Excel Upload → data_prep.py → data_layer/ingest.py → ports/<name>/history.csv
                                                    → ports/<name>/port_config.json
                                                    → ports/<name>/models/*.pkl
```

### Timestamp Fields (Port-Call Log)

| Field | Meaning | Usage |
|-------|---------|-------|
| **EOSP** | End of Sea Passage | Vessel arrives at port outer anchorage |
| **POB** | Pilot on Board | Pilot boards vessel for channel transit |
| **ALL FAST** | All lines secured | Vessel physically moored at berth |
| **LAST LINE** | Last line cast off | Vessel departing berth |
| **COSP** | Commencement of Sea Passage | Vessel leaves port waters |

### Derived KPIs (computed in `data_prep.py`)

| KPI | Formula | Business Meaning |
|-----|---------|-----------------|
| `pilot_wait_h` | POB − EOSP | Time waiting for pilot (queue indicator) |
| `pilot_to_berth_h` | ALL_FAST − POB | Channel transit + berthing time |
| `berth_occupancy_h` | LAST_LINE − ALL_FAST | **Service time** — primary ML target |
| `unberth_outbound_h` | COSP − LAST_LINE | Departure transit time |
| `total_port_stay_h` | COSP − EOSP | End-to-end turnaround time |

## 4.2 Feature Engineering

Features are built in `training_engine/feature_builder.py` with 4 groups totaling 20+ features:

### Vessel Features (5)

| Feature | Source | Why It Matters |
|---------|--------|---------------|
| `loa` | Vessel registry | Determines physical berth fit; larger vessels need longer berths |
| `adraft` | Arrival draft | Determines depth requirement; critical for safety |
| `ddraught` | Departure draft | Changes after cargo ops; affects departure tide requirements |
| `dwt` | Dead Weight Tonnage | Proxy for cargo volume; influences service time |
| `beam` | Vessel width | Constrains berth width; estimated as LOA/6.5 if missing |

### Context Features (7) — Cyclical Time Encoding

Time features use **sin/cos encoding** to preserve periodicity:

```
hour_sin = sin(2π × hour / 24)    hour_cos = cos(2π × hour / 24)
dow_sin  = sin(2π × day / 7)      dow_cos  = cos(2π × day / 7)
month_sin = sin(2π × month / 12)  month_cos = cos(2π × month / 12)
congestion_level = count of vessels berthing same day
```

**Why cyclical encoding**: Hour 23 and hour 0 are adjacent in reality but maximally distant in linear encoding. Sin/cos preserves this adjacency.

### Berth Features (4)

| Feature | Source | Why It Matters |
|---------|--------|---------------|
| `berth_depth_m` | Port config (spec or history) | Must exceed vessel draft + UKC |
| `berth_max_loa_m` | Port config | Hard physical limit |
| `berth_max_draft_m` | Port config | Safety constraint |
| `berth_max_beam_m` | Port config | Width constraint |

### Derived Features (8)

| Feature | Formula | Why It Matters |
|---------|---------|---------------|
| `loa_berth_ratio` | LOA / max_LOA | Utilization tightness; ratio > 0.9 = risky fit |
| `draft_depth_ratio` | draft / depth | UKC indicator; high ratio = tide-dependent |
| `beam_berth_ratio` | beam / max_beam | Width utilization |
| `is_large_vessel` | LOA > 200m ? 1 : 0 | Binary flag for large vessel behavior |
| `historical_svc_median` | Lookup by (berth, vessel_type) | Historical baseline service time |
| `equipment_match_score` | `compute_compatibility_score()` | 0–100 vessel-berth equipment fit |
| `berth_specialization_ratio` | % of vessel type at berth historically | Berth affinity signal |
| `cargo_handling_rate` | cargo_tons / avg_service_time | Throughput efficiency proxy |

## 4.3 ML Models

### Model 1: ServiceTimePredictor

- **Algorithm**: GradientBoostingRegressor with **quantile regression** (P25/P50/P75)
- **Inputs**: 20+ features (vessel dimensions, berth specs, time context, derived ratios)
- **Output**: Predicted berth occupancy in hours with uncertainty bounds
- **Architecture**: Three separate GBR models trained simultaneously:
  - `model` (P50 median): 100 estimators, max_depth=5, lr=0.1
  - `model_q25` (optimistic): 80 estimators, max_depth=4, loss="quantile", α=0.25
  - `model_q75` (conservative): 80 estimators, max_depth=4, loss="quantile", α=0.75
- **Why Used**: Service time directly feeds into CP-SAT solver's `service_time_minutes`; uncertainty bounds feed into confidence scoring

### Model 2: BerthSuitabilityModel

- **Algorithm**: RandomForestClassifier (300 estimators)
- **Inputs**: Vessel-only features (berth features **dropped** to prevent data leakage)
- **Output**: P(berth | vessel) — probability distribution over all berths
- **Key Design**: Berth-specific features are explicitly excluded during training because including them would let the model learn the identity mapping (berth features → that berth), which is not generalizable
- **Evaluation**: Both top-1 and **top-3 accuracy** tracked

### Model 3: DelayPredictor

- **Algorithm**: GradientBoostingRegressor with quantile regression
- **Inputs**: Same feature set as ServiceTimePredictor
- **Output**: Predicted pilot waiting hours (P25/P50/P75)
- **Business Importance**: Delay predictions inform waiting cost estimates and SLA risk assessment

### Model 4: DecisionRanker

- **Type**: Weighted composite scorer (not a trained ML model)
- **Formula**: `Score = w_suit × suitability + w_wait × (1 − norm_wait) + w_svc × (1 − svc_penalty) − uncertainty_penalty`
- **Current Weights**: w_suitability=1.0, w_wait=0.0, w_service=0.0
- **Why Wait/Service Weights Are Zero**: Without real-time port occupancy data, historical averages would mislead — only shown as informational estimates

### Why Gradient Boosting (Not Deep Learning)

| Factor | Gradient Boosting | Deep Learning |
|--------|------------------|---------------|
| Sample size | Works well with 100–10,000 rows | Needs 10,000+ rows |
| Feature engineering | Leverages hand-crafted domain features | Learns features automatically |
| Interpretability | Feature importances available | Black box |
| Training time | Seconds on CPU | Minutes/hours on GPU |
| Tabular data | State-of-the-art for structured data | Underperforms on tabular data |

## 4.4 Training Pipeline (`trainer.py`)

```
Historical CSV → Feature Engineering → Stratified Split (70/15/15)
    → Train 4 Models → Cross-Validation → Evaluate on Test Set
    → Save Models (.pkl) + Metadata (JSON) + Feature Columns (JSON)
    → Versioned Copy (timestamped)
```

- **Stratification**: Split stratified by berth code (when ≥ 3 unique berths)
- **Evaluation metrics**: MAE, R², top-3 accuracy, uncertainty coverage %
- **Model versioning**: Each training run saves `metadata_<timestamp>.json`

## 4.5 ML Limitations

1. **Historical bias**: Models learn from past assignments which may have been suboptimal
2. **Deterministic point estimates**: Even with quantile regression, no true probabilistic model
3. **No real-time signals**: Cannot incorporate live AIS data, weather feeds, or port congestion
4. **Sparse berth history**: Berths with few historical records produce unreliable suitability predictions
5. **No reinforcement learning**: System cannot learn from outcomes of its own decisions (yet)
6. **Feature drift**: No automatic detection of when retraining is needed

---

# 5️⃣ CONSTRAINT OPTIMIZATION ENGINE

This is the **core prescriptive intelligence** of BAOS AI.

## 5.1 Why CP-SAT (Constraint Programming with SAT)

| Method | Strengths | Weaknesses | BAOS Decision |
|--------|----------|------------|--------------|
| **Greedy heuristic** | Fast, simple | No optimality guarantee; misses global optima | ❌ Insufficient |
| **MILP** (Mixed Integer Linear Programming) | Optimal for linear objectives | Struggles with complex logical constraints | ❌ Too rigid |
| **CP-SAT** (Google OR-Tools) | Handles logical, temporal, cumulative constraints natively; warm-start; solution hints | May not prove optimality within time limit | ✅ Selected |

CP-SAT is ideal because berth scheduling involves **non-overlapping intervals** (AddNoOverlap), **cumulative resource constraints** (AddCumulative), and **conditional logic** (OnlyEnforceIf) — all native CP-SAT primitives.

## 5.2 Decision Variables

```
X[v, b]     ∈ {0, 1}     — vessel v assigned to berth b (BoolVar)
start[v]    ∈ [ETA_v, H]  — start time in minutes from horizon start (IntVar)
end[v]      ∈ [ETA_v + svc_v, H + svc_v]  — end time (IntVar)
interval[v,b] = OptionalIntervalVar(start[v], svc_v, end[v], X[v,b])
waiting[v]  = start[v] - ETA_v  ≥ 0  — waiting time (IntVar)
```

**Constraint**: Each vessel assigned to exactly one berth:
```
∑_b X[v, b] = 1   ∀v ∈ Vessels
```

## 5.3 Hard Constraints (17 Total)

### Physical Constraints (C1–C3)

| ID | Constraint | Mathematical Form | Enforcement |
|----|-----------|-------------------|-------------|
| C1 | LOA fit | vessel.loa ≤ berth.max_loa | `model.Add(X[v,b] == 0)` if violated |
| C2 | Draft clearance | vessel.draft + UKC_margin ≤ berth.max_draft | Pre-filter + solver |
| C3 | Beam fit | vessel.beam ≤ berth.max_beam | Pre-filter + solver |

**UKC Safety Margin**: Configurable under-keel clearance (default 0.5m) added to vessel draft before checking against berth depth. This prevents grounding risk from tidal variations.

### Temporal Constraints (C4–C7)

| ID | Constraint | Mechanism |
|----|-----------|-----------|
| C4 | No-overlap per berth | `model.AddNoOverlap([interval[v,b] for v in vessels])` per berth |
| C5 | Berth availability window | `start[v] ≥ berth.available_from` AND `end[v] ≤ berth.available_to` (OnlyEnforceIf X[v,b]) |
| C6 | Tide window | Start must fall within at least one safe tide window where `depth + tide_height ≥ draft + UKC` |
| C7 | Night restriction | Non-24×7 berths: start_mod (minute-of-day) must not fall in [22:00, 06:00] |

### Resource Constraints (C8–C10)

| ID | Constraint | Mechanism |
|----|-----------|-----------|
| C8 | Tug availability | `AddCumulative(movement_intervals, demands, tug_capacity)` |
| C9 | Pilot availability | `AddCumulative(movement_intervals, demands, pilot_capacity)` |
| C10 | Channel movements | Inbound + outbound intervals: `AddCumulative(all_channel_intervals, demands, max_movements)` |

### Policy Constraints (C11–C15)

| ID | Constraint | Type | Mechanism |
|----|-----------|------|-----------|
| C11 | Customs clearance | Hard | `X[v,b] = 0` for all b if not cleared |
| C12 | FCFS ordering | Hard | `start[v1] ≤ start[v2]` when ETA_v1 < ETA_v2 |
| C13 | GoI override | Hard | Government vessels start before non-government |
| C14 | Contract preference | Soft | Bonus subtracted from objective for preferred berths |
| C15 | SLA commitment | Soft | Penalty added for wait exceeding SLA limit |

### Disruption Constraints (C16–C17)

| ID | Constraint | Type | Mechanism |
|----|-----------|------|-----------|
| C16 | Downtime window | Hard | Vessel interval must not overlap berth downtime |
| C17 | Weather window | Hard | Global downtime applied to ALL berths |

## 5.4 Objective Function

```
Minimize:
    Σ_v  w_waiting × waiting[v]                    — Waiting cost
  + Σ_v  w_sla × max(0, waiting[v] - SLA_limit_v)  — SLA penalties
  + Σ_v  w_demurrage × (demurrage_rate_v / 60) × waiting[v]  — Demurrage
  + Σ_v  w_deviation × (1 - X[v, prev_berth_v])    — Schedule stability
  - Σ_v  w_contract × X[v, preferred_berth_v]       — Contract satisfaction
```

**Per-berth/per-ship-type weights**: When `BerthSchedulerConfig` has granular configs, each (vessel, berth) pair uses `for_berth_and_type(berth_code, ship_type)` to look up specific weights with 4-level priority: `(berth, ship_type) → ship_type → berth → global`.

## 5.5 Rolling Horizon Scheduling

The `RollingHorizonScheduler` implements:

1. **Warm-start**: Previous solution's assignments are provided as `AddHint()` to the solver, dramatically reducing solve time for incremental changes
2. **Frozen assignments**: Vessels already berthed are excluded from re-optimization
3. **Deviation penalty**: Changing a vessel's berth from the previous schedule incurs a cost, preventing schedule churn
4. **Disruption repair**: Late arrivals, equipment breakdowns, and weather events trigger re-optimization with frozen in-progress vessels

## 5.6 Feasibility Engine

The `FeasibilityChecker` provides **pre-solve constraint validation**:

- Checks all constraints without running the full CP-SAT solver
- Returns `FeasibilityReport` with per-constraint pass/fail, severity, and margin values
- Generates UI-friendly hover tooltips via `get_reason_summary()`
- Supports **spec-backed constraints** via `ConstraintLibrary` when `PortMaster` is available
- **Score computation**: `score = 1.0 - (hard_fails / total) - (soft_fails / total × 0.3)`

---

# 6️⃣ COST ENGINE

The `CostEngine` computes detailed financial impacts:

| Cost Component | Formula | Default Rate |
|---------------|---------|-------------|
| Waiting cost (demurrage) | demurrage_rate × wait_hours | $500/hr |
| Fuel burn at anchorage | fuel_rate × wait_hours | $150/hr |
| Equipment rental | crane_rate × service_hours | $200/hr |
| SLA penalty | sla_rate × max(0, wait − SLA_limit) | $1,000/hr |
| Revenue | cargo_tons × revenue_rate | $2.50/ton |
| Idle berth cost | idle_rate × (horizon − busy_hours) per berth | $100/hr |
| **Net cost** | total_cost − revenue | — |

**Cost-aware optimization**: When `w_demurrage > 0` in the solver config, high-demurrage vessels are prioritized — their waiting cost is directly added to the objective function, causing the solver to minimize their wait time preferentially.

Cost rates are loaded from `ports/<name>/cost_config.json` when available; hardcoded defaults are flagged as "ASSUMPTION quality."

---

# 7️⃣ KPI ENGINE

The `KPICalculator` produces a `KPIDashboard` with 20+ metrics:

### Operational KPIs

| KPI | Computation | Significance |
|-----|------------|--------------|
| Avg waiting hours | Σ wait / n_vessels | Primary efficiency indicator |
| Max waiting hours | max(wait) | Worst-case experience |
| Berth utilization % | Σ service_hours / (n_berths × horizon) × 100 | Asset utilization |
| SLA compliance % | (1 − violations / n_vessels) × 100 | Contract adherence |
| Preferred berth % | preferred_assignments / total × 100 | Contract satisfaction |

### Financial KPIs

| KPI | Source | Significance |
|-----|--------|--------------|
| Total revenue | Cost engine | Cargo handling income |
| Total cost | Cost engine | Demurrage + fuel + equipment + penalties |
| Revenue per hour | revenue / horizon_hours | Throughput efficiency |
| Cost per vessel | total_cost / n_vessels | Per-unit economics |
| Throughput (tons/hr) | total_cargo / horizon_hours | Cargo processing rate |

---

# 8️⃣ UNCERTAINTY ENGINE

## 8.1 Monte Carlo Simulation

The `UncertaintyEngine` runs N=200 scenarios (configurable) with perturbations:

| Perturbation | Distribution | Default Parameters |
|-------------|-------------|-------------------|
| ETA noise | Gaussian | μ=0, σ=120 minutes |
| Weather disruption | Bernoulli | p=0.05 per scenario |
| Equipment failure | Bernoulli | p=0.02 per berth per scenario |
| Tide forecast error | Gaussian | μ=0, σ=0.3m |

### Output Metrics

- **Expected objective**: Mean objective value across feasible scenarios
- **Value-at-Risk (VaR)**: 95th percentile objective (worst-case planning)
- **Feasibility rate**: % of scenarios that produce a valid schedule
- **Assignment stability**: How often the same vessel→berth assignment appears across scenarios
- **Risk score**: `1.0 − (0.4 × feasibility_rate + 0.3 × stability + 0.3 × (1 − CV))`

## 8.2 Limitations

- Scenarios are **independent** (no temporal correlation between perturbations)
- No **stochastic optimization** — each scenario runs a deterministic solver
- ETA distributions are synthetic Gaussian, not learned from historical patterns
- Weather is modeled as binary (disruption or not), not continuous severity

---

# 9️⃣ SIMULATION ENGINE / DIGITAL TWIN

The `PortDigitalTwin` is an **event-driven simulation**:

### Event Types
- `arrival` → Try to assign vessel to first available feasible berth
- `departure` → Free berth, try to assign waiting vessels
- `weather_start/end` → Pause/resume all operations
- `breakdown_start/end` → Disable/enable specific berth

### Capabilities
- **Policy comparison**: Run same vessel sequence under different `SchedulerConfig` policies
- **Disruption injection**: Add weather events and equipment breakdowns at specific times
- **KPI tracking**: Average/max waiting, berth utilization, disruptions processed

### Use Cases
- What-if scenario exploration before deploying policy changes
- Training environment for future RL agent (Phase 7)
- Performance benchmarking across configurations

---

# 🔟 EXPLANATION ENGINE

## 10.1 Structured Explanation Engine

The `StructuredExplanationEngine` generates **deterministic, feature-level justifications** organized into 4 categories:

| Category | Examples |
|----------|---------|
| **Physical** | LOA fit margin, draft clearance, beam utilization |
| **Operational** | Equipment compatibility, vessel type match, cargo alignment |
| **Performance** | Service time prediction, delay estimate, uncertainty bounds |
| **Commercial** | SLA compliance risk, demurrage exposure, contract preference |

Each explanation includes:
- `compact_summary` — One-line reason for table display
- `get_pros()` / `get_cons()` — Structured advantages/disadvantages
- `final_summary` — Narrative paragraph
- `trade_off_sentence` — Comparison with rank-1 option

## 10.2 Agentic Explainer

The `AgenticExplainer` provides higher-level analysis:

- **Trade-off analysis**: Compares all assignments across waiting time, service time, and cost
- **What-if simulation**: Runs baseline vs. modified config, reports KPI deltas
- **Sensitivity analysis**: Sweeps a lever (e.g., `w_waiting`) across values, measures metric response

### Why Explainability Matters in Maritime

Port operations teams make **safety-critical decisions**. An unexplainable AI recommendation will be ignored. BAOS AI provides:
- Per-constraint pass/fail with margin values
- Data provenance tags (spec-verified vs. history-derived)
- Uncertainty ranges on all predictions
- Cost impact estimates for every assignment
