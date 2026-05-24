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



# BAOS AI — Technical Documentation (Part 2)

## Sections 11–20: Decision Engine, Data Layer, API, UI, Testing, Deployment, Roadmap

---

# 1️⃣1️⃣ DECISION ENGINE — RECOMMENDER PIPELINE

## 11.1 Single-Vessel Recommendation Flow

The `recommend_berth()` function in `decision_engine/recommender.py` implements a **6-stage pipeline**:

```
Stage 1: Port-Wide Pre-Validation
    └─ Reject if vessel exceeds ALL berths' physical limits
Stage 2: Per-Berth Feasibility Filtering
    └─ ConstraintLibrary (spec) or fallback heuristic checks
Stage 3: ML Feature Construction
    └─ build_inference_features() for each eligible berth
Stage 4: ML Prediction (4 models)
    └─ Suitability, Service Time (P25/P50/P75), Delay (P25/P50/P75)
Stage 5: Ranking & Confidence Scoring
    └─ DecisionRanker + ConfidenceCalculator (4-factor)
Stage 6: Explanation Generation
    └─ StructuredExplanationEngine with comparison insights
```

### Stage 1: Port-Wide Pre-Validation

Before evaluating individual berths, `_pre_validate_vessel_params()` checks if the vessel can fit at **any** berth:

- Computes realistic port limits by ignoring placeholder values (≥500m LOA, ≥200m beam, ≥30m draft, ≥500K DWT)
- If vessel exceeds every berth's maximum in any dimension, returns a `BerthOption(berth_code="NONE")` with detailed rejection reasons
- **Why placeholders are detected**: Many port configs use 999 or 0 as "unknown" — these must not block valid vessels

### Stage 2: Per-Berth Feasibility

Two paths depending on data availability:

**Path A — Spec-Backed (ConstraintLibrary available)**:
```python
feas_result = constraint_lib.check_feasibility(vessel_dict, berth_code)
if feas_result.feasible:
    score = constraint_lib.compute_suitability_score(vessel_dict, berth_code)
    bi["_data_quality"] = feas_result.data_quality.value  # GREEN/YELLOW/RED
```

**Path B — History-Derived Fallback**:
```python
# Check LOA, beam, draft against berth limits (ignoring placeholders)
# Compute compatibility score via vessel_type_knowledge
if compat_score >= 30:  # Threshold: 30% minimum compatibility
    eligible_berths[bc] = bi
```

### Stage 3: Feature Construction

For each eligible berth, `build_inference_features()` creates a single-row DataFrame with 20+ features, aligned to training columns:

```python
feat = build_inference_features(vessel, berth_info, port_config, congestion)
if train_cols:
    for c in train_cols:
        if c not in feat.columns:
            feat[c] = 0  # Zero-fill missing columns
    feat = feat[train_cols]  # Exact column ordering
```

### Stage 4: ML Predictions with Uncertainty

Each model produces **point estimate + confidence interval**:

```python
svc_quant = stp.predict_with_uncertainty(feat)
# Returns QuantilePrediction(point=24.5, lower=20.0, upper=30.0, confidence_width=10.0)

dly_quant = dp.predict_with_uncertainty(feat)
# Returns QuantilePrediction(point=3.2, lower=1.5, upper=5.8, confidence_width=4.3)
```

### Stage 5: Confidence Scoring

The `ConfidenceCalculator` uses a **4-factor weighted model**:

```
Confidence = α × FeasibilityStability
           + β × PredictionCertainty
           + γ × HistoricalMatch
           + δ × CompatibilityScore
           × DataQualityMultiplier
```

| Factor | Weight | Computation |
|--------|--------|-------------|
| FeasibilityStability (α=0.25) | `1 - (tight_constraints / total)` | Constraint with margin < 2m = "tight" |
| PredictionCertainty (β=0.20) | `f(variance, scenario_stability, solver_quality) - uncertainty_penalty` | Incorporates quantile regression width |
| HistoricalMatch (γ=0.20) | Cosine similarity between current and top-5 historical cases | 0.50 default when no history |
| CompatibilityScore (δ=0.35) | vessel-berth equipment/type match (0–100 → 0–1) | From ConstraintLibrary or vessel_type_knowledge |

**Data Quality Gate Multiplier**:

| Gate | Multiplier | Meaning |
|------|-----------|---------|
| GREEN | 1.00 | Spec-verified data |
| YELLOW | 0.92 | Partially spec-backed |
| RED | 0.80 | History-derived only |

**Risk Levels**: ≥85% → Low, 65–84% → Medium, <65% → High

## 11.2 ML-Solver Bridge

The `decision_engine/ml_enrichment.py` module bridges ML predictions with the CP-SAT solver:

- `enrich_vessels_with_ml()` predicts service time for each vessel across all eligible berths
- Takes the **median** prediction across berths as the vessel's expected service time
- Only overrides default service times (0 or 1440 minutes), preserving user-specified values
- Uses uncertainty-aware predictions when available (`predict_with_uncertainty()`)

---

# 1️⃣2️⃣ DATA LAYER ARCHITECTURE

## 12.1 Storage Model

```
ports/
└── chennai/
    ├── port_config.json       # Berth definitions, service time stats, port metadata
    ├── history.csv            # Cleaned historical port-call records
    ├── cost_config.json       # Financial parameters (demurrage rates, etc.)
    └── models/
        ├── service_time.pkl          # Trained ServiceTimePredictor (P25/P50/P75)
        ├── berth_suitability.pkl     # Trained BerthSuitabilityModel
        ├── delay_predictor.pkl       # Trained DelayPredictor (P25/P50/P75)
        ├── decision_ranker.pkl       # DecisionRanker weights
        ├── feature_columns.json      # Training feature column order
        ├── metadata.json             # Training metadata + evaluation results
        └── versions/
            └── metadata_20260510_120000.json  # Versioned training snapshots
```

## 12.2 Port Store API (`data_layer/port_store.py`)

| Function | Purpose |
|----------|---------|
| `load_port_config(port)` | Load port_config.json as dict |
| `load_history(port)` | Load history.csv as DataFrame |
| `is_trained(port)` | Check if models/ directory has trained models |
| `get_models_dir(port)` | Return Path to models/ directory |
| `list_ports()` | List all ports with config |
| `get_model_info(port)` | Load metadata.json for training info |

## 12.3 Spec Ingestion (`data_layer/spec_ingest.py`)

When official port specification Excel sheets are available, `build_port_master()` creates a `PortMaster` object with:

- **Berth configurations**: From `Berth_configurations.xlsx` — physical limits, equipment, vessel types
- **Operational capabilities**: From `Operational_Capability_of_Berth.xlsx` — commodities, handling rates
- **Quality flags**: `spec_loaded`, `operational_loaded` booleans indicating data provenance

The `ConstraintLibrary` wraps `PortMaster` to provide:
- `check_feasibility(vessel, berth)` → `FeasibilityResult` with per-constraint checks and data quality gate
- `compute_suitability_score(vessel, berth)` → 0–100 composite score

## 12.4 Vessel Type Knowledge (`optimization_engine/vessel_type_knowledge.py`)

A **domain knowledge module** that provides equipment compatibility scoring:

```python
score, matched, total = compute_compatibility_score(
    vessel_type="Crude Oil Tanker",
    cargo_type="Crude Oil",
    equipment_types=["SBM", "hose", "boom"],
    allowed_vessel_types=["Crude Oil Tanker", "LPG Carrier"],
)
# Returns: score=85, matched=["SBM", "hose"], total=3
```

The scoring considers:
- Exact match between vessel type and allowed types (40 points)
- Equipment compatibility for the vessel's cargo handling needs (30 points)
- Cargo type alignment with berth specialization (30 points)
- Minimum threshold: 30% to be considered eligible

---

# 1️⃣3️⃣ API LAYER

## 13.1 FastAPI Endpoints

| Method | Endpoint | Description | Key Parameters |
|--------|---------|-------------|---------------|
| GET | `/api/v1/ports` | List all ports with training status | — |
| POST | `/api/v1/optimize` | Multi-vessel CP-SAT optimization | `port_code`, `vessels[]`, `config{}` |
| GET | `/api/v1/schedule/{port}` | Last computed schedule | — |
| POST | `/api/v1/what-if` | What-if scenario comparison | `baseline_config`, `modified_config` |
| GET | `/api/v1/kpis/{port}` | KPI dashboard | — |
| POST | `/api/v1/feasibility` | Vessel-berth feasibility matrix | `port_code`, `vessels[]` |
| GET | `/health` | Health check | — |

## 13.2 Request/Response Schema

### OptimizeRequest

```json
{
  "port_code": "chennai",
  "vessels": [
    {
      "vessel_id": "V001",
      "name": "MV Explorer",
      "vessel_type": "Container Ship",
      "loa_m": 280.0,
      "beam_m": 40.0,
      "draft_m": 12.5,
      "cargo_type": "Container",
      "cargo_tons": 45000,
      "eta_minutes": 0,
      "service_time_minutes": 1440,
      "priority": 100,
      "sla_max_wait_minutes": 720,
      "demurrage_cost_per_hr": 800.0,
      "needs_tug": true,
      "needs_pilot": true,
      "customs_cleared": true
    }
  ],
  "config": {
    "w_waiting": 1.0,
    "w_sla_penalty": 2.0,
    "max_solve_seconds": 30
  },
  "pilot_capacity": 2,
  "tug_capacity": 3
}
```

### OptimizeResponse

```json
{
  "status": "OPTIMAL",
  "solve_time_sec": 1.234,
  "objective_value": 2450.0,
  "assignments": [
    {
      "vessel_id": "V001",
      "vessel_name": "MV Explorer",
      "berth_code": "B3",
      "berth_name": "Container Berth 3",
      "start_minutes": 15,
      "end_minutes": 1455,
      "waiting_minutes": 15,
      "service_minutes": 1440,
      "sla_exceeded": false,
      "is_preferred_berth": true
    }
  ],
  "unassigned_vessels": [],
  "kpis": {
    "avg_waiting_hours": 0.25,
    "berth_utilization_pct": 42.8,
    "sla_compliance_pct": 100.0
  },
  "cost_summary": {
    "total_waiting_cost": 125.00,
    "total_cost": 29925.00,
    "total_revenue": 112500.00,
    "net_cost": -82575.00
  },
  "explanations": [...]
}
```

## 13.3 Architecture Decisions

- **CORS**: Open (`allow_origins=["*"]`) for development; should be restricted in production
- **Schedule caching**: Last schedule per port cached in `_last_schedules` dict (in-memory; lost on restart)
- **Port Master loading**: Lazy-loaded from spec sheets; cached per request
- **Error handling**: HTTP 404 for missing ports, HTTP 500 for solver failures

---

# 1️⃣4️⃣ UI LAYER (STREAMLIT)

## 14.1 Multi-Page Application Structure

| Page | Purpose | Key Components |
|------|---------|---------------|
| **Home** | Dashboard overview | Port summary, vessel counts, quick actions |
| **Get Recommendation** | Single-vessel AI recommendation | Vessel input form → ranked berth cards with structured explanations |
| **Optimizer Dashboard** | Multi-vessel scheduling | Gantt timeline, assignment table, KPI cards, cost breakdown |
| **Port Configuration** | Berth management | Editable berth table, equipment config, save/load |
| **Training** | ML model management | Train button, evaluation metrics, feature importances |
| **Scenario Analysis** | What-if comparison | Baseline vs. modified config, KPI delta visualization |

## 14.2 Recommendation Page Flow

```
User Input (vessel dimensions, type, cargo)
    │
    ▼
recommend_berth(vessel, port_name, top_k=all)
    │
    ▼
┌─────────────────────────────────┐
│  Top-3 Recommendation Cards     │
│  ┌─────┐ ┌─────┐ ┌─────┐       │
│  │ #1  │ │ #2  │ │ #3  │       │
│  │85%  │ │72%  │ │61%  │       │
│  │conf │ │conf │ │conf │       │
│  └─────┘ └─────┘ └─────┘       │
├─────────────────────────────────┤
│  Full Ranked Table (all berths) │
│  With compact_reason per row    │
├─────────────────────────────────┤
│  Structured Explanation Panel   │
│  Physical | Operational |       │
│  Performance | Commercial       │
└─────────────────────────────────┘
```

## 14.3 Optimizer Dashboard

The dashboard integrates all engines:

1. **Assignment Table**: Vessel → berth mapping with waiting time, service time, SLA status
2. **Gantt Timeline**: Interactive timeline with drag-and-drop (berth × time grid)
3. **KPI Cards**: 8 key metrics from `KPICalculator`
4. **Cost Breakdown**: Per-vessel and aggregate cost analysis from `CostEngine`
5. **Confidence Panel**: 4-factor confidence with component breakdown
6. **Feasibility Matrix**: Color-coded grid (green/yellow/red) for all vessel-berth pairs

---

# 1️⃣5️⃣ CONFIDENCE SCORING — DEEP DIVE

## 15.1 Why Custom Confidence (Not Model Probability)

ML model probabilities (e.g., RandomForest `predict_proba`) are **uncalibrated** — they reflect relative ranking, not true confidence. BAOS AI's confidence score integrates **multiple orthogonal signals**:

| Signal | What Model Probability Misses |
|--------|------------------------------|
| Constraint margins | Model doesn't know physical feasibility tightness |
| Data quality | Model trained on mixed-quality data can't self-assess |
| Historical precedent | Model can't distinguish novel vs. seen-before scenarios |
| Prediction uncertainty | Single-point probability ignores ensemble variance |

## 15.2 Confidence Delta Analysis

The `compute_delta()` method compares two confidence results (e.g., before/after an override):

```python
delta = conf_calc.compute_delta(original_conf, override_conf)
# Returns:
# {
#   "original": 85.2,
#   "new": 71.8,
#   "delta": -13.4,
#   "direction": "degraded",
#   "reasons": [
#     "Confidence dropped by 13.4%",
#     "Feasibility stability decreased (90% → 65%)",
#     "New tight constraints: LOA margin: TIGHT (margin 3.2m)"
#   ]
# }
```

---

# 1️⃣6️⃣ RL ENGINE (FUTURE — PHASE 7)

## 16.1 Design

The `rl_engine/weight_agent.py` contains a **stub** for future reinforcement learning:

| Component | Design |
|-----------|--------|
| **State** | Berth occupancy vector + queue length + resource availability + time features |
| **Action** | Weight adjustments for optimizer objective (w_waiting, w_idle, w_sla, etc.) |
| **Reward** | `revenue − waiting_penalty − (SLA_violations × 1000) − (idle_hours × 50)` |
| **Algorithm** | PPO or DQN (planned) |
| **Training** | Offline via Digital Twin simulation trajectories |

## 16.2 Why Not Implemented Yet

- Requires mature Digital Twin (Phase 8) for training environment
- Real port data needed for realistic reward calibration
- Current static weights perform well for the PoC scope

---

# 1️⃣7️⃣ TECHNOLOGY STACK

| Layer | Technology | Version | Purpose |
|-------|-----------|---------|---------|
| **Optimization** | Google OR-Tools CP-SAT | ≥9.9 | Constraint programming solver |
| **ML** | scikit-learn | ≥1.3 | GBR, Random Forest, cross-validation |
| **Data** | pandas / numpy | ≥2.0 / ≥1.24 | Data manipulation, feature engineering |
| **API** | FastAPI + uvicorn | ≥0.110 / ≥0.27 | REST API server |
| **UI** | Streamlit | ≥1.30 | Interactive dashboard |
| **Visualization** | Altair | ≥5.0 | Charts and Gantt timelines |
| **Excel** | openpyxl | ≥3.1 | Spec sheet ingestion |
| **Statistics** | scipy | ≥1.12 | Statistical computations |
| **Language** | Python | 3.10+ | Core runtime |

---

# 1️⃣8️⃣ CONFIGURATION ARCHITECTURE

## 18.1 BerthSchedulerConfig — 4-Level Priority Lookup

The `BerthSchedulerConfig` supports granular per-berth, per-ship-type weight configuration:

```
Lookup priority (highest → lowest):
1. berth_overrides[berth_code].ship_type_overrides[ship_type]  — Most specific
2. berth_overrides[berth_code]                                  — Berth-level
3. global_ship_type_overrides[ship_type]                        — Ship-type-level
4. Global defaults                                              — Fallback
```

This enables configurations like:
- "Container berths should prioritize waiting time reduction" (berth-level)
- "Tankers always get higher SLA penalty weight" (ship-type-level)
- "Berth B5 + LPG Carriers get custom throughput weight" (berth + type)

## 18.2 Solver Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `horizon_minutes` | 10,080 (7 days) | Planning window |
| `max_solve_seconds` | 30 | CP-SAT time limit |
| `w_waiting` | 1.0 | Waiting time weight in objective |
| `w_idle` | 0.3 | Idle berth cost weight |
| `w_sla_penalty` | 2.0 | SLA violation penalty weight |
| `w_contract_bonus` | 0.5 | Preferred berth bonus weight |
| `w_throughput` | 0.5 | Cargo throughput weight |
| `w_demurrage` | 0.0 | Demurrage cost weight |
| `w_deviation` | 0.3 | Schedule stability weight |
| `enable_fcfs` | true | First-Come-First-Served ordering |
| `enable_goi_override` | false | Government priority override |
| `min_ukc_m` | 0.5 | Minimum under-keel clearance |

---

# 1️⃣9️⃣ ERROR HANDLING & EDGE CASES

## 19.1 Solver Failures

| Scenario | Handling |
|----------|---------|
| INFEASIBLE | Return all vessels as unassigned; UI shows "No feasible schedule" |
| TIMEOUT | Return best feasible solution found (status=FEASIBLE vs OPTIMAL) |
| No vessels | Return empty assignments with zero KPIs |
| No berths | Raise configuration error before solver |

## 19.2 ML Fallbacks

| Scenario | Handling |
|----------|---------|
| Port not trained | `recommend_berth()` raises `RuntimeError` |
| Model file missing | Graceful degradation with default predictions |
| Feature column mismatch | Zero-fill missing columns, reorder to training order |
| Prediction exception | Fall back to hardcoded defaults (12h service, 3h delay) |
| No eligible berths | Return `BerthOption(berth_code="NONE")` with per-berth rejection reasons |

## 19.3 Data Quality Edge Cases

| Issue | Detection | Mitigation |
|-------|-----------|-----------|
| Placeholder values (999, 0) | `_is_realistic()` threshold checks | Skip constraint check for that dimension |
| Negative time durations | `*_neg_flag` columns in data_prep | Flagged but not dropped (may indicate data entry error) |
| Missing vessel dimensions | Check `> 0` before ratio computation | Use estimated defaults (beam ≈ LOA/6.5) |
| Empty history | `load_history()` returns empty DataFrame | Training fails gracefully with descriptive error |

---

# 2️⃣0️⃣ FUTURE ROADMAP

## 20.1 Near-Term (Phase 7–8)

| Feature | Description | Status |
|---------|-------------|--------|
| RL Weight Tuning | PPO agent learns optimal objective weights from Digital Twin trajectories | Stub implemented |
| Live AIS Integration | Real-time vessel tracking for dynamic ETA updates | Planned |
| Stochastic Programming | Replace Monte Carlo + deterministic solver with 2-stage stochastic optimization | Planned |

## 20.2 Medium-Term (Phase 9–10)

| Feature | Description |
|---------|-------------|
| Multi-Port Optimization | Coordinate berth assignments across connected ports |
| Fleet-Level Scheduling | Optimize from shipping line perspective (not just port) |
| Deep Learning Models | Transformer-based service time prediction for complex temporal patterns |
| Automated Retraining | Detect feature drift and trigger retraining pipeline |

## 20.3 Long-Term

| Feature | Description |
|---------|-------------|
| Digital Twin 2.0 | Full 3D port simulation with crane movements and truck scheduling |
| Federated Learning | Train models across ports without sharing sensitive data |
| Carbon Optimization | Include emissions in objective function for green port operations |
| Autonomous Scheduling | Fully autonomous 24/7 scheduling with human-in-the-loop override |

---

# 📎 APPENDIX

## A. File Index

| File | Lines | Purpose |
|------|-------|---------|
| `optimization_engine/constraint_model.py` | 996 | CP-SAT model with 17 constraints |
| `optimization_engine/scheduler.py` | ~200 | Rolling horizon scheduler |
| `optimization_engine/feasibility_checker.py` | ~300 | Pre-solve constraint validation |
| `optimization_engine/constraint_library.py` | ~400 | Spec-backed constraint engine |
| `optimization_engine/vessel_type_knowledge.py` | ~200 | Equipment compatibility scoring |
| `decision_engine/recommender.py` | 714 | Full recommendation pipeline |
| `decision_engine/confidence.py` | 481 | 4-factor confidence calculator |
| `decision_engine/ml_enrichment.py` | 152 | ML-solver bridge |
| `training_engine/feature_builder.py` | 350 | Feature engineering (20+ features) |
| `training_engine/ml_models.py` | 517 | 4 ML model definitions |
| `training_engine/trainer.py` | 178 | Training pipeline orchestrator |
| `cost_engine/cost_model.py` | 247 | Financial cost modeling |
| `kpi_engine/kpi_calculator.py` | 160 | KPI dashboard computation |
| `uncertainty_engine/monte_carlo.py` | 308 | Monte Carlo simulation |
| `simulation_engine/digital_twin.py` | 274 | Event-driven port simulation |
| `explanation_engine/explainer.py` | 483 | Agentic AI explainer |
| `api/endpoints.py` | 408 | FastAPI REST API |
| `data_prep.py` | 158 | Raw data preparation |
| `config.py` | 349 | Port configuration builder |
| `rl_engine/weight_agent.py` | 88 | RL agent stub |

## B. Glossary

| Term | Definition |
|------|-----------|
| **LOA** | Length Overall — total vessel length in meters |
| **UKC** | Under-Keel Clearance — distance between hull bottom and seabed |
| **DWT** | Dead Weight Tonnage — vessel's cargo carrying capacity |
| **ETA** | Estimated Time of Arrival |
| **EOSP** | End of Sea Passage — vessel reaches port approach |
| **POB** | Pilot on Board — pilot boards vessel |
| **ALL FAST** | All mooring lines secured — vessel berthed |
| **FCFS** | First Come, First Served scheduling policy |
| **GoI** | Government of India — priority vessel override |
| **SLA** | Service Level Agreement — contractual wait time guarantee |
| **CP-SAT** | Constraint Programming with Boolean Satisfiability |
| **GBR** | Gradient Boosting Regressor |
| **VaR** | Value at Risk — worst-case metric at confidence level |

## C. References

1. Google OR-Tools CP-SAT Documentation: https://developers.google.com/optimization
2. scikit-learn GradientBoostingRegressor: https://scikit-learn.org/stable/modules/ensemble.html
3. Bierwirth, C. & Meisel, F. (2015). "A follow-up survey of berth allocation and quay crane scheduling"
4. Iris, Ç. & Lam, J.S.L. (2019). "A review of energy efficiency in ports"

---

*Document generated from source code analysis of BAOS AI v3.0 — May 2026*


