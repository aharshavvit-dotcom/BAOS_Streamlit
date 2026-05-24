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
