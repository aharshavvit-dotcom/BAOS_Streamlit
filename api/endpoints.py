"""
FastAPI REST API — Maritime Decision Intelligence Platform.

Endpoints:
  POST /api/v1/optimize          Run multi-vessel optimization
  POST /api/v1/recommend/{port}  Single vessel recommendation (legacy ML)
  GET  /api/v1/schedule/{port}   Get last schedule
  POST /api/v1/what-if           Run what-if scenario comparison
  GET  /api/v1/kpis/{port}       Get KPI dashboard
  GET  /api/v1/ports             List available ports
  POST /api/v1/feasibility       Check feasibility matrix
"""
from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data_layer.port_store import list_ports, port_exists, load_port_config, is_trained, get_model_info
from optimization_engine.constraint_model import (
    VesselInput, BerthInput, SchedulerConfig, ResourceInput,
    build_and_solve, OPTIMAL, FEASIBLE,
)
from optimization_engine.feasibility_checker import FeasibilityChecker
from optimization_engine.scheduler import RollingHorizonScheduler
from cost_engine.cost_model import CostEngine, CostConfig
from decision_engine.confidence import ConfidenceCalculator
from kpi_engine.kpi_calculator import KPICalculator
from explanation_engine.explainer import AgenticExplainer


# ── Pydantic Models ────────────────────────────────────────────────────────

class VesselRequest(BaseModel):
    vessel_id: str
    name: str = ""
    vessel_type: str = ""
    loa_m: float = 0.0
    beam_m: float = 0.0
    draft_m: float = 0.0
    cargo_type: str = ""
    cargo_tons: float = 0.0
    eta_minutes: int = 0
    service_time_minutes: int = 720
    priority: int = 100
    preferred_berths: List[str] = Field(default_factory=list)
    sla_max_wait_minutes: int = 1440
    demurrage_cost_per_hr: float = 0.0
    needs_tug: bool = True
    needs_pilot: bool = True
    customs_cleared: bool = True
    government_priority: bool = False


class OptimizeRequest(BaseModel):
    port_code: str
    vessels: List[VesselRequest]
    config: Optional[Dict[str, Any]] = None
    pilot_capacity: int = 2
    tug_capacity: int = 3


class WhatIfRequest(BaseModel):
    port_code: str
    vessels: List[VesselRequest]
    scenario_name: str = "What-If"
    change_description: str = ""
    baseline_config: Optional[Dict[str, Any]] = None
    modified_config: Dict[str, Any] = Field(default_factory=dict)


class FeasibilityRequest(BaseModel):
    port_code: str
    vessels: List[VesselRequest]


class AssignmentResponse(BaseModel):
    vessel_id: str
    vessel_name: str
    berth_code: str
    berth_name: str
    start_minutes: int
    end_minutes: int
    waiting_minutes: int
    service_minutes: int
    sla_exceeded: bool = False
    is_preferred_berth: bool = False


class OptimizeResponse(BaseModel):
    status: str
    solve_time_sec: float
    objective_value: float
    assignments: List[AssignmentResponse]
    unassigned_vessels: List[str]
    kpis: Dict[str, Any]
    cost_summary: Optional[Dict[str, Any]] = None
    explanations: Optional[List[Dict[str, Any]]] = None


class PortInfo(BaseModel):
    port_name: str
    trained: bool
    num_berths: int = 0
    model_info: Optional[Dict[str, Any]] = None


# ── FastAPI App ────────────────────────────────────────────────────────────

app = FastAPI(
    title="Maritime Decision Intelligence API",
    description="CP-SAT constraint-programming powered berth optimization API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache for last schedule per port
_last_schedules: Dict[str, OptimizeResponse] = {}


# ── Helper Functions ───────────────────────────────────────────────────────

def _vessel_req_to_input(vr: VesselRequest) -> VesselInput:
    return VesselInput(
        vessel_id=vr.vessel_id,
        name=vr.name,
        vessel_type=vr.vessel_type,
        loa_m=vr.loa_m,
        beam_m=vr.beam_m,
        draft_m=vr.draft_m,
        cargo_type=vr.cargo_type,
        cargo_tons=vr.cargo_tons,
        eta_minutes=vr.eta_minutes,
        service_time_minutes=vr.service_time_minutes,
        priority=vr.priority,
        preferred_berths=vr.preferred_berths,
        sla_max_wait_minutes=vr.sla_max_wait_minutes,
        demurrage_cost_per_hr=vr.demurrage_cost_per_hr,
        needs_tug=vr.needs_tug,
        needs_pilot=vr.needs_pilot,
        customs_cleared=vr.customs_cleared,
        government_priority=vr.government_priority,
    )


def _load_berths(port_code: str) -> List[BerthInput]:
    cfg = load_port_config(port_code)
    berths = []
    for b in cfg.get("berths", []):
        berths.append(BerthInput(
            berth_code=b.get("berth_code", ""),
            berth_name=b.get("berth_name", ""),
            max_loa_m=float(b.get("max_loa_m", 300)),
            max_beam_m=float(b.get("max_beam_m", 50)),
            max_draft_m=float(b.get("max_draft_m", 15)),
            depth_m=float(b.get("depth_m", 15)),
            allowed_vessel_types=b.get("allowed_vessel_types", []),
            allowed_cargo_types=b.get("supported_commodities", b.get("allowed_cargo_types", [])),
            equipment_types=b.get("equipment", []),
            allow_24x7=b.get("allow_24x7", True),
        ))
    return berths


def _load_port_master(port_code: str):
    """Load PortMaster from spec sheets if available. Returns None if not."""
    try:
        from data_layer.spec_ingest import build_port_master
        sample_data = _ROOT / "sample_data"
        berth_cfg = sample_data / "Berth_configurations.xlsx"
        ops_cap = sample_data / "Operational_Capability_of_Berth.xlsx"
        if berth_cfg.exists():
            return build_port_master(
                port_name=port_code,
                berth_config_path=str(berth_cfg),
                operational_capability_path=str(ops_cap) if ops_cap.exists() else None,
            )
    except Exception:
        pass
    return None


def _config_from_dict(d: Optional[Dict] = None) -> SchedulerConfig:
    if not d:
        return SchedulerConfig()
    return SchedulerConfig(**{
        k: v for k, v in d.items()
        if k in SchedulerConfig.__dataclass_fields__
    })


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/api/v1/ports", response_model=List[PortInfo])
def get_ports():
    """List all available ports with training status."""
    ports = list_ports()
    results = []
    for p in ports:
        trained = is_trained(p)
        cfg = load_port_config(p) if port_exists(p) else {}
        info = get_model_info(p) if trained else None
        results.append(PortInfo(
            port_name=p,
            trained=trained,
            num_berths=cfg.get("num_berths", 0),
            model_info=info,
        ))
    return results


@app.post("/api/v1/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest):
    """Run multi-vessel CP-SAT optimization."""
    if not port_exists(req.port_code):
        raise HTTPException(status_code=404, detail=f"Port '{req.port_code}' not found")

    # Convert inputs
    vessels = [_vessel_req_to_input(v) for v in req.vessels]
    berths = _load_berths(req.port_code)
    config = _config_from_dict(req.config)
    resources = [
        ResourceInput("pilot", capacity=req.pilot_capacity),
        ResourceInput("tug", capacity=req.tug_capacity),
    ]

    # Run optimizer
    scheduler = RollingHorizonScheduler(config)
    snapshot = scheduler.optimize(vessels, berths, resources=resources)
    result = snapshot.solver_result

    if result is None:
        raise HTTPException(status_code=500, detail="Solver returned no result")

    # Build assignment responses
    assignments = [
        AssignmentResponse(
            vessel_id=a.vessel_id,
            vessel_name=a.vessel_name,
            berth_code=a.berth_code,
            berth_name=a.berth_name,
            start_minutes=a.start_minutes,
            end_minutes=a.end_minutes,
            waiting_minutes=a.waiting_minutes,
            service_minutes=a.service_minutes,
            sla_exceeded=a.sla_exceeded,
            is_preferred_berth=a.is_preferred_berth,
        )
        for a in result.assignments
    ]

    # Cost computation
    vessels_dict = {v.vessel_id: v for v in vessels}
    berths_dict = {b.berth_code: b for b in berths}
    cost_engine = CostEngine()
    cost_summary = cost_engine.compute_schedule_cost(
        result.assignments, vessels_dict, berths_dict,
    )

    # AI explanations
    explainer = AgenticExplainer()
    explanations = []
    for a in result.assignments:
        exp = explainer.explain_assignment(a, result, vessels_dict, berths_dict)
        explanations.append({
            "vessel_id": exp.vessel_id,
            "berth_code": exp.berth_code,
            "headline": exp.headline,
            "reasons": exp.reasons,
            "trade_offs": exp.trade_offs,
            "cost_note": exp.cost_note,
        })

    response = OptimizeResponse(
        status=result.status_name,
        solve_time_sec=result.solve_time_sec,
        objective_value=result.objective_value,
        assignments=assignments,
        unassigned_vessels=result.unassigned_vessels,
        kpis=result.kpis,
        cost_summary={
            "total_waiting_cost": round(cost_summary.total_waiting_cost, 2),
            "total_fuel_cost": round(cost_summary.total_fuel_cost, 2),
            "total_equipment_cost": round(cost_summary.total_equipment_cost, 2),
            "total_sla_penalties": round(cost_summary.total_sla_penalties, 2),
            "total_revenue": round(cost_summary.total_revenue, 2),
            "total_cost": round(cost_summary.total_cost, 2),
            "net_cost": round(cost_summary.net_cost, 2),
        },
        explanations=explanations,
    )

    # Cache
    _last_schedules[req.port_code] = response
    return response


@app.get("/api/v1/schedule/{port_code}", response_model=Optional[OptimizeResponse])
def get_schedule(port_code: str):
    """Get the last computed schedule for a port."""
    if port_code not in _last_schedules:
        raise HTTPException(status_code=404, detail="No schedule computed yet for this port")
    return _last_schedules[port_code]


@app.post("/api/v1/what-if")
def what_if(req: WhatIfRequest):
    """Run a what-if scenario comparison."""
    if not port_exists(req.port_code):
        raise HTTPException(status_code=404, detail=f"Port '{req.port_code}' not found")

    vessels = [_vessel_req_to_input(v) for v in req.vessels]
    berths = _load_berths(req.port_code)
    baseline_cfg = _config_from_dict(req.baseline_config)
    modified_cfg = _config_from_dict(req.modified_config)

    explainer = AgenticExplainer()
    result = explainer.what_if(
        vessels, berths, baseline_cfg,
        req.scenario_name, req.change_description,
        modified_cfg,
    )

    return {
        "scenario_name": result.scenario_name,
        "change_description": result.change_description,
        "baseline_kpis": result.baseline_kpis,
        "scenario_kpis": result.scenario_kpis,
        "delta": result.delta,
        "impact_summary": result.impact_summary,
    }


@app.get("/api/v1/kpis/{port_code}")
def get_kpis(port_code: str):
    """Get KPI dashboard for last schedule of a port."""
    if port_code not in _last_schedules:
        raise HTTPException(status_code=404, detail="No schedule computed yet")

    schedule = _last_schedules[port_code]
    return schedule.kpis


@app.post("/api/v1/feasibility")
def check_feasibility(req: FeasibilityRequest):
    """Check feasibility matrix for vessels against port berths."""
    if not port_exists(req.port_code):
        raise HTTPException(status_code=404, detail=f"Port '{req.port_code}' not found")

    vessels = [_vessel_req_to_input(v) for v in req.vessels]
    berths = _load_berths(req.port_code)
    config = _config_from_dict(getattr(req, 'config', None))

    # Use spec-derived constraints when available
    port_master = _load_port_master(req.port_code)
    checker = FeasibilityChecker(config, port_master=port_master)

    matrix = {}
    for v in vessels:
        vessel_row = {}
        for b in berths:
            report = checker.check(v, b)
            vessel_row[b.berth_code] = {
                "feasible": report.feasible,
                "hard_violations": report.hard_violations,
                "soft_violations": report.soft_violations,
                "score": round(report.score, 3),
                "summary": report.violation_summary,
            }
        matrix[v.vessel_id] = vessel_row

    return {"port_code": req.port_code, "matrix": matrix}


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "ports": len(list_ports()),
        "timestamp": datetime.utcnow().isoformat(),
    }


# ── Entrypoint ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
