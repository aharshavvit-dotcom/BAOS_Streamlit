"""
Dynamic Tooltip Builder — Assembles hover content from engine outputs.

Every tooltip line is generated from actual constraint evaluation,
cost computation, feasibility check, or confidence decomposition.
No hardcoded strings.
"""
from __future__ import annotations

from typing import Optional


def build_assignment_tooltip(
    assignment,
    vessel=None,
    berth=None,
    cost_bd=None,
    confidence=None,
    feas_report=None,
) -> str:
    """
    Build a fully dynamic HTML tooltip for a vessel assignment.

    Every line originates from engine outputs — zero static text.

    Args:
        assignment: AssignmentResult from solver
        vessel: VesselInput (for LOA, draft, cargo)
        berth: BerthInput (for depth, cranes)
        cost_bd: CostBreakdown from CostEngine
        confidence: ConfidenceResult from ConfidenceCalculator
        feas_report: FeasibilityReport from FeasibilityChecker

    Returns:
        HTML string for tooltip content
    """
    lines = []
    vname = assignment.vessel_name or assignment.vessel_id

    # Header
    lines.append(
        f"<div style='font-weight:700;font-size:13px;margin-bottom:6px;"
        f"border-bottom:1px solid #e2e8f0;padding-bottom:4px;color:#1e293b;'>"
        f"{vname}</div>"
    )

    # Schedule metrics (from solver result)
    lines.append(
        f"<div style='color:#475569;'>⏱ Start: {assignment.start_minutes/60:.1f}h "
        f"→ End: {assignment.end_minutes/60:.1f}h</div>"
    )
    lines.append(
        f"<div style='color:#475569;'>🔧 Service: {assignment.service_minutes/60:.0f}h "
        f"· Wait: {assignment.waiting_minutes/60:.1f}h</div>"
    )

    # Vessel physical specs (from vessel data)
    if vessel:
        specs = []
        if hasattr(vessel, 'loa_m') and vessel.loa_m:
            specs.append(f"LOA {vessel.loa_m:.0f}m")
        if hasattr(vessel, 'draft_m') and vessel.draft_m:
            specs.append(f"Draft {vessel.draft_m:.1f}m")
        if hasattr(vessel, 'cargo_tons') and vessel.cargo_tons:
            specs.append(f"Cargo {vessel.cargo_tons:,.0f}t")
        if specs:
            lines.append(f"<div style='color:#475569;'>🚢 {' · '.join(specs)}</div>")

    # Clearance / constraint slack (from vessel + berth data)
    if vessel and berth:
        if hasattr(berth, 'max_draft_m') and hasattr(vessel, 'draft_m'):
            clearance = berth.max_draft_m - vessel.draft_m
            lines.append(
                f"<div style='color:#475569;'>📐 Draft clearance: "
                f"{clearance:.1f}m</div>"
            )
        if hasattr(berth, 'max_loa_m') and hasattr(vessel, 'loa_m'):
            loa_slack = berth.max_loa_m - vessel.loa_m
            lines.append(
                f"<div style='color:#475569;'>📏 LOA margin: "
                f"{loa_slack:.0f}m</div>"
            )

    # Cost breakdown (from CostEngine output)
    if cost_bd:
        lines.append(
            f"<div style='margin-top:4px;border-top:1px solid #f1f5f9;padding-top:4px;'>"
            f"<div style='color:#475569;'>💲 Waiting: ${cost_bd.waiting_cost:,.0f} "
            f"· Fuel: ${cost_bd.fuel_burn_cost:,.0f}</div>"
            f"<div style='color:#475569;'>🔩 Equipment: ${cost_bd.equipment_rental:,.0f} "
            f"· SLA Penalty: ${cost_bd.sla_penalty:,.0f}</div>"
            f"<div style='font-weight:700;color:#1e293b;'>Net: ${cost_bd.net_cost:,.0f}</div>"
            f"</div>"
        )

    # Confidence decomposition (from ConfidenceCalculator)
    if confidence:
        lines.append(
            f"<div style='margin-top:4px;border-top:1px solid #f1f5f9;padding-top:4px;'>"
            f"<div style='color:#475569;'>⭐ Confidence: {confidence.confidence_pct:.0f}% "
            f"({confidence.risk_level})</div>"
            f"<div style='color:#94a3b8;font-size:11px;'>"
            f"Feasibility: {confidence.feasibility_stability:.2f} · "
            f"Prediction: {confidence.prediction_certainty:.2f} · "
            f"Historical: {confidence.historical_match:.2f}</div>"
            f"</div>"
        )

    # Feasibility check details (from FeasibilityChecker)
    if feas_report and hasattr(feas_report, 'checks'):
        feas_lines = []
        for check in feas_report.checks:
            icon = "✅" if check.passed else "❌"
            feas_lines.append(
                f"<div style='color:{'#475569' if check.passed else '#ef4444'};font-size:11px;'>"
                f"{icon} {check.name}: {check.detail}</div>"
            )
        if feas_lines:
            lines.append(
                f"<div style='margin-top:4px;border-top:1px solid #f1f5f9;padding-top:4px;'>"
                + "".join(feas_lines)
                + "</div>"
            )

    # Status flags (from assignment data — not hardcoded)
    flags = []
    if assignment.sla_exceeded:
        excess_h = getattr(assignment, 'sla_excess_minutes', 0) / 60
        flags.append(
            f"<span style='color:#ef4444;'>⚠ SLA exceeded by {excess_h:.1f}h</span>"
        )
    if assignment.is_preferred_berth:
        flags.append(f"<span style='color:#10b981;'>⭐ Preferred berth match</span>")

    if flags:
        lines.append(
            "<div style='margin-top:4px;'>"
            + "".join(f"<div>{f}</div>" for f in flags)
            + "</div>"
        )

    return "".join(lines)


def build_confidence_tooltip(
    vessel_name: str,
    orig_conf: float,
    curr_conf: float,
    confidence_detail=None,
    feas_report=None,
) -> str:
    """
    Build a dynamic tooltip for the Confidence table row.

    Args:
        vessel_name: Vessel display name
        orig_conf: Original baseline confidence %
        curr_conf: Current confidence %
        confidence_detail: ConfidenceResult object
        feas_report: FeasibilityReport from checker

    Returns:
        Plain text tooltip string for HTML title attribute
    """
    lines = [f"{vessel_name}"]
    lines.append(f"Baseline: {orig_conf:.0f}% → Current: {curr_conf:.0f}%")

    delta = curr_conf - orig_conf
    if abs(delta) > 0.5:
        direction = "improved" if delta > 0 else "degraded"
        lines.append(f"Change: {delta:+.0f}% ({direction})")

    if confidence_detail:
        lines.append(
            f"Decomposition: "
            f"Feasibility={confidence_detail.feasibility_stability:.2f}, "
            f"Prediction={confidence_detail.prediction_certainty:.2f}, "
            f"Historical={confidence_detail.historical_match:.2f}"
        )
        lines.append(f"Risk Level: {confidence_detail.risk_level}")

    if feas_report and hasattr(feas_report, 'checks'):
        failed = [c for c in feas_report.checks if not c.passed]
        if failed:
            lines.append(f"Failed checks: " + ", ".join(c.name for c in failed))

    return "\n".join(lines)
