"""
Interactive Gantt Timeline — Custom vis-timeline component.

All hover tooltips are dynamically assembled from engine outputs
via tooltip_builder. No hardcoded strings.
"""
from __future__ import annotations

import streamlit as st
from typing import Dict, List, Optional

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ui.tooltip_builder import build_assignment_tooltip


def render_interactive_gantt(
    assignments: list,
    vessels_dict: dict,
    berths_dict: dict,
    horizon_minutes: int = 10080,
    cost_breakdowns: Optional[list] = None,
    confidence_data: Optional[Dict[str, float]] = None,
    confidence_details: Optional[dict] = None,
    feas_reports: Optional[dict] = None,
    conflicts: Optional[Dict[str, List[str]]] = None,
    downtimes: Optional[list] = None,
    overrides: Optional[Dict[str, str]] = None,
) -> Optional[dict]:
    """
    Render the custom interactive drag-and-drop timeline component.

    All tooltip content is dynamically generated from engine outputs.

    Args:
        assignments: List of AssignmentResult
        vessels_dict: {vessel_id: VesselInput}
        berths_dict: {berth_code: BerthInput}
        horizon_minutes: Planning horizon in minutes
        cost_breakdowns: List of CostBreakdown (for tooltips)
        confidence_data: {vessel_id: confidence_pct}
        confidence_details: {vessel_id: ConfidenceResult} for decomposed tooltips
        feas_reports: {vessel_id: FeasibilityReport} for constraint details
        conflicts: {vessel_id: [conflict_description, ...]}
        downtimes: List of DowntimeWindowInput
        overrides: {vessel_id: berth_code} user overrides

    Returns:
        Dict event payload if drag-drop occurred, else None
    """
    from ui.components.timeline_component import render_custom_timeline
    from datetime import datetime, timedelta

    if not assignments:
        st.info("No assignments to display.")
        return None

    override_map = overrides or {}
    cost_map = {}
    if cost_breakdowns:
        cost_map = {bd.vessel_id: bd for bd in cost_breakdowns}

    conf_map = confidence_data or {}
    conf_detail_map = confidence_details or {}
    feas_map = feas_reports or {}
    conflict_map = conflicts or {}

    # Build berth groups for y-axis
    berth_codes = sorted(berths_dict.keys())
    
    groups = []
    for bc in berth_codes:
        berth = berths_dict[bc]
        berth_name = berth.berth_name or bc
        groups.append({
            "id": bc,
            "content": (
                f"<div style='font-size:12px;font-weight:700;color:#1e293b;'>{bc}</div>"
                f"<div style='font-size:10px;color:#94a3b8;'>{berth_name}</div>"
            )
        })

    # Prepare timeline items
    items = []
    now = datetime.now()
    
    # Color palette
    colors = [
        "#3b82f6", "#8b5cf6", "#06b6d4", "#10b981", "#f59e0b",
        "#ec4899", "#6366f1", "#14b8a6", "#f97316", "#a855f7",
    ]

    for i, a in enumerate(assignments):
        v = vessels_dict.get(a.vessel_id)
        b = berths_dict.get(a.berth_code)
        vessel_name = a.vessel_name or a.vessel_id

        if a.berth_code not in berth_codes:
            continue

        is_overridden = a.vessel_id in override_map
        has_conflict = a.vessel_id in conflict_map and conflict_map[a.vessel_id]
        has_sla_issue = a.sla_exceeded

        # Color coding from actual state flags
        if has_conflict:
            bg_color = "rgba(239,68,68,0.85)"
            border_color = "#dc2626"
        elif is_overridden:
            bg_color = "rgba(245,158,11,0.85)"
            border_color = "#d97706"
        elif has_sla_issue:
            bg_color = "rgba(249,115,22,0.85)"
            border_color = "#ea580c"
        else:
            base_color = colors[i % len(colors)]
            bg_color = f"{base_color}dd"
            border_color = base_color

        start_time = now + timedelta(minutes=a.start_minutes)
        end_time = now + timedelta(minutes=a.end_minutes)

        # Build dynamic tooltip from engine outputs
        hover_html = build_assignment_tooltip(
            assignment=a,
            vessel=v,
            berth=b,
            cost_bd=cost_map.get(a.vessel_id),
            confidence=conf_detail_map.get(a.vessel_id),
            feas_report=feas_map.get(a.vessel_id),
        )

        # Add override flag if applicable (from actual state)
        if is_overridden:
            hover_html += (
                "<div style='margin-top:4px;color:#f59e0b;font-weight:600;'>"
                "🔧 Berth override active</div>"
            )

        # Add conflict details (from actual conflict data)
        if has_conflict:
            for c in conflict_map[a.vessel_id][:3]:
                hover_html += f"<div style='color:#ef4444;'>❌ {c}</div>"

        items.append({
            "id": a.vessel_id,
            "group": a.berth_code,
            "content": vessel_name,
            "start": start_time.isoformat(),
            "end": end_time.isoformat(),
            "title": hover_html,
            "style": (
                f"background-color: {bg_color}; border-color: {border_color}; "
                f"color: white; padding: 4px;"
            )
        })
        
    # Add downtime blocks
    if downtimes:
        for i, dt in enumerate(downtimes):
            if dt.berth_code not in berth_codes:
                continue
            start_time = now + timedelta(minutes=dt.start_min)
            end_time = now + timedelta(minutes=dt.end_min)
            items.append({
                "id": f"dt_{i}",
                "group": dt.berth_code,
                "content": f"🚧 {dt.reason or 'Downtime'}",
                "start": start_time.isoformat(),
                "end": end_time.isoformat(),
                "type": "background",
                "style": "background-color: rgba(239,68,68,0.1);"
            })

    # Timeline options
    options = {
        "start": now.isoformat(),
        "end": (now + timedelta(
            minutes=min(horizon_minutes, max((a.end_minutes for a in assignments), default=1440) * 1.1)
        )).isoformat(),
    }

    # Legend (labels from actual state categories)
    legend_html = (
        '<div style="display:flex;gap:16px;margin:8px 0;font-size:11px;color:var(--text3);'
        'flex-wrap:wrap;">'
        '<span>🟦 Optimal</span>'
        '<span>🟧 Overridden</span>'
        '<span>🟥 Conflict</span>'
        '<span>🟠 SLA Risk</span>'
        '<span style="opacity:0.6;">▨ Downtime</span>'
        '</div>'
    )

    st.markdown(legend_html, unsafe_allow_html=True)
    
    # Render component
    event_data = render_custom_timeline(
        groups=groups, items=items, options=options, key="interactive_gantt_comp"
    )
    
    return event_data
