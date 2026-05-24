"""
Impact Banner — Visual delta comparison between original and modified schedules.

Displays side-by-side comparison of:
  - Objective value
  - Total waiting time
  - Total cost
  - Average confidence
  - SLA risk changes
"""
from __future__ import annotations

import streamlit as st


def render_impact_banner(impact) -> None:
    """
    Render a visual impact comparison banner.

    Args:
        impact: ScenarioImpact dataclass from ScenarioManager.apply_overrides()
    """
    if not impact or not impact.summary_lines:
        return

    # Determine overall sentiment
    has_degradation = (
        impact.waiting_delta_hours > 0.1
        or impact.cost_delta_pct > 0.5
        or impact.confidence_delta < -2
    )
    has_improvement = (
        impact.waiting_delta_hours < -0.1
        or impact.cost_delta_pct < -0.5
        or impact.confidence_delta > 2
    )

    if impact.conflicts:
        border_color = "#ef4444"
        icon = "❌"
        title = "Override Rejected"
    elif has_degradation and not has_improvement:
        border_color = "#f59e0b"
        icon = "⚠️"
        title = "Schedule Degradation"
    elif has_improvement and not has_degradation:
        border_color = "#10b981"
        icon = "✅"
        title = "Schedule Improved"
    else:
        border_color = "#3b82f6"
        icon = "🔄"
        title = "Schedule Modified"

    # Build delta cards
    deltas_html = ""

    if not impact.conflicts:
        metrics = [
            {
                "label": "Objective",
                "old": f"{impact.original_objective:,.0f}",
                "new": f"{impact.new_objective:,.0f}",
                "delta": impact.objective_delta_pct,
                "unit": "%",
                "inverse": True,  # Lower objective is better
            },
            {
                "label": "Total Wait",
                "old": f"{impact.original_objective:,.0f}",
                "new": f"{impact.new_objective:,.0f}",
                "delta": impact.waiting_delta_hours,
                "unit": "h",
                "inverse": True,
            },
            {
                "label": "Cost",
                "old": "",
                "new": "",
                "delta": impact.cost_delta_pct,
                "unit": "%",
                "inverse": True,
            },
            {
                "label": "Confidence",
                "old": f"{impact.confidence_original:.0f}%",
                "new": f"{impact.confidence_new:.0f}%",
                "delta": impact.confidence_delta,
                "unit": "%",
                "inverse": False,  # Higher confidence is better
            },
        ]

        for m in metrics:
            delta = m["delta"]
            if m["inverse"]:
                color = "#10b981" if delta < 0 else ("#ef4444" if delta > 0 else "#64748b")
            else:
                color = "#10b981" if delta > 0 else ("#ef4444" if delta < 0 else "#64748b")

            sign = "+" if delta > 0 else ""

            deltas_html += (
                f'<div style="flex:1;text-align:center;padding:8px;">'
                f'<div style="font-size:11px;color:var(--text3);margin-bottom:4px;">{m["label"]}</div>'
                f'<div style="font-size:18px;font-weight:700;color:{color};">'
                f'{sign}{delta:.1f}{m["unit"]}</div>'
                f'</div>'
            )

    # Summary lines
    summary_html = ""
    for line in impact.summary_lines:
        if line.startswith("⚠") or line.startswith("❌"):
            line_color = "var(--amber-text)"
        elif "+" in line and ("wait" in line.lower() or "cost" in line.lower()):
            line_color = "var(--red)"
        elif "-" in line and ("wait" in line.lower() or "cost" in line.lower()):
            line_color = "var(--green)"
        else:
            line_color = "var(--text)"

        summary_html += (
            f'<div style="font-size:12px;color:{line_color};padding:2px 0;">'
            f'• {line}</div>'
        )

    # SLA risk badge
    sla_html = ""
    if impact.sla_risk_change != "unchanged":
        sla_color = "#ef4444" if impact.sla_risk_change == "increased" else "#10b981"
        sla_html = (
            f'<div style="display:inline-block;padding:2px 8px;'
            f'background:{sla_color}22;color:{sla_color};'
            f'border-radius:4px;font-size:11px;font-weight:600;margin-top:4px;">'
            f'SLA Risk {impact.sla_risk_change.upper()}'
            f'</div>'
        )

    html = (
        f'<div style="border:1px solid {border_color}33;border-left:4px solid {border_color};'
        f'border-radius:var(--r-sm);padding:16px;margin:12px 0;'
        f'background:var(--bg-card);box-shadow:var(--shadow);">'
        f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:12px;">'
        f'<span style="font-size:20px;">{icon}</span>'
        f'<span style="font-size:15px;font-weight:700;color:var(--text);">{title}</span>'
        f'{sla_html}'
        f'</div>'
        f'<div style="display:flex;gap:4px;margin-bottom:12px;'
        f'background:var(--bg-muted);border-radius:var(--r-xs);padding:8px;">'
        f'{deltas_html}'
        f'</div>'
        f'<div style="padding:4px 0;">{summary_html}</div>'
        f'</div>'
    )

    st.markdown(html, unsafe_allow_html=True)
