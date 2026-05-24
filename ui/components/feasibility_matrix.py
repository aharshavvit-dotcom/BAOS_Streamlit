"""
Feasibility Matrix — Interactive ✔/✖ grid with hover reason tooltips.

Renders a vessel×berth matrix where:
  - ✔ (green) = feasible, with hover showing reasons (LOA OK, Draft OK, etc.)
  - ✖ (red)   = infeasible, with hover showing violations (Draft exceeds by 0.4m, etc.)
  - Assigned berth highlighted with blue border
  - Overridden berth highlighted with amber border
"""
from __future__ import annotations

import streamlit as st
from typing import Dict, List, Optional, Tuple

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def render_feasibility_matrix(
    feasibility_matrix: dict,
    vessels: list,
    berths: list,
    current_assignments: Optional[list] = None,
    overrides: Optional[Dict[str, str]] = None,
) -> None:
    """
    Render an interactive feasibility matrix with ✔/✖ symbols and hover tooltips.

    Args:
        feasibility_matrix: {(vessel_id, berth_code): FeasibilityReport}
        vessels: List of VesselInput
        berths: List of BerthInput
        current_assignments: List of AssignmentResult (for highlighting)
        overrides: {vessel_id: berth_code} user overrides (for amber highlighting)
    """
    if not feasibility_matrix or not vessels or not berths:
        st.info("No feasibility data available.")
        return

    # Build assigned berth map
    assigned_map = {}
    if current_assignments:
        assigned_map = {a.vessel_id: a.berth_code for a in current_assignments}

    override_map = overrides or {}

    # Build HTML table
    berth_headers = ""
    for b in berths:
        bname = b.berth_name if b.berth_name else b.berth_code
        berth_headers += (
            f'<th style="padding:8px 12px;font-size:11px;font-weight:700;'
            f'color:var(--text3);text-align:center;border-bottom:2px solid var(--border);'
            f'white-space:nowrap;">'
            f'{bname}'
            f'<div style="font-size:9px;font-weight:500;color:var(--text3);opacity:0.7;">{b.berth_code}</div>'
            f'</th>'
        )

    rows_html = ""
    for v in vessels:
        vessel_name = v.name if v.name else v.vessel_id

        cells = ""
        for b in berths:
            key = (v.vessel_id, b.berth_code)
            report = feasibility_matrix.get(key)

            if report:
                is_feasible = report.feasible
                checks = report.checks
            else:
                is_feasible = False
                checks = []

            # Symbol and color
            if is_feasible:
                symbol = "✔"
                sym_color = "var(--green)"
                bg = "var(--green-bg)"
            else:
                symbol = "✖"
                sym_color = "var(--red)"
                bg = "var(--red-bg)"

            # Border for assigned / overridden
            border = ""
            if override_map.get(v.vessel_id) == b.berth_code:
                border = "border:2px solid var(--amber);border-radius:6px;"
            elif assigned_map.get(v.vessel_id) == b.berth_code:
                border = "border:2px solid var(--accent);border-radius:6px;"

            # Build structured tooltip from individual checks
            if checks:
                passed = [c for c in checks if c.passed]
                failed = [c for c in checks if not c.passed]

                tip_parts = []
                # Header
                if is_feasible:
                    tip_parts.append(f"✔ FEASIBLE ({len(passed)}/{len(checks)} checks passed)")
                else:
                    tip_parts.append(f"✖ INFEASIBLE ({len(failed)} violation{'s' if len(failed) != 1 else ''})")
                tip_parts.append("")

                # Failed checks first (most important)
                if failed:
                    tip_parts.append("FAILED:")
                    for c in failed:
                        val_str = ""
                        if c.value > 0 and c.limit > 0:
                            val_str = f" ({c.value:.1f} vs {c.limit:.1f} max)"
                        elif c.detail:
                            val_str = f" — {c.detail}"
                        sev = f" [{c.severity.upper()}]" if c.severity != "hard" else ""
                        tip_parts.append(f"  ❌ {c.name}{val_str}{sev}")
                    tip_parts.append("")

                # Passed checks
                if passed:
                    tip_parts.append("PASSED:")
                    for c in passed:
                        val_str = ""
                        if c.value > 0 and c.limit > 0:
                            margin = c.limit - c.value
                            val_str = f" ({c.value:.1f} / {c.limit:.1f}, margin {margin:.1f})"
                        tip_parts.append(f"  ✅ {c.name}{val_str}")

                tooltip_text = "&#10;".join(tip_parts)
            else:
                tooltip_text = "No feasibility data"

            # Escape quotes
            tooltip_text = tooltip_text.replace('"', '&quot;')

            cells += (
                f'<td style="padding:6px 10px;text-align:center;{border}'
                f'background:{bg};" title="{tooltip_text}">'
                f'<span style="font-size:16px;color:{sym_color};'
                f'font-weight:700;cursor:help;">{symbol}</span>'
                f'</td>'
            )

        rows_html += (
            f'<tr>'
            f'<td style="padding:8px 12px;font-size:12px;font-weight:600;'
            f'color:var(--text);white-space:nowrap;border-bottom:1px solid var(--border);">'
            f'{vessel_name}</td>'
            f'{cells}'
            f'</tr>'
        )

    # Legend
    legend_html = (
        '<div style="display:flex;gap:16px;margin-top:8px;font-size:11px;color:var(--text3);">'
        '<span><span style="color:var(--green);font-weight:700;">✔</span> Feasible (hover for details)</span>'
        '<span><span style="color:var(--red);font-weight:700;">✖</span> Infeasible (hover for reason)</span>'
        '<span style="display:inline-block;width:12px;height:12px;'
        'border:2px solid var(--accent);border-radius:3px;vertical-align:middle;"></span>'
        ' Assigned'
        '<span style="display:inline-block;width:12px;height:12px;'
        'border:2px solid var(--amber);border-radius:3px;vertical-align:middle;margin-left:8px;"></span>'
        ' Override'
        '</div>'
    )

    html = (
        f'<div style="overflow-x:auto;">'
        f'<table style="width:100%;border-collapse:collapse;'
        f'background:var(--bg-card);border-radius:var(--r-sm);overflow:hidden;box-shadow:var(--shadow);">'
        f'<thead><tr>'
        f'<th style="padding:8px 12px;font-size:11px;font-weight:700;'
        f'color:var(--text3);text-align:left;border-bottom:2px solid var(--border);">'
        f'Vessel \\ Berth</th>'
        f'{berth_headers}'
        f'</tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        f'</table>'
        f'{legend_html}'
        f'</div>'
    )

    st.markdown(html, unsafe_allow_html=True)
