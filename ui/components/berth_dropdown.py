"""
Unified Berth Dropdown — Reusable inline berth selector with badge metrics.

Renders a clean `st.selectbox` showing `BERTH_CODE` as default,
with dropdown options formatted as badge-style metrics:
  BERTH — 🟢 Wait 0.0h  💲 $4,800  ⭐ 86%

Used identically in Schedule, Cost, and Confidence tables.
When changed, updates the global assignment state via state_manager.apply_override().

STALE WIDGET FIX: The selectbox key is versioned using `_dd_version` from
session state. When reset_to_optimal() or a new optimizer run increments
the version, all dropdown widgets get fresh keys and lose stale selections.

CURRENT BERTH GUARANTEE: If the current berth assignment is not present in
the ranked_alternatives list (e.g., because it's beyond the top-5 ranking),
it is injected as the first option so the dropdown never defaults to a
different berth on initial render.
"""
from __future__ import annotations

import streamlit as st
from typing import Dict, List, Optional

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _get_dd_version() -> int:
    """Get the current dropdown version counter."""
    return st.session_state.get("_dd_version", 0)


def bump_dd_version():
    """Increment the dropdown version counter.
    
    This causes ALL dropdown widget keys to change on the next render,
    effectively discarding any stale widget-cached selections.
    Called by reset_to_optimal() and new optimizer runs.
    """
    st.session_state["_dd_version"] = st.session_state.get("_dd_version", 0) + 1


def render_berth_dropdown(
    vessel_id: str,
    vessel_name: str,
    current_berth: str,
    ranked_alternatives: list,
    key_suffix: str = "",
) -> Optional[str]:
    """
    Render an inline berth dropdown for a single vessel.

    Args:
        vessel_id: Vessel ID
        vessel_name: Display name
        current_berth: Currently assigned berth code
        ranked_alternatives: List of RankedBerthOption for this vessel
        key_suffix: Unique suffix for the selectbox key (e.g. 'sched', 'cost')

    Returns:
        New berth code if changed, else None
    """
    if not ranked_alternatives:
        st.text(current_berth)
        return None

    # Build option labels
    options = []
    berth_code_map = {}  # label -> berth_code

    for opt in ranked_alternatives:
        # Color indicator for wait
        if opt.waiting_minutes / 60 < 0.5:
            wait_icon = "🟢"
        elif opt.waiting_minutes / 60 < 2.0:
            wait_icon = "🟡"
        else:
            wait_icon = "🔴"

        label = (
            f"{opt.berth_code}  —  "
            f"{wait_icon} Wait {opt.waiting_minutes/60:.1f}h  ·  "
            f"💲 ${opt.cost:,.0f}  ·  "
            f"⭐ {opt.confidence_pct:.0f}%"
        )
        options.append(label)
        berth_code_map[label] = opt.berth_code

    # CRITICAL: Ensure current_berth is ALWAYS in the options list.
    # If the optimizer assigned a berth that isn't in the top-K ranked
    # alternatives (e.g., the solver found berth 3785 optimal but it's not
    # in the top 5 by cost/wait ranking), the dropdown would default to
    # index 0 (a DIFFERENT berth), creating a phantom override.
    current_idx = None
    for i, opt in enumerate(ranked_alternatives):
        if opt.berth_code == current_berth:
            current_idx = i
            break

    if current_idx is None:
        # current_berth not found in alternatives — inject it at position 0
        injected_label = f"{current_berth}  —  ✅ Current Assignment"
        options.insert(0, injected_label)
        berth_code_map[injected_label] = current_berth
        current_idx = 0
        # Adjust other indices (not needed — insert at 0 shifts everything)

    # Versioned key — bumped on reset/new run to discard stale selections
    ver = _get_dd_version()
    widget_key = f"berth_dd_v{ver}_{vessel_id}_{key_suffix}"

    selected_label = st.selectbox(
        label=f"Berth for {vessel_name}",
        options=options,
        index=current_idx,
        key=widget_key,
        label_visibility="collapsed",
    )

    selected_berth = berth_code_map.get(selected_label, current_berth)

    if selected_berth != current_berth:
        return selected_berth

    return None


def format_berth_display(berth_code: str, is_modified: bool = False) -> str:
    """Format a berth code for static display with optional modified badge."""
    badge = " ⚠ Modified" if is_modified else ""
    return f"{berth_code}{badge}"
