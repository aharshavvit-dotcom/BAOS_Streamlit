"""
Reactive Assignment State Manager — Single source of truth for the UI.

Architecture:
  - opt_result: Original solver output (never mutated, baseline)
  - assignment_overrides: {vessel_id: berth_code} user overrides
  - active_result: Re-solved result with overrides applied
  - cascade_result: CascadeResult if conflicts were auto-resolved

On dropdown/drag change → apply_override() → detect conflicts →
  cascade resolve → re-solve → st.rerun()
Reset → clear overrides + dropdown widgets → restore baseline
No simulation mode. No commit. Purely reactive.
"""
from __future__ import annotations

import streamlit as st
from typing import Dict


# Keys for dropdown widgets that must be cleared on reset
_DROPDOWN_SUFFIXES = ["sched", "cost", "conf"]


def init_state():
    """Initialize reactive state keys if not present."""
    defaults = {
        "assignment_overrides": {},       # {vessel_id: berth_code}
        "ranked_alternatives": None,      # {vessel_id: [RankedBerthOption]}
        "active_result": None,            # SolverResult with overrides applied
        "scenario_impact": None,          # ScenarioImpact
        "cascade_result": None,           # CascadeResult from conflict resolver
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def get_overrides() -> Dict[str, str]:
    """Return the current override map."""
    return st.session_state.get("assignment_overrides", {})


def has_overrides() -> bool:
    """Return whether any manual overrides are active."""
    return bool(st.session_state.get("assignment_overrides", {}))


def _clear_dropdown_widgets():
    """Legacy compat — now handled by bump_dd_version in berth_dropdown.py."""
    from ui.components.berth_dropdown import bump_dd_version
    bump_dd_version()


def apply_override(
    vessel_id: str,
    new_berth_code: str,
    vessel_data: list,
    berths: list,
    config,
    resources: list,
    original_result,
):
    """
    Apply a single berth override with automatic conflict resolution.

    This is the ONE reactive entry point — called by any dropdown or
    drag-and-drop.

    Flow:
      1. Detect if target berth is occupied by another vessel
      2. If conflict → run cascading resolution (auto-reassign displaced vessels)
      3. Build full override list (user + cascading)
      4. Re-solve via ScenarioManager
      5. Store cascade info for UI display
      6. Bump dropdown version → forces fresh widget keys on st.rerun()
      7. Invalidate ranked_alternatives → forces recompute with new berths
    """
    from scenario_engine.scenario_manager import ScenarioManager, ManualOverride
    from scenario_engine.conflict_resolver import resolve_cascading_conflicts

    # Get current assignments (active or original)
    active_result = st.session_state.get("active_result") or original_result
    vessels_dict = {v.vessel_id: v for v in vessel_data}
    berths_dict = {b.berth_code: b for b in berths}

    # ── Step 1: Detect and resolve conflicts ──────────────────────────
    existing_overrides = st.session_state.get("assignment_overrides", {})

    cascade = resolve_cascading_conflicts(
        user_vessel_id=vessel_id,
        user_new_berth=new_berth_code,
        current_assignments=active_result.assignments,
        vessels=vessels_dict,
        berths=berths_dict,
        existing_overrides=existing_overrides,
    )

    st.session_state["cascade_result"] = cascade if cascade.has_conflicts else None

    # ── Step 2: Build combined override map ───────────────────────────
    overrides = dict(existing_overrides)
    # Always include user's primary change
    overrides[vessel_id] = new_berth_code
    # Include cascading reassignments
    if cascade.has_conflicts:
        overrides.update(cascade.all_overrides)

    st.session_state["assignment_overrides"] = overrides

    # ── Step 3: Build override list and re-solve ──────────────────────
    override_list = [
        ManualOverride(vessel_id=vid, berth_code=bc)
        for vid, bc in overrides.items()
    ]

    scenario_mgr = ScenarioManager(
        vessels=vessel_data, berths=berths, config=config, resources=resources,
    )

    with st.spinner("Re-optimizing schedule..."):
        impact = scenario_mgr.apply_overrides(
            overrides=override_list,
            original_result=original_result,
        )

    st.session_state["scenario_impact"] = impact
    if impact.new_result:
        st.session_state["active_result"] = impact.new_result

    # ── Step 4: Force fresh widget keys & invalidate caches ───────
    # Bump dropdown version so ALL selectbox widgets get new keys on st.rerun().
    # Without this, Streamlit's internal widget cache returns the OLD selection,
    # preventing other sections (Cost, Confidence) from showing the new berth.
    from ui.components.berth_dropdown import bump_dd_version
    bump_dd_version()

    # Invalidate ranked alternatives so dropdowns are rebuilt with current berths.
    st.session_state.pop("ranked_alternatives", None)


def reset_to_optimal():
    """Clear all overrides, dropdown widgets, and restore original baseline."""
    from ui.components.berth_dropdown import bump_dd_version

    st.session_state.pop("assignment_overrides", None)
    st.session_state.pop("active_result", None)
    st.session_state.pop("scenario_impact", None)
    st.session_state.pop("ranked_alternatives", None)
    st.session_state.pop("cascade_result", None)
    # Bump version so all dropdown keys change → stale selections discarded
    bump_dd_version()


def ensure_ranked_alternatives(vessel_data, berths, config, resources, original_result):
    """Compute ranked alternatives if not already cached."""
    from scenario_engine.scenario_manager import ScenarioManager

    if st.session_state.get("ranked_alternatives") is not None:
        return st.session_state["ranked_alternatives"]

    scenario_mgr = ScenarioManager(
        vessels=vessel_data, berths=berths, config=config, resources=resources,
    )
    with st.spinner("Computing berth alternatives..."):
        ranked = scenario_mgr.compute_ranked_alternatives(
            original_result=original_result, top_k=5,
        )
    st.session_state["ranked_alternatives"] = ranked
    return ranked
