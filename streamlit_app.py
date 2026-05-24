"""
BAOS AI — Port Berthing Intelligence Engine
Streamlit Application — Production-Ready Smart Port Control Interface
"""
import sys, os
from pathlib import Path

# Ensure project root on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BAOS AI — Port Berthing Intelligence",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load CSS ─────────────────────────────────────────────────────────────────
css_path = ROOT / "ui" / "theme.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ── Backend Imports ───────────────────────────────────────────────────────────
# NOTE: data_layer/ and training_engine/ are fully modular and scalable.
# Admin operations (ingest, train) are available via CLI or API:
#   python -c "from data_layer.ingest import ingest_port_data; ..."
#   python -c "from training_engine.trainer import train_port_models; ..."
#   POST /api/v1/optimize (REST API)
from data_layer.port_store import list_ports, port_exists, is_trained, load_port_config, get_model_info
from decision_engine.recommender import recommend_berth

# New optimization engines
from optimization_engine.constraint_model import (
    VesselInput, BerthInput, SchedulerConfig, BerthSchedulerConfig, ResourceInput,
    build_and_solve, OPTIMAL, FEASIBLE,
)
from optimization_engine.feasibility_checker import FeasibilityChecker
from optimization_engine.scheduler import RollingHorizonScheduler
from cost_engine.cost_model import CostEngine, CostConfig
from decision_engine.confidence import ConfidenceCalculator
from kpi_engine.kpi_calculator import KPICalculator
from explanation_engine.explainer import AgenticExplainer
from decision_engine.ml_enrichment import enrich_vessels_with_ml

# ── UI Component Imports ─────────────────────────────────────────────────────
from ui.components.kpi_card import render_kpi_card, render_kpi_row
from ui.components.section_header import render_section_header
from ui.components.gantt_panel import render_gantt_panel
from ui.components.insight_card import render_insight_card
from ui.components.impact_banner import render_impact_banner
from ui.components.feasibility_matrix import render_feasibility_matrix
from ui.components.interactive_gantt import render_interactive_gantt
from ui.components.data_quality_badge import (
    render_data_quality_badge, render_uncertainty_range, render_model_metrics_card,
)

# ── Scenario Engine ──────────────────────────────────────────────────────────
from scenario_engine.scenario_manager import ScenarioManager, ManualOverride


# ── Structured Breakdown Renderer (module-level) ─────────────────────────────
def _render_structured_breakdown(opt, se):
    """Render a structured 4-category explanation for one berth option."""
    # Header — uses light theme CSS variables
    if se.is_feasible:
        feas_badge = (
            '<span style="background:var(--green-bg);color:var(--green-text);'
            'padding:2px 10px;border-radius:12px;font-size:11px;font-weight:700;'
            'text-transform:uppercase;letter-spacing:0.3px;">FEASIBLE</span>'
        )
    else:
        feas_badge = (
            '<span style="background:var(--red-bg);color:var(--red-text);'
            'padding:2px 10px;border-radius:12px;font-size:11px;font-weight:700;'
            'text-transform:uppercase;letter-spacing:0.3px;">NOT FEASIBLE</span>'
        )

    if opt.confidence > 60:
        conf_color = "var(--green)"
    elif opt.confidence > 30:
        conf_color = "var(--amber)"
    else:
        conf_color = "var(--red)"

    header_html = (
        f'<div style="background:var(--bg-card);border:1px solid var(--border);'
        f'border-radius:var(--r);padding:18px 22px;margin-bottom:10px;'
        f'box-shadow:var(--shadow);transition:all 0.25s ease;">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;'
        f'margin-bottom:10px;flex-wrap:wrap;gap:8px;">'
        f'<div style="display:flex;align-items:center;gap:10px;">'
        f'<span style="font-size:17px;font-weight:800;color:var(--text);">'
        f'🏗️ Berth {opt.berth_code} — Rank #{opt.rank}</span>'
        f'{feas_badge}'
        f'</div>'
        f'<div style="display:flex;align-items:center;gap:6px;">'
        f'<span style="color:{conf_color};font-weight:800;font-size:18px;">{opt.confidence:.0f}%</span>'
        f'<span style="color:var(--text3);font-size:12px;font-weight:600;">confidence</span>'
        f'</div>'
        f'</div>'
        f'<div style="color:var(--text2);font-size:13px;line-height:1.6;">'
        f'{se.final_summary}'
        f'</div>'
    )

    # Trade-off sentence
    if se.trade_off_sentence:
        header_html += (
            f'<div style="color:var(--accent);font-size:12px;font-style:italic;'
            f'margin-top:8px;padding:6px 10px;background:var(--accent-bg);'
            f'border-radius:var(--r-xs);border-left:3px solid var(--accent);">'
            f'💡 {se.trade_off_sentence}'
            f'</div>'
        )

    header_html += '</div>'
    st.markdown(header_html, unsafe_allow_html=True)

    # 4-category breakdown cards
    for cat_bd in se.all_categories:
        if not cat_bd.assessments:
            continue

        rows_html = ""
        for a in cat_bd.assessments:
            status_color_map = {
                "pass": "var(--green)", "ok": "var(--green)",
                "tight": "var(--amber)", "fail": "var(--red)",
                "info": "var(--accent)", "unknown": "var(--text3)",
            }
            status_color = status_color_map.get(a.status.value, "var(--text3)")

            rows_html += (
                f'<div style="display:flex;align-items:flex-start;gap:10px;'
                f'padding:8px 0;border-bottom:1px solid var(--bg-muted);">'
                f'<span style="color:{status_color};font-size:15px;min-width:20px;'
                f'line-height:1.3;">{a.icon}</span>'
                f'<span style="color:var(--text2);font-size:13px;flex:1;'
                f'line-height:1.5;">{a.detail_text}</span>'
                f'</div>'
            )

        cat_html = (
            f'<div style="background:var(--bg-card);border:1px solid var(--border);'
            f'border-radius:var(--r-sm);padding:14px 18px;margin-bottom:8px;'
            f'box-shadow:var(--shadow-xs);">'
            f'<div style="font-size:13px;font-weight:700;color:var(--text);'
            f'margin-bottom:10px;display:flex;align-items:center;gap:8px;">'
            f'<span>{cat_bd.emoji}</span>'
            f'<span>{cat_bd.category.value.upper()}</span>'
            f'<span style="color:var(--text3);font-weight:500;font-size:11px;'
            f'margin-left:auto;">{cat_bd.summary_line}</span>'
            f'</div>'
            f'{rows_html}'
            f'</div>'
        )
        st.markdown(cat_html, unsafe_allow_html=True)

    st.markdown('<div style="margin-bottom:20px;"></div>', unsafe_allow_html=True)


# ── Spec-Based Port Master (cached) ──────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _get_port_master(port_name: str):
    """Load PortMaster from spec sheets. Cached across reruns."""
    try:
        from data_layer.spec_ingest import build_port_master
        sample_data = ROOT / "sample_data"
        bcfg = sample_data / "Berth_configurations.xlsx"
        ocap = sample_data / "Operational_Capability_of_Berth.xlsx"
        if bcfg.exists():
            return build_port_master(
                port_name=port_name,
                berth_config_path=str(bcfg),
                operational_capability_path=str(ocap) if ocap.exists() else None,
            )
    except Exception:
        pass
    return None


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        '<div style="text-align:center;padding:20px 0 10px;">'
        '<div style="font-size:32px;">⚓</div>'
        '<div style="font-size:18px;font-weight:800;color:#fff;margin-top:4px;">BAOS AI</div>'
        '<div style="font-size:11px;color:#64748b;letter-spacing:1px;text-transform:uppercase;">'
        'Berthing Intelligence</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🧠 Get Recommendation", "🚀 Optimizer Dashboard"],
        label_visibility="collapsed",
    )
    st.markdown("---")

    # Port selector
    ports = list_ports()
    port_options = ports if ports else ["chennai"]
    selected_port = st.selectbox("🌊 Port", port_options, index=0)

    trained = is_trained(selected_port)
    if trained:
        st.markdown(
            '<div class="status-dot">'
            '<div class="status-dot-circle green"></div>'
            '<span class="status-dot-text green">Models Trained</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        info = get_model_info(selected_port)
        if info:
            st.caption(f"Trained: {info.get('trained_at', 'N/A')[:10]}")
            st.caption(f"Features: {info.get('feature_count', 0)} | Samples: {info.get('training_samples', 0)}")
    else:
        st.markdown(
            '<div class="status-dot">'
            '<div class="status-dot-circle amber"></div>'
            '<span class="status-dot-text amber">Not Trained</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Data quality badge in sidebar
    try:
        _pm_sidebar = _get_port_master(selected_port)
        if _pm_sidebar:
            from optimization_engine.constraint_library import ConstraintLibrary
            _cl = ConstraintLibrary(_pm_sidebar)
            _summary = _cl.summary()
            from data_layer.quality import score_berth_quality, QualityReport
            _scores = [score_berth_quality(b) for b in _pm_sidebar.berths.values()]
            _avg_score = sum(e.overall_score for e in _scores) / max(len(_scores), 1)
            _gate = "GREEN" if _avg_score >= 80 else ("YELLOW" if _avg_score >= 60 else "RED")
            render_data_quality_badge(
                gate=_gate, score=_avg_score,
                berth_count=_summary['total_berths'],
                spec_coverage=_summary['spec_coverage_pct'],
                constraint_count=_summary['total_constraints'],
                compact=True,
            )
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════════
#  HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════
badge_class = "" if trained else " hero-badge-warn"
badge_text = "AI READY" if trained else "SETUP REQUIRED"
header_html = (
    f'<div class="hero-header">'
    f'<div class="hero-title">⚓ BAOS AI</div>'
    f'<div class="hero-sub">{selected_port.title()} Port · Berthing Intelligence Engine</div>'
    f'<div class="hero-badge{badge_class}"><div class="hero-dot"></div> {badge_text}</div>'
    f'</div>'
)
st.markdown(header_html, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: GET RECOMMENDATION
# ══════════════════════════════════════════════════════════════════════════════
if page == "🧠 Get Recommendation":

    if not trained:
        st.warning("⚠️ Models not trained for this port. Go to **Admin & Training** to ingest data and train models.")
        st.stop()

    # Load port config for dropdown options
    try:
        pcfg = load_port_config(selected_port)
        berth_list = pcfg.get("berths", [])
        vessel_types = set()
        for b in berth_list:
            for vt in b.get("allowed_vessel_types", []):
                if vt.strip():
                    vessel_types.add(vt.strip())
        vessel_types = sorted(vessel_types) if vessel_types else ["BULK CARRIER", "CONTAINER", "TANKER", "GENERAL CARGO"]
    except Exception:
        vessel_types = ["BULK CARRIER", "CONTAINER", "TANKER", "GENERAL CARGO"]

    # ── Vessel Input Form ────────────────────────────────────────────────────
    render_section_header(
        title="Enter Vessel Details",
        subtitle="Fill in vessel information to receive AI-powered berth recommendations",
        icon="🚢",
    )

    with st.form("vessel_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            vessel_name = st.text_input("Vessel Name", placeholder="e.g. MV OCEAN STAR")
            vessel_type = st.selectbox("Vessel Type", vessel_types)
            from models import CARGO_TYPES
            cargo_type = st.selectbox("Cargo Type", CARGO_TYPES)
        with c2:
            eta = st.date_input("ETA Date", value=datetime.today() + timedelta(days=1))
            eta_time = st.time_input("ETA Time", value=datetime.strptime("08:00", "%H:%M").time())
            cargo_tons = st.number_input("Cargo (tons)", min_value=0, value=25000, step=1000)
        with c3:
            loa = st.number_input("LOA (m)", min_value=10.0, value=180.0, step=5.0)
            beam = st.number_input("Beam (m)", min_value=1.0, value=28.0, step=1.0)
            draft = st.number_input("Draft (m)", min_value=1.0, value=10.0, step=0.5)
            dwt = st.number_input("DWT (tons)", min_value=0, value=30000, step=1000)

        submitted = st.form_submit_button(
            "🧠 Get Berthing Recommendation",
            type="primary",
            use_container_width=True,
        )

    # ── Recommendation Results ───────────────────────────────────────────────
    if submitted:
        eta_dt = datetime.combine(eta, eta_time)
        vessel_input = {
            "name": vessel_name,
            "vessel_type": vessel_type,
            "cargo_type": cargo_type,
            "loa": loa,
            "beam": beam,
            "draft": draft,
            "dwt": dwt,
            "cargo_tons": cargo_tons,
            "eta": eta_dt.isoformat(),
        }

        with st.spinner("🧠 AI analyzing berth options..."):
            try:
                options = recommend_berth(vessel_input, selected_port, top_k=99)
            except Exception as e:
                st.error(f"Recommendation failed: {e}")
                st.stop()

        if not options or (len(options) == 1 and options[0].berth_code == "NONE"):
            no_berth = options[0] if options else None

            # Determine if this is a port-level capacity rejection
            is_port_level = no_berth and any(
                kw in r for r in (no_berth.cons or [])
                for kw in ("Exceeded:", "Too Small:")
            )

            if is_port_level:
                st.error(
                    "🚫 **No Berths Can Be Assigned** — The vessel's physical dimensions "
                    "exceed the capacity of every berth at this port."
                )
            else:
                st.error(
                    "❌ **Berth Cannot Be Assigned** — No suitable berth found "
                    "for this vessel configuration."
                )

            # Show detailed rejection reasons
            if no_berth and no_berth.cons:
                # Vessel specs banner
                st.markdown(
                    f'<div style="background:var(--red-bg, #fef2f2);border:1px solid var(--red, #ef4444);'
                    f'border-radius:var(--r, 8px);padding:18px 22px;margin:8px 0;">'
                    f'<div style="font-size:15px;font-weight:800;color:var(--red-text, #dc2626);'
                    f'margin-bottom:12px;display:flex;align-items:center;gap:8px;">'
                    f'🚢 Vessel: {vessel_name or "Input"}</div>'
                    f'<div style="display:flex;gap:16px;flex-wrap:wrap;margin-bottom:14px;">'
                    f'<span style="font-size:13px;font-weight:600;color:var(--red-text, #dc2626);'
                    f'background:rgba(239,68,68,0.1);padding:4px 10px;border-radius:6px;">'
                    f'LOA: {loa:.0f}m</span>'
                    f'<span style="font-size:13px;font-weight:600;color:var(--red-text, #dc2626);'
                    f'background:rgba(239,68,68,0.1);padding:4px 10px;border-radius:6px;">'
                    f'Beam: {beam:.0f}m</span>'
                    f'<span style="font-size:13px;font-weight:600;color:var(--red-text, #dc2626);'
                    f'background:rgba(239,68,68,0.1);padding:4px 10px;border-radius:6px;">'
                    f'Draft: {draft:.1f}m</span>'
                    f'<span style="font-size:13px;font-weight:600;color:var(--red-text, #dc2626);'
                    f'background:rgba(239,68,68,0.1);padding:4px 10px;border-radius:6px;">'
                    f'Type: {vessel_type}</span>'
                    f'<span style="font-size:13px;font-weight:600;color:var(--red-text, #dc2626);'
                    f'background:rgba(239,68,68,0.1);padding:4px 10px;border-radius:6px;">'
                    f'Cargo: {cargo_type}</span>'
                    f'</div>'
                    f'<div style="font-size:13px;font-weight:700;color:var(--red-text, #dc2626);'
                    f'margin-bottom:8px;">'
                    f'{"⛔ Port-Level Capacity Violations:" if is_port_level else "📋 Rejection reasons:"}'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
                for reason_line in no_berth.cons:
                    # Choose icon based on content
                    icon = "⛔" if any(kw in reason_line for kw in ("Exceeded:", "Too Small:")) else "•"
                    st.markdown(
                        f'<div style="color:var(--red-text, #dc2626);font-size:13px;'
                        f'padding:8px 14px;border-left:3px solid var(--red, #ef4444);'
                        f'margin-bottom:4px;background:var(--red-bg, #fef2f2);'
                        f'border-radius:0 var(--r-xs, 4px) var(--r-xs, 4px) 0;'
                        f'line-height:1.6;">'
                        f'{icon} {reason_line}</div>',
                        unsafe_allow_html=True,
                    )

                # Suggestion tip
                st.markdown(
                    '<div style="background:var(--bg-card, #1e293b);border:1px solid var(--border, #334155);'
                    'border-radius:var(--r-sm, 6px);padding:12px 16px;margin-top:10px;'
                    'font-size:12px;color:var(--text3, #94a3b8);">'
                    '💡 <strong>Suggestion:</strong> Please double-check the vessel dimensions '
                    '(LOA, Beam, Draft). If correct, this vessel cannot be serviced at this port '
                    'with the current berth infrastructure.</div>',
                    unsafe_allow_html=True,
                )
            elif no_berth:
                st.info(no_berth.explanation)

            st.stop()

        # ── 1. Decision Outcome Header ───────────────────────────────────────
        banner_text = f'{len(options)} berth{"s" if len(options) > 1 else ""} ranked for <strong>{vessel_name or "Vessel"}</strong> · {vessel_type} · ETA {eta_dt.strftime("%d %b %Y %H:%M")}'
        st.markdown(
            f'<div class="success-banner fade-in"><div class="success-icon">✅</div><div class="success-text">{banner_text}</div></div>',
            unsafe_allow_html=True,
        )

        # ── 2. KPI Summary Row ───────────────────────────────────────────────
        best = options[0]
        conf_color = "#10b981" if best.confidence > 60 else ("#f59e0b" if best.confidence > 30 else "#ef4444")

        render_kpi_row([
            {"icon": "🎯", "value": f"{best.confidence:.0f}%", "label": "Top Confidence", "value_color": conf_color},
            {"icon": "⏱️", "value": f"{best.expected_wait_hours:.1f}h", "label": "Avg waiting time"},
            {"icon": "🔧", "value": f"{best.expected_service_hours:.0f}h", "label": "Time at berth"},
            {"icon": "🏗️", "value": f"{len(options)}", "label": "Recommended berths"},
        ])

        st.caption(
            "ℹ️ **Wait & Service times** shown above are historical averages derived from past port logs "
            "(Jun–Dec 2025). They are **not real-time** — actual times will vary based on current port "
            "congestion, weather, and vessel queue. These values do **not** influence the berth ranking; "
            "ranking is based solely on vessel-berth suitability."
        )

        # ── 3. Top 3 Recommendation Cards (Prominent) ────────────────────────
        top_options = options[:3]
        render_section_header(
            title="Top Recommended Berths",
            subtitle="Ranked by AI confidence and operational fit",
            icon="🎯",
            badge_text=f"Top 3 of {len(options)}",
            badge_type="success",
        )

        cols = st.columns(len(top_options))
        rank_colors = ["#10b981", "#0ea5e9", "#8b5cf6"]

        for i, opt in enumerate(top_options):
            with cols[i]:
                with st.container():
                    rank_cls = f"r{i+1}"
                    border_color = rank_colors[i] if i < len(rank_colors) else "#94a3b8"

                    pros_html = "".join(f'<div class="rec-pro">{p}</div>' for p in opt.pros[:3])
                    cons_html = "".join(f'<div class="rec-con">{c}</div>' for c in opt.cons[:3])

                    conf_color = "#10b981" if opt.confidence > 60 else ("#f59e0b" if opt.confidence > 30 else "#ef4444")

                    card_html = (
                        f'<div class="rec-card fade-in fade-in-d{i+1}" style="border-top:3px solid {border_color};">'
                        f'<div class="rec-card-rank {rank_cls}">#{opt.rank}</div>'
                        f'<div class="rec-card-header">'
                        f'<div class="rec-card-berth">Berth {opt.berth_code}</div>'
                        f'<div class="rec-card-terminal">{opt.berth_name}</div>'
                        f'</div>'
                        f'<div class="rec-card-body">'
                        f'<div class="rec-metrics">'
                        f'<div class="rec-metric"><div class="rec-metric-val" style="color:{conf_color} !important">{opt.confidence:.0f}%</div><div class="rec-metric-label">Confidence</div></div>'
                        f'<div class="rec-metric"><div class="rec-metric-val">{opt.expected_wait_hours:.1f}h</div><div class="rec-metric-label">Avg waiting time</div></div>'
                        f'<div class="rec-metric"><div class="rec-metric-val">{opt.expected_service_hours:.0f}h</div><div class="rec-metric-label">Time at berth</div></div>'
                        f'</div>'
                        f'<div class="rec-proscons"><div>{pros_html}</div><div>{cons_html}</div></div>'
                        f'</div>'
                        f'<div class="rec-card-footer">{opt.explanation}</div>'
                        f'</div>'
                    )
                    st.markdown(card_html, unsafe_allow_html=True)

        # ── 4. Complete Berth Rankings (All Berths) ──────────────────────────
        render_section_header(
            title="Complete Berth Rankings",
            subtitle="All eligible berths ranked with AI reasoning for each position",
            icon="📊",
            badge_text=f"{len(options)} berths",
            badge_type="info",
        )

        # Display as a styled table — now uses deterministic structured reasons
        all_data = []
        for opt in options:
            # Use structured compact_reason (new) or fallback
            reason = opt.compact_reason if opt.compact_reason else opt.explanation
            tier = "🥇 Top Pick" if opt.rank == 1 else ("🥈 Strong" if opt.rank == 2 else ("🥉 Good" if opt.rank == 3 else ("✅ Viable" if opt.suitability_score > 10 else "⬜ Low Match")))
            all_data.append({
                "Rank": f"#{opt.rank}",
                "Tier": tier,
                "Berth": opt.berth_name,
                "Code": opt.berth_code,
                "Confidence": f"{opt.confidence:.1f}%",
                "Suitability": f"{opt.suitability_score:.1f}%",
                "Avg waiting time (h)": f"{opt.expected_wait_hours:.1f}",
                "Time at berth (h)": f"{opt.expected_service_hours:.1f}",
                "Ranking Reason": reason,
            })

        df_rankings = pd.DataFrame(all_data)
        st.dataframe(
            df_rankings,
            use_container_width=True,
            hide_index=True,
            height=min(len(all_data) * 40 + 40, 600),
        )

        # ── 5. Schedule Visualization (Gantt Panel — top 3 only) ─────────────
        with st.container():
            render_gantt_panel(top_options, eta=eta_dt)

        # ── 6. Structured Explanation Breakdown (All Berths) ──────────────────
        with st.expander("🧠 Detailed Berth Analysis — Parameter-Level Breakdown", expanded=False):
            for opt in options:
                se = getattr(opt, "structured_explanation", None)
                if se:
                    _render_structured_breakdown(opt, se)
                else:
                    # Fallback to legacy insight card
                    render_insight_card(
                        title=f"Berth {opt.berth_code} — Rank #{opt.rank}",
                        body=opt.explanation,
                        confidence=opt.confidence,
                        risk=opt.risk_score,
                        pros=opt.pros,
                        cons=opt.cons,
                        icon="🏗️",
                    )




# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: OPTIMIZER DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🚀 Optimizer Dashboard":

    render_section_header(
        title="Multi-Vessel Optimizer",
        subtitle="CP-SAT constraint-programming scheduler with interactive lever panel",
        icon="🚀",
        badge_text="CP-SAT",
        badge_type="success",
    )

    # Load port config for berth data
    try:
        port_cfg = load_port_config(selected_port)
        berth_list = port_cfg.get("berths", [])
    except Exception:
        berth_list = []

    if not berth_list:
        st.warning("No berths configured. Ingest port data first in Admin & Training.")
        st.stop()

    # ── Sidebar: Interactive Lever Panel ──────────────────────────────────
    with st.sidebar:
        st.markdown("---")
        st.markdown(
            '<div style="font-size:14px;font-weight:700;color:#e2e8f0;'
            'letter-spacing:0.5px;margin-bottom:8px;">'
            '🎛 OPTIMIZER LEVERS</div>',
            unsafe_allow_html=True,
        )

        # ── Config Mode Toggle (2 modes only) ────────────────────────────
        from models import SHIP_TYPES, SHIP_TYPE_DEFAULTS
        config_mode = st.radio(
            "Configuration Mode",
            ["🌐 Global", "🚢 Per-Ship-Type"],
            key="lever_config_mode",
            horizontal=True,
            help="**Global**: one set of weights for all berths and ship types. "
                 "**Per-Ship-Type**: choose ship type, select berths, tune levers.",
        )
        is_per_ship = config_mode == "🚢 Per-Ship-Type"

        # Initialize session storage
        if "ship_berth_lever_store" not in st.session_state:
            st.session_state["ship_berth_lever_store"] = {}

        # Get berth codes
        berth_codes = [b.get("berth_code", f"B{i}") for i, b in enumerate(berth_list)]
        berth_names = [b.get("berth_name", b.get("berth_code", f"B{i}")) for i, b in enumerate(berth_list)]

        def _render_lever_sliders(prefix: str, defaults: dict):
            """Render a set of lever sliders with the given key prefix and defaults."""
            w_waiting   = st.slider("⏱ Waiting Cost Weight",    0.0, 3.0, defaults.get("w_waiting", 1.0), 0.1, key=f"{prefix}_w_wait")
            w_sla       = st.slider("📋 SLA Penalty Weight",     0.0, 5.0, defaults.get("w_sla_penalty", 2.0), 0.1, key=f"{prefix}_w_sla")
            w_contract  = st.slider("🤝 Contract Bonus Weight",  0.0, 2.0, defaults.get("w_contract_bonus", 0.5), 0.1, key=f"{prefix}_w_cont")
            w_deviation = st.slider("📐 Deviation Penalty",      0.0, 5.0, defaults.get("w_deviation", 0.5), 0.1, key=f"{prefix}_w_dev",
                                    help="Penalizes changing berth assignments between runs")
            w_demurrage = st.slider("💸 Demurrage Cost Weight",  0.0, 2.0, defaults.get("w_demurrage", 0.0), 0.1, key=f"{prefix}_w_dem",
                                    help="Weight demurrage-expensive vessels to reduce their wait")
            w_throughput = st.slider("📦 Throughput Weight",      0.0, 2.0, defaults.get("w_throughput", 0.5), 0.1, key=f"{prefix}_w_thr")
            st.markdown("---")
            ukc_margin  = st.slider("⚓ UKC Safety Margin (m)",  0.0, 2.0, defaults.get("ukc_margin_m", 0.5), 0.1, key=f"{prefix}_ukc_m",
                                    help="Under-keel clearance added to vessel draft")
            fcfs_on     = st.toggle("🔄 FCFS Ordering", value=defaults.get("fcfs_enabled", False), key=f"{prefix}_fcfs")
            goi_on      = st.toggle("🏛 GoI Override", value=defaults.get("goi_override_enabled", False), key=f"{prefix}_goi")
            max_solve   = st.slider("⏳ Max Solve Time (s)",     5, 120, defaults.get("max_solve_seconds", 30), 5, key=f"{prefix}_solve_t")
            max_channel = st.slider("🚢 Max Channel Movements",  1, 5, defaults.get("max_channel_movements", 2), 1, key=f"{prefix}_max_ch")

            return {
                "w_waiting": w_waiting,
                "w_sla_penalty": w_sla,
                "w_contract_bonus": w_contract,
                "w_deviation": w_deviation,
                "w_demurrage": w_demurrage,
                "w_throughput": w_throughput,
                "ukc_margin_m": ukc_margin,
                "fcfs_enabled": fcfs_on,
                "goi_override_enabled": goi_on,
                "max_solve_seconds": max_solve,
                "max_channel_movements": max_channel,
            }

        if not is_per_ship:
            # ── MODE 1: GLOBAL ───────────────────────────────────────────
            st.markdown(
                '<div style="font-size:11px;color:#94a3b8;margin:4px 0 8px;">'
                'All berths and ship types use these weights</div>',
                unsafe_allow_html=True,
            )
            global_levers = _render_lever_sliders("global", {})

        else:
            # ── MODE 2: PER-SHIP-TYPE ────────────────────────────────────
            # Step 1: Ship type selector
            st.markdown(
                '<div style="font-size:12px;color:#94a3b8;margin:4px 0 4px;">'
                '<b>Step 1:</b> Select ship type</div>',
                unsafe_allow_html=True,
            )
            ship_labels = [
                f"{SHIP_TYPE_DEFAULTS.get(stn, {}).get('icon', '🚢')} {stn}"
                for stn in SHIP_TYPES
            ]
            selected_ship_idx = st.selectbox(
                "Ship Type",
                range(len(SHIP_TYPES)),
                format_func=lambda i: ship_labels[i],
                key="ship_type_selector",
                label_visibility="collapsed",
            )
            selected_ship = SHIP_TYPES[selected_ship_idx]
            ship_info = SHIP_TYPE_DEFAULTS.get(selected_ship, {})
            st.caption(f"*{ship_info.get('description', '')}*")

            # Step 2: Berth checkboxes
            st.markdown(
                '<div style="font-size:12px;color:#94a3b8;margin:8px 0 4px;">'
                '<b>Step 2:</b> Apply to berths</div>',
                unsafe_allow_html=True,
            )

            # Select All / Clear All buttons
            sa_col, ca_col = st.columns(2)
            with sa_col:
                if st.button("✅ Select All", use_container_width=True, key="sel_all_berths"):
                    for bc in berth_codes:
                        st.session_state[f"chk_{selected_ship}_{bc}"] = True
            with ca_col:
                if st.button("❌ Clear All", use_container_width=True, key="clr_all_berths"):
                    for bc in berth_codes:
                        st.session_state[f"chk_{selected_ship}_{bc}"] = False

            # Berth checkboxes
            selected_berths = []
            for i, bc in enumerate(berth_codes):
                bn = berth_names[i]
                default_checked = st.session_state.get(f"chk_{selected_ship}_{bc}", True)
                checked = st.checkbox(
                    f"⚓ {bc} — {bn}",
                    value=default_checked,
                    key=f"chk_{selected_ship}_{bc}",
                )
                if checked:
                    selected_berths.append(bc)

            if selected_berths:
                berth_list_str = ", ".join(selected_berths)
                st.markdown(
                    f'<div style="font-size:11px;color:#60a5fa;margin:4px 0 2px;">'
                    f'🎯 {len(selected_berths)} berth{"s" if len(selected_berths) > 1 else ""} selected: '
                    f'{berth_list_str}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning("Select at least one berth")

            # Step 3: Lever sliders
            st.markdown(
                f'<div style="font-size:12px;color:#94a3b8;margin:8px 0 4px;">'
                f'<b>Step 3:</b> Optimization levers for <span style="color:#f59e0b;font-weight:700;">'
                f'{selected_ship}</span></div>',
                unsafe_allow_html=True,
            )

            # Build defaults from ship-type presets, overlay any saved values
            ship_defaults = {k: v for k, v in ship_info.items() if k.startswith("w_")}
            first_saved_key = f"{selected_ship}||{selected_berths[0]}" if selected_berths else None
            saved = st.session_state["ship_berth_lever_store"].get(first_saved_key, {})
            ship_defaults.update(saved)

            levers = _render_lever_sliders(
                f"st_{selected_ship.replace(' ', '_')}", ship_defaults,
            )

            # Auto-save: store lever values for each selected berth
            for bc in selected_berths:
                store_key = f"{selected_ship}||{bc}"
                st.session_state["ship_berth_lever_store"][store_key] = levers

    # ── Helper: build SchedulerConfig from lever dict ──────────────────────
    def _levers_to_config(lv: dict) -> SchedulerConfig:
        return SchedulerConfig(
            horizon_minutes=10080,
            max_solve_seconds=lv.get("max_solve_seconds", 30),
            fcfs_enabled=lv.get("fcfs_enabled", False),
            goi_override_enabled=lv.get("goi_override_enabled", False),
            w_waiting=lv.get("w_waiting", 1.0),
            w_sla_penalty=lv.get("w_sla_penalty", 2.0),
            w_contract_bonus=lv.get("w_contract_bonus", 0.5),
            w_throughput=lv.get("w_throughput", 0.5),
            w_deviation=lv.get("w_deviation", 0.5),
            w_demurrage=lv.get("w_demurrage", 0.0),
            ukc_margin_m=lv.get("ukc_margin_m", 0.5),
            max_channel_movements=lv.get("max_channel_movements", 2),
        )

    # ── Build scheduler config from levers ────────────────────────────────
    if is_per_ship:
        bs_cfgs = {}
        store = st.session_state.get("ship_berth_lever_store", {})
        for store_key, lever_vals in store.items():
            if "||" in store_key:
                stn, bc = store_key.split("||", 1)
                bs_cfgs[(bc, stn)] = _levers_to_config(lever_vals)
        sched_config = BerthSchedulerConfig(
            global_config=SchedulerConfig(),
            berth_ship_configs=bs_cfgs,
        )
    else:
        sched_config = _levers_to_config(global_levers)


    # ── Build berths from port config ─────────────────────────────────────
    cp_berths = []
    for b in berth_list:
        cp_berths.append(BerthInput(
            berth_code=b.get("berth_code", ""),
            berth_name=b.get("berth_name", b.get("berth_code", "")),
            max_loa_m=float(b.get("max_loa_m", 300)),
            max_beam_m=float(b.get("max_beam_m", 50)),
            max_draft_m=float(b.get("max_draft_m", 15)),
            depth_m=float(b.get("depth_m", 15)),
            allowed_vessel_types=b.get("allowed_vessel_types", []),
            allowed_cargo_types=b.get("allowed_cargo_types", []),
            allow_24x7=b.get("allow_24x7", True),
        ))

    # ── Vessel Queue Input ────────────────────────────────────────────────
    render_section_header(
        title="Vessel Queue",
        subtitle="Add vessels to the optimization queue",
        icon="🚢",
    )

    # Quick-add multiple vessels
    n_vessels = st.number_input("Number of vessels", 1, 20, 3, key="n_v")

    vessel_data = []
    for vi in range(int(n_vessels)):
        with st.expander(f"Vessel {vi+1}", expanded=(vi < 2)):
            c1, c2, c3 = st.columns(3)
            with c1:
                vname = st.text_input("Name", f"Vessel_{vi+1}", key=f"vn_{vi}")
                vloa = st.number_input("LOA (m)", 50.0, 400.0, 180.0, 10.0, key=f"vloa_{vi}")
            with c2:
                vbeam = st.number_input("Beam (m)", 5.0, 80.0, 28.0, 1.0, key=f"vbeam_{vi}")
                vdraft = st.number_input("Draft (m)", 3.0, 25.0, 9.0, 0.5, key=f"vdr_{vi}")
            with c3:
                vcargo = st.number_input("Cargo (tons)", 0.0, 200000.0, 20000.0, 1000.0, key=f"vc_{vi}")
                veta = st.number_input("ETA (hours from now)", 0.0, 168.0, float(vi * 4), 1.0, key=f"veta_{vi}")

            # Second row for remaining fields
            c4, c5 = st.columns(2)
            with c4:
                vsvc = st.number_input("Service Time (hours)", 4.0, 96.0, 24.0, 2.0, key=f"vsvc_{vi}")

            # Ship type selector
            from models import SHIP_TYPES as _ST, CARGO_TYPES as _CT
            vtype = st.selectbox("Vessel Type", _ST, index=0, key=f"vtype_{vi}")
            vcargo_type = st.selectbox("Cargo Type", _CT, index=0, key=f"vctype_{vi}")

            vessel_data.append(VesselInput(
                vessel_id=f"V{vi+1}",
                name=vname,
                vessel_type=vtype,
                cargo_type=vcargo_type,
                loa_m=vloa,
                beam_m=vbeam,
                draft_m=vdraft,
                cargo_tons=vcargo,
                eta_minutes=int(veta * 60),
                service_time_minutes=int(vsvc * 60),
                needs_tug=True,
                needs_pilot=True,
                customs_cleared=True,
            ))

    # ── Run Optimizer ─────────────────────────────────────────────────────
    st.markdown("---")
    run_col1, run_col2 = st.columns([3, 1])
    with run_col1:
        run_btn = st.button(
            "🚀 Run CP-SAT Optimizer",
            type="primary",
            use_container_width=True,
            key="run_cpsat",
        )
    with run_col2:
        pilot_cap = st.number_input("Pilots", 1, 10, 2, key="pilot_c")

    if run_btn:
        resources = [ResourceInput("pilot", capacity=int(pilot_cap))]

        # ML enrichment: predict service times if trained models exist
        ml_predictions = {}
        if is_trained(selected_port):
            try:
                ml_predictions = enrich_vessels_with_ml(
                    vessel_data, cp_berths, selected_port,
                    override_service_time=True,
                )
            except Exception:
                pass  # Graceful fallback — use user-provided values

        with st.spinner("Running CP-SAT constraint solver..."):
            scheduler = RollingHorizonScheduler(sched_config)
            snapshot = scheduler.optimize(vessel_data, cp_berths, resources=resources)

        result = snapshot.solver_result
        if result is None:
            st.error("Solver returned no result.")
            st.stop()

        # Store result in session state for scenario analysis
        st.session_state["opt_result"] = result
        st.session_state["opt_vessels"] = vessel_data
        st.session_state["opt_berths"] = cp_berths
        st.session_state["opt_config"] = sched_config
        st.session_state["opt_resources"] = resources
        st.session_state["opt_ml_preds"] = ml_predictions
        st.session_state["opt_snapshot"] = snapshot
        # Clear previous overrides on new optimization
        st.session_state.pop("scenario_impact", None)
        st.session_state.pop("active_result", None)
        st.session_state.pop("assignment_overrides", None)
        st.session_state.pop("ranked_alternatives", None)
        st.session_state.pop("cascade_result", None)
        # Clear stale dropdown widget keys so selectboxes don't
        # retain previous berth selections and trigger phantom overrides
        from ui.components.berth_dropdown import bump_dd_version
        bump_dd_version()

    # ══════════════════════════════════════════════════════════════════════
    #  RESULTS: Interactive Decision Cockpit
    # ══════════════════════════════════════════════════════════════════════
    result = st.session_state.get("opt_result")
    if result is None:
        st.info("Click **Run CP-SAT Optimizer** to generate a schedule.")
        st.stop()

    vessel_data = st.session_state.get("opt_vessels", [])
    cp_berths = st.session_state.get("opt_berths", [])
    sched_config = st.session_state.get("opt_config", SchedulerConfig())
    resources = st.session_state.get("opt_resources", [])
    ml_predictions = st.session_state.get("opt_ml_preds", {})

    # ── Global State Init ─────────────────────────────────────────────
    from ui.state_manager import (
        init_state, get_overrides, has_overrides,
        ensure_ranked_alternatives, apply_override, reset_to_optimal,
    )
    from ui.components.berth_dropdown import render_berth_dropdown
    from ui.tooltip_builder import build_confidence_tooltip
    init_state()

    # Use active (potentially overridden) result if available, fallback to original
    active_result = st.session_state.get("active_result") or result
    overrides_map = get_overrides()

    # ── Status Banner ─────────────────────────────────────────────────
    status_color = "#10b981" if result.status in (OPTIMAL, FEASIBLE) else "#ef4444"
    status_text = result.status_name
    st.markdown(
        f'<div class="success-banner" style="border-left:4px solid {status_color};">'
        f'<div class="success-icon">{"✅" if result.status in (OPTIMAL, FEASIBLE) else "❌"}</div>'
        f'<div class="success-text">'
        f'Solver: <strong>{status_text}</strong> · '
        f'{result.solve_time_sec:.2f}s · '
        f'{len(result.assignments)}/{len(vessel_data)} vessels assigned'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # ── Show Impact Banner if Overrides Were Applied ──────────────────
    scenario_impact = st.session_state.get("scenario_impact")
    if scenario_impact and has_overrides():
        render_impact_banner(scenario_impact)

    # ── Cascade Conflict Banner ───────────────────────────────────────
    cascade_result = st.session_state.get("cascade_result")
    if cascade_result and cascade_result.has_conflicts:
        cascade_items = ""
        for r in cascade_result.reassignments:
            cascade_items += (
                f'<div style="display:flex;align-items:center;gap:6px;'
                f'padding:4px 0;border-bottom:1px solid rgba(251,146,60,0.15);">'
                f'<span style="font-weight:700;">{r.vessel_name}</span>'
                f'<span style="color:#94a3b8;">→</span>'
                f'<span style="font-weight:600;color:#f59e0b;">{r.from_berth}</span>'
                f'<span style="color:#94a3b8;">➜</span>'
                f'<span style="font-weight:600;color:#10b981;">{r.to_berth}</span>'
                f'<span style="color:#94a3b8;font-size:11px;margin-left:auto;">'
                f'{r.reason}</span>'
                f'</div>'
            )
        st.markdown(
            f'<div style="background:linear-gradient(135deg,rgba(251,146,60,0.08),'
            f'rgba(251,146,60,0.03));border:1px solid rgba(251,146,60,0.3);'
            f'border-left:4px solid #f59e0b;border-radius:8px;padding:14px 18px;'
            f'margin:8px 0 16px;">'
            f'<div style="display:flex;align-items:center;gap:6px;margin-bottom:8px;">'
            f'<span style="font-size:16px;">⚠️</span>'
            f'<span style="font-weight:700;color:#f59e0b;font-size:13px;">'
            f'BERTH CONFLICT AUTO-RESOLVED</span>'
            f'<span style="color:#94a3b8;font-size:11px;margin-left:8px;">'
            f'{cascade_result.cascade_depth} level{"s" if cascade_result.cascade_depth > 1 else ""} '
            f'of cascading reassignment</span>'
            f'</div>'
            f'<div style="font-size:12px;color:#cbd5e1;">{cascade_items}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Data Quality Panel ─────────────────────────────────────────────
    try:
        _pm_dash = _get_port_master(selected_port)
        if _pm_dash:
            from optimization_engine.constraint_library import ConstraintLibrary
            _cl_dash = ConstraintLibrary(_pm_dash)
            _sum_dash = _cl_dash.summary()
            from data_layer.quality import score_berth_quality
            _scores_dash = [score_berth_quality(b) for b in _pm_dash.berths.values()]
            _avg_dash = sum(e.overall_score for e in _scores_dash) / max(len(_scores_dash), 1)
            _gate_dash = "GREEN" if _avg_dash >= 80 else ("YELLOW" if _avg_dash >= 60 else "RED")

            with st.expander("📊 Data Quality & Intelligence", expanded=False):
                dq_c1, dq_c2 = st.columns([1, 1])
                with dq_c1:
                    render_data_quality_badge(
                        gate=_gate_dash, score=_avg_dash,
                        berth_count=_sum_dash['total_berths'],
                        spec_coverage=_sum_dash['spec_coverage_pct'],
                        constraint_count=_sum_dash['total_constraints'],
                    )
                with dq_c2:
                    # Model metrics if available
                    _model_info = get_model_info(selected_port)
                    if _model_info and "results" in _model_info:
                        _mr = _model_info["results"]
                        if "service_time" in _mr:
                            render_model_metrics_card(
                                "Service Time Predictor",
                                _mr["service_time"],
                                _mr["service_time"].get("top_features"),
                            )
                        if "berth_suitability" in _mr:
                            render_model_metrics_card(
                                "Berth Suitability",
                                _mr["berth_suitability"],
                                _mr["berth_suitability"].get("top_features"),
                            )
                    else:
                        st.info("Train models to see ML metrics here.")
    except Exception:
        pass

    # ── KPI Dashboard ─────────────────────────────────────────────────
    if active_result.assignments:
        vessels_dict = {v.vessel_id: v for v in vessel_data}
        berths_dict = {b.berth_code: b for b in cp_berths}

        # Cost computation (for both original and active)
        cost_engine = CostEngine()
        cost_summary = cost_engine.compute_schedule_cost(
            active_result.assignments, vessels_dict, berths_dict,
        )
        # Original cost for delta comparison
        orig_cost_summary = cost_engine.compute_schedule_cost(
            result.assignments, vessels_dict, berths_dict,
        )

        # KPI computation
        kpi_calc = KPICalculator()
        dash = kpi_calc.compute(
            active_result, vessels_dict, berths_dict,
            cost_summary=cost_summary,
        )

        # Confidence computation
        conf_calc = ConfidenceCalculator()
        _pm = _get_port_master(selected_port)
        checker = FeasibilityChecker(sched_config, port_master=_pm)
        confidence_data = {}
        confidence_detail = {}
        feas_reports = {}
        for a in active_result.assignments:
            v = vessels_dict.get(a.vessel_id)
            b = berths_dict.get(a.berth_code)
            if v and b:
                report = checker.check(v, b)
                feas_reports[a.vessel_id] = report
                conf = conf_calc.compute(
                    feasibility_checks=report.checks,
                    solver_status=active_result.status,
                )
                confidence_data[a.vessel_id] = conf.confidence_pct
                confidence_detail[a.vessel_id] = conf

        # Original confidence for deltas
        orig_confidence = {}
        for a in result.assignments:
            v = vessels_dict.get(a.vessel_id)
            b = berths_dict.get(a.berth_code)
            if v and b:
                report = checker.check(v, b)
                conf = conf_calc.compute(
                    feasibility_checks=report.checks,
                    solver_status=result.status,
                )
                orig_confidence[a.vessel_id] = conf.confidence_pct

        # Pre-compute ranked alternatives
        ranked_alts = ensure_ranked_alternatives(
            vessel_data, cp_berths, sched_config, resources, result
        )

        # Build original assignment map for delta comparison
        orig_assign_map = {a.vessel_id: a for a in result.assignments}
        orig_cost_map = {bd.vessel_id: bd for bd in orig_cost_summary.breakdowns}
        active_cost_map = {bd.vessel_id: bd for bd in cost_summary.breakdowns}

        # ── Generate Structured Explanations (same engine as Get Recommendation page) ──
        from explanation_engine.structured_explanation import StructuredExplanationEngine
        _struct_engine = StructuredExplanationEngine()
        struct_explanations = {}  # vid -> StructuredExplanation
        for a in active_result.assignments:
            v = vessels_dict.get(a.vessel_id)
            b = berths_dict.get(a.berth_code)
            if not v or not b:
                continue
            # Find the berth info dict from berth_list (has full config data)
            bi = next((x for x in berth_list if x.get("berth_code") == a.berth_code), {})
            # Build cost breakdown dict for commercial assessment
            cbd = active_cost_map.get(a.vessel_id)
            cost_bd = {
                "total_cost": cbd.net_cost if cbd else 0,
                "waiting_cost": cbd.waiting_cost if cbd else 0,
                "fuel_cost": cbd.fuel_burn_cost if cbd else 0,
            } if cbd else None
            try:
                se = _struct_engine.explain(
                    vessel={
                        "name": v.name or v.vessel_id,
                        "vessel_id": v.vessel_id,
                        "loa": v.loa_m,
                        "draft": v.draft_m,
                        "beam": v.beam_m,
                        "dwt": 0,
                        "vessel_type": getattr(v, "vessel_type", ""),
                        "cargo_type": getattr(v, "cargo_type", ""),
                        "cargo_tons": getattr(v, "cargo_tons", 0),
                    },
                    berth_info=bi,
                    wait_hours=a.waiting_minutes / 60,
                    service_hours=a.service_minutes / 60,
                    cost_breakdown=cost_bd,
                )
                struct_explanations[a.vessel_id] = se
            except Exception:
                pass  # Graceful fallback — sections will just skip reasoning

        # ── Overall Status Indicator ─────────────────────────────────
        _has_ov = has_overrides()
        _n_ov = len(overrides_map)
        if _has_ov:
            st.markdown(
                f'<div style="background:var(--amber-bg);border:1px solid var(--amber);'
                f'border-radius:var(--r-sm);padding:10px 16px;margin:4px 0 12px;'
                f'display:flex;align-items:center;gap:10px;">'
                f'<span style="font-size:18px;">⚠</span>'
                f'<span style="color:var(--amber-text);font-weight:700;font-size:13px;">'
                f'{_n_ov} modification{"s" if _n_ov != 1 else ""} active</span>'
                f'<span style="color:var(--text3);font-size:12px;margin-left:8px;">'
                f'Metrics below reflect the modified schedule — click Reset to see optimal</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="background:var(--green-bg);border:1px solid var(--green);'
                'border-radius:var(--r-sm);padding:10px 16px;margin:4px 0 12px;'
                'display:flex;align-items:center;gap:10px;">'
                '<span style="font-size:18px;">✅</span>'
                '<span style="color:var(--green);font-weight:700;font-size:13px;">'
                'Viewing OPTIMAL solution from CP-SAT solver</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        render_section_header(title="Schedule KPIs", icon="📊", badge_text="Real-time")

        # Baseline KPIs for delta comparison
        if _has_ov:
            orig_dash = kpi_calc.compute(
                result, vessels_dict, berths_dict,
                cost_summary=orig_cost_summary,
            )

        def _kpi_delta(curr, orig, fmt=".1f", suffix="", invert=False):
            """Build delta badge. invert=True means higher is worse."""
            d = curr - orig
            if abs(d) < 0.05:
                return ""
            color = "var(--red)" if (d > 0) == (not invert) else "var(--green)"
            if invert:
                color = "var(--red)" if d > 0 else "var(--green)"
            sign = "+" if d > 0 else ""
            return f' <span style="color:{color};font-size:10px;font-weight:600;">({sign}{d:{fmt}}{suffix})</span>'

        # Build KPI values with optional deltas
        wait_val = f"{dash.avg_waiting_hours:.1f}h"
        util_val = f"{dash.berth_utilization_pct:.0f}%"
        sla_val = f"{dash.sla_compliance_pct:.0f}%"
        rev_val = f"${cost_summary.total_revenue:,.0f}"
        cost_val = f"${cost_summary.total_cost:,.0f}"
        if _has_ov:
            wait_val += _kpi_delta(dash.avg_waiting_hours, orig_dash.avg_waiting_hours, ".1f", "h", invert=True)
            util_val += _kpi_delta(dash.berth_utilization_pct, orig_dash.berth_utilization_pct, ".0f", "%")
            sla_val += _kpi_delta(dash.sla_compliance_pct, orig_dash.sla_compliance_pct, ".0f", "%")
            rev_val += _kpi_delta(cost_summary.total_revenue, orig_cost_summary.total_revenue, ",.0f", "")
            cost_val += _kpi_delta(cost_summary.total_cost, orig_cost_summary.total_cost, ",.0f", "", invert=True)

        render_kpi_row([
            {"icon": "⏱", "value": wait_val, "label": "Avg waiting time"},
            {"icon": "📈", "value": util_val, "label": "Berth Util."},
            {"icon": "✅", "value": sla_val, "label": "SLA Compliance"},
            {"icon": "💰", "value": rev_val, "label": "Revenue"},
        ])

        render_kpi_row([
            {"icon": "💸", "value": cost_val, "label": "Total Cost"},
            {"icon": "📦", "value": f"{dash.total_cargo_tons:,.0f}t", "label": "Cargo"},
            {"icon": "🚢", "value": str(dash.vessels_assigned), "label": "Assigned"},
            {"icon": "⚡", "value": f"{result.solve_time_sec:.2f}s", "label": "Solve Time"},
        ])

        # ══════════════════════════════════════════════════════════════
        #  RESET TO OPTIMAL (only visible when overrides exist)
        # ══════════════════════════════════════════════════════════════
        if has_overrides():
            _, reset_col, _ = st.columns([5, 2, 5])
            with reset_col:
                if st.button("↩ Reset to Optimal", use_container_width=True):
                    reset_to_optimal()
                    st.rerun()

        # ══════════════════════════════════════════════════════════════
        #  SECTION 1: SCHEDULE ASSIGNMENTS (Primary Interaction Surface)
        # ══════════════════════════════════════════════════════════════
        render_section_header(
            title="Schedule Assignments",
            subtitle="Click the berth dropdown to explore alternatives — all views update automatically",
            icon="📋",
        )

        # Render each vessel as a row with inline dropdown
        _pending_override = None
        for a in active_result.assignments:
            vid = a.vessel_id
            vessel_name = a.vessel_name or vid
            v = vessels_dict.get(vid)
            is_modified = vid in overrides_map
            orig_a = orig_assign_map.get(vid)

            # Row container with modified highlighting
            row_border = "border-left:3px solid var(--accent);" if is_modified else "border-left:3px solid transparent;"
            row_bg = "background:var(--accent-bg);" if is_modified else "background:var(--bg-card);"

            # Delta badges
            delta_html = ""
            if is_modified and orig_a:
                wait_delta = (a.waiting_minutes - orig_a.waiting_minutes) / 60
                if abs(wait_delta) > 0.05:
                    w_color = "var(--red)" if wait_delta > 0 else "var(--green)"
                    w_sign = "+" if wait_delta > 0 else ""
                    delta_html += f'<span class="badge-delta" style="color:{w_color};background:{w_color}11;border:1px solid {w_color}33;border-radius:12px;padding:2px 8px;font-size:11px;font-weight:600;margin-right:4px;">{w_sign}{wait_delta:.1f}h wait</span>'

                # Cost delta
                orig_bd = orig_cost_map.get(vid)
                curr_bd = active_cost_map.get(vid)
                if orig_bd and curr_bd:
                    cost_d = curr_bd.net_cost - orig_bd.net_cost
                    if abs(cost_d) > 1:
                        c_color = "var(--red)" if cost_d > 0 else "var(--green)"
                        c_sign = "+" if cost_d > 0 else ""
                        delta_html += f'<span class="badge-delta" style="color:{c_color};background:{c_color}11;border:1px solid {c_color}33;border-radius:12px;padding:2px 8px;font-size:11px;font-weight:600;margin-right:4px;">{c_sign}${cost_d:,.0f}</span>'

                # Confidence delta
                orig_c = orig_confidence.get(vid, 0)
                curr_c = confidence_data.get(vid, 0)
                conf_d = curr_c - orig_c
                if abs(conf_d) > 0.5:
                    cd_color = "var(--green)" if conf_d > 0 else "var(--red)"
                    cd_sign = "+" if conf_d > 0 else ""
                    delta_html += f'<span class="badge-delta" style="color:{cd_color};background:{cd_color}11;border:1px solid {cd_color}33;border-radius:12px;padding:2px 8px;font-size:11px;font-weight:600;">{cd_sign}{conf_d:.0f}% conf</span>'

            if is_modified:
                mod_badge = '<span style="background:var(--amber-bg);color:var(--amber-text);padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin-left:8px;">⚠ MODIFIED</span>'
            else:
                mod_badge = '<span style="background:var(--green-bg);color:var(--green);padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin-left:8px;">✅ OPTIMAL</span>'

            # Render row header
            st.markdown(
                f'<div style="{row_border}{row_bg}border-radius:var(--r-sm);padding:10px 14px;'
                f'margin-bottom:2px;box-shadow:var(--shadow-xs);">'
                f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
                f'<div style="display:flex;align-items:center;gap:8px;">'
                f'<span style="font-weight:700;color:var(--text);font-size:14px;">{vessel_name}</span>'
                f'{mod_badge}'
                f'</div>'
                f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">'
                f'<span style="color:var(--text3);font-size:12px;">Start {a.start_minutes/60:.1f}h → End {a.end_minutes/60:.1f}h</span>'
                f'<span style="color:var(--text3);font-size:12px;">·</span>'
                f'<span style="color:var(--text3);font-size:12px;">Wait {a.waiting_minutes/60:.1f}h</span>'
                f'<span style="color:var(--text3);font-size:12px;">·</span>'
                f'<span style="color:var(--text3);font-size:12px;">Service {a.service_minutes/60:.0f}h</span>'
                f'{"<span style=&quot;color:var(--red);font-size:11px;font-weight:700;&quot;>SLA VIOLATED</span>" if a.sla_exceeded else ""}'
                f'</div>'
                f'</div>'
                f'<div style="margin-top:4px;">{delta_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            # Structured reasoning summary from same engine as Get Recommendation
            se = struct_explanations.get(vid)
            if se:
                # Compact physical fit + operational + performance summary
                phys_items = []
                for pa in se.physical.assessments:
                    sc = "var(--green)" if pa.status.value in ("pass", "ok") else ("var(--amber)" if pa.status.value == "tight" else "var(--red)")
                    phys_items.append(f'<span style="color:{sc};font-size:12px;">{pa.icon} {pa.compact_text}</span>')
                op_items = []
                for pa in se.operational.assessments[:2]:
                    sc = "var(--green)" if pa.status.value in ("pass", "ok") else ("var(--amber)" if pa.status.value == "tight" else "var(--red)")
                    op_items.append(f'<span style="color:{sc};font-size:12px;">{pa.icon} {pa.compact_text}</span>')
                perf_items = []
                for pa in se.performance.assessments:
                    sc = "var(--green)" if pa.status.value in ("pass", "ok") else ("var(--amber)" if pa.status.value == "tight" else "var(--red)")
                    perf_items.append(f'<span style="color:{sc};font-size:12px;">{pa.icon} {pa.compact_text}</span>')
                all_tags = phys_items + op_items + perf_items
                if all_tags:
                    tags_html = ' &nbsp;·&nbsp; '.join(all_tags)
                    st.markdown(
                        f'<div style="padding:4px 14px 8px 17px;font-size:12px;color:var(--text3);'
                        f'border-left:3px solid transparent;">'
                        f'<span style="color:var(--text3);font-weight:600;font-size:10px;'
                        f'text-transform:uppercase;letter-spacing:0.5px;margin-right:8px;">'
                        f'AI REASONING</span>{tags_html}</div>',
                        unsafe_allow_html=True,
                    )

            # Inline berth dropdown
            new_berth = render_berth_dropdown(
                vessel_id=vid,
                vessel_name=vessel_name,
                current_berth=a.berth_code,
                ranked_alternatives=ranked_alts.get(vid, []),
                key_suffix="sched",
            )

            # Compare dropdown selection against the BASELINE berth (not active_result)
            # This prevents stale widget keys from triggering phantom overrides
            baseline_berth = orig_assign_map.get(vid)
            baseline_bc = baseline_berth.berth_code if baseline_berth else a.berth_code
            if new_berth and new_berth != baseline_bc:
                _pending_override = (vid, new_berth)

        # Apply any pending override
        if _pending_override:
            vid, new_bc = _pending_override
            apply_override(vid, new_bc, vessel_data, cp_berths, sched_config, resources, result)
            st.rerun()

        # ══════════════════════════════════════════════════════════════
        #  SECTION 2: COST BREAKDOWN
        # ══════════════════════════════════════════════════════════════
        st.markdown("---")
        render_section_header(
            title="Cost Breakdown per Vessel",
            subtitle="Inline berth selection — costs recalculate on change",
            icon="💰",
        )

        cost_pending = None
        for bd in cost_summary.breakdowns:
            vid = bd.vessel_id
            vessel_name = bd.vessel_name or vid
            is_modified = vid in overrides_map
            orig_bd = orig_cost_map.get(vid)

            net_delta = ""
            if is_modified and orig_bd:
                d = bd.net_cost - orig_bd.net_cost
                if abs(d) > 1:
                    d_color = "var(--red)" if d > 0 else "var(--green)"
                    d_sign = "+" if d > 0 else ""
                    net_delta = f'<span style="color:{d_color};font-weight:700;font-size:12px;margin-left:8px;">{d_sign}${d:,.0f}</span>'

            row_border = "border-left:3px solid var(--accent);" if is_modified else "border-left:3px solid transparent;"
            row_bg = "background:var(--accent-bg);" if is_modified else "background:var(--bg-card);"

            cost_badge = '<span style="background:var(--amber-bg);color:var(--amber-text);padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin-left:6px;">⚠ MODIFIED</span>' if is_modified else '<span style="background:var(--green-bg);color:var(--green);padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin-left:6px;">✅ OPTIMAL</span>'

            # Commercial reasoning from structured explanation
            cost_se = struct_explanations.get(vid)
            commercial_html = ""
            if cost_se and cost_se.commercial.assessments:
                comm_parts = []
                for ca in cost_se.commercial.assessments:
                    sc = "var(--green)" if ca.status.value in ("pass", "ok") else ("var(--amber)" if ca.status.value == "tight" else ("var(--red)" if ca.status.value == "fail" else "var(--accent)"))
                    comm_parts.append(f'<span style="color:{sc};font-size:11px;">{ca.icon} {ca.compact_text}</span>')
                if comm_parts:
                    commercial_html = (
                        f'<div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--bg-muted);'
                        f'display:flex;gap:10px;flex-wrap:wrap;align-items:center;">'
                        f'<span style="color:var(--text3);font-weight:600;font-size:9px;'
                        f'text-transform:uppercase;letter-spacing:0.5px;">COMMERCIAL</span>'
                        f'{" ".join(comm_parts)}'
                        f'</div>'
                    )

            st.markdown(
                f'<div style="{row_border}{row_bg}border-radius:var(--r-sm);padding:10px 14px;'
                f'margin-bottom:2px;box-shadow:var(--shadow-xs);">'
                f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;">'
                f'<div style="display:flex;align-items:center;"><span style="font-weight:700;color:var(--text);font-size:14px;">{vessel_name}</span>{cost_badge}</div>'
                f'<div style="display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--text2);">'
                f'<span>Waiting <b>${bd.waiting_cost:,.0f}</b></span>'
                f'<span>Fuel <b>${bd.fuel_burn_cost:,.0f}</b></span>'
                f'<span>Equipment <b>${bd.equipment_rental:,.0f}</b></span>'
                f'<span>SLA Penalty <b>${bd.sla_penalty:,.0f}</b></span>'
                f'<span style="font-weight:800;color:var(--text);">Net ${bd.net_cost:,.0f}{net_delta}</span>'
                f'</div>'
                f'</div>'
                f'{commercial_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            new_berth = render_berth_dropdown(
                vessel_id=vid,
                vessel_name=vessel_name,
                current_berth=bd.berth_code,
                ranked_alternatives=ranked_alts.get(vid, []),
                key_suffix="cost",
            )
            if new_berth:
                base_a = orig_assign_map.get(vid)
                base_bc = base_a.berth_code if base_a else bd.berth_code
                if new_berth != base_bc:
                    cost_pending = (vid, new_berth)

        if cost_pending:
            vid, new_bc = cost_pending
            apply_override(vid, new_bc, vessel_data, cp_berths, sched_config, resources, result)
            st.rerun()

        # ══════════════════════════════════════════════════════════════
        #  SECTION 3: CALIBRATED CONFIDENCE
        # ══════════════════════════════════════════════════════════════
        st.markdown("---")
        render_section_header(
            title="Calibrated Confidence",
            subtitle="Original vs current confidence — inline berth selector synced across views",
            icon="⭐",
        )

        conf_pending = None
        for a in active_result.assignments:
            vid = a.vessel_id
            vessel_name = a.vessel_name or vid
            is_modified = vid in overrides_map
            conf_obj = confidence_detail.get(vid)
            orig_c = orig_confidence.get(vid, 0)
            curr_c = confidence_data.get(vid, 0)

            # Confidence display
            conf_diff = curr_c - orig_c
            if abs(conf_diff) > 0.5:
                conf_arrow = "↑" if conf_diff > 0 else "↓"
                conf_color = "var(--green)" if conf_diff > 0 else "var(--red)"
                conf_delta_str = f'<span style="color:{conf_color};font-weight:700;font-size:12px;margin-left:6px;">{conf_arrow} {conf_diff:+.0f}%</span>'
            else:
                conf_delta_str = ""

            row_border = "border-left:3px solid var(--accent);" if is_modified else "border-left:3px solid transparent;"
            row_bg = "background:var(--accent-bg);" if is_modified else "background:var(--bg-card);"

            risk_badge = ""
            if conf_obj:
                risk_colors = {"LOW": "var(--green)", "MEDIUM": "var(--amber)", "HIGH": "var(--red)"}
                rc = risk_colors.get(conf_obj.risk_level, "var(--text3)")
                risk_badge = f'<span style="color:{rc};font-weight:600;font-size:11px;margin-left:8px;">{conf_obj.risk_level} RISK</span>'

            tooltip_text = build_confidence_tooltip(
                vessel_name=vessel_name,
                orig_conf=orig_c,
                curr_conf=curr_c,
                confidence_detail=conf_obj,
                feas_report=feas_reports.get(vid),
            )
            tooltip = f' title="{tooltip_text}"'

            conf_badge = '<span style="background:var(--amber-bg);color:var(--amber-text);padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin-left:6px;">⚠ MODIFIED</span>' if is_modified else '<span style="background:var(--green-bg);color:var(--green);padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin-left:6px;">✅ OPTIMAL</span>'

            # 4-factor confidence breakdown
            factors_html = ""
            if conf_obj:
                factor_pairs = [
                    ("Feasibility", conf_obj.feasibility_stability * 100),
                    ("Prediction", conf_obj.prediction_certainty * 100),
                    ("Historical", conf_obj.historical_match * 100),
                    ("Compatibility", conf_obj.compatibility_score * 100),
                ]
                factor_tags = []
                for fn, fv in factor_pairs:
                    fc = "var(--green)" if fv > 60 else ("var(--amber)" if fv > 30 else "var(--red)")
                    factor_tags.append(
                        f'<span style="font-size:11px;"><span style="color:var(--text3);">{fn}:</span> '
                        f'<span style="color:{fc};font-weight:700;">{fv:.0f}%</span></span>'
                    )
                factors_html = (
                    f'<div style="margin-top:6px;padding-top:6px;border-top:1px solid var(--bg-muted);'
                    f'display:flex;gap:12px;flex-wrap:wrap;align-items:center;">'
                    f'<span style="color:var(--text3);font-weight:600;font-size:9px;'
                    f'text-transform:uppercase;letter-spacing:0.5px;">FACTORS</span>'
                    f'{" ".join(factor_tags)}'
                    f'</div>'
                )

            # Tight constraints from structured explanation
            constraints_html = ""
            conf_se = struct_explanations.get(vid)
            if conf_se:
                tight_items = [a_item for a_item in conf_se.all_assessments
                               if a_item.status.value in ("tight", "fail")]
                if tight_items:
                    c_tags = []
                    for ti in tight_items[:3]:
                        tc = "var(--amber)" if ti.status.value == "tight" else "var(--red)"
                        c_tags.append(f'<span style="color:{tc};font-size:11px;">{ti.icon} {ti.compact_text}</span>')
                    constraints_html = (
                        f'<div style="margin-top:4px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;">'
                        f'<span style="color:var(--text3);font-weight:600;font-size:9px;'
                        f'text-transform:uppercase;letter-spacing:0.5px;">CONSTRAINTS</span>'
                        f'{" ".join(c_tags)}'
                        f'</div>'
                    )

            st.markdown(
                f'<div style="{row_border}{row_bg}border-radius:var(--r-sm);padding:10px 14px;'
                f'margin-bottom:2px;box-shadow:var(--shadow-xs);"{tooltip}>'
                f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px;">'
                f'<div style="display:flex;align-items:center;"><span style="font-weight:700;color:var(--text);font-size:14px;">{vessel_name}</span>{conf_badge}</div>'
                f'<div style="display:flex;align-items:center;gap:8px;">'
                f'<span style="font-size:13px;color:var(--text2);">Optimized: <b>{orig_c:.0f}%</b></span>'
                f'<span style="font-size:13px;color:var(--text2);">→</span>'
                f'<span style="font-size:16px;font-weight:800;color:var(--text);">{curr_c:.0f}%</span>'
                f'{conf_delta_str}{risk_badge}'
                f'</div></div>'
                f'{factors_html}'
                f'{constraints_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            new_berth = render_berth_dropdown(
                vessel_id=vid,
                vessel_name=vessel_name,
                current_berth=a.berth_code,
                ranked_alternatives=ranked_alts.get(vid, []),
                key_suffix="conf",
            )
            if new_berth:
                base_a = orig_assign_map.get(vid)
                base_bc = base_a.berth_code if base_a else a.berth_code
                if new_berth != base_bc:
                    conf_pending = (vid, new_berth)

        if conf_pending:
            vid, new_bc = conf_pending
            apply_override(vid, new_bc, vessel_data, cp_berths, sched_config, resources, result)
            st.rerun()

        # ══════════════════════════════════════════════════════════════
        #  SECTION 4: INTERACTIVE TIMELINE
        # ══════════════════════════════════════════════════════════════
        st.markdown("---")
        render_section_header(
            title="Interactive Berth Timeline",
            subtitle="Drag vessels between berth lanes to simulate alternative schedules",
            icon="🗓",
        )

        # Get current overrides for highlighting
        current_overrides = {}
        if scenario_impact and scenario_impact.new_result:
            orig_map_t = {a.vessel_id: a.berth_code for a in result.assignments}
            for a in active_result.assignments:
                if a.vessel_id in orig_map_t and orig_map_t[a.vessel_id] != a.berth_code:
                    current_overrides[a.vessel_id] = a.berth_code

        gantt_event = render_interactive_gantt(
            assignments=active_result.assignments,
            vessels_dict=vessels_dict,
            berths_dict=berths_dict,
            horizon_minutes=sched_config.horizon_minutes,
            cost_breakdowns=cost_summary.breakdowns,
            confidence_data=confidence_data,
            confidence_details=confidence_detail,
            feas_reports=feas_reports,
            overrides=current_overrides,
        )

        # Handle Drag-and-Drop from Timeline
        if gantt_event and isinstance(gantt_event, dict) and gantt_event.get("action") == "drag_drop":
            _vid = gantt_event.get("vessel_id")
            _new_berth = gantt_event.get("new_berth")
            _cur = next((a for a in active_result.assignments if a.vessel_id == _vid), None)
            if _cur and _cur.berth_code != _new_berth:
                apply_override(_vid, _new_berth, vessel_data, cp_berths, sched_config, resources, result)
                st.rerun()

        # ══════════════════════════════════════════════════════════════
        #  SECTION 5: FEASIBILITY MATRIX (Collapsible)
        # ══════════════════════════════════════════════════════════════
        with st.expander(f"📊 Feasibility Matrix ({len(vessel_data)}×{len(cp_berths)})", expanded=False):
            # Gist summary — per-vessel physical fit from structured explanations
            gist_parts = []
            for a in active_result.assignments:
                se = struct_explanations.get(a.vessel_id)
                vname = a.vessel_name or a.vessel_id
                if se:
                    tp = se.total_pass
                    tw = se.total_warn
                    tf = se.total_fail
                    if tf > 0:
                        verdict_color = "var(--red)"
                        verdict_text = f"{tf} fail"
                    elif tw > 0:
                        verdict_color = "var(--amber)"
                        verdict_text = f"{tw} tight"
                    else:
                        verdict_color = "var(--green)"
                        verdict_text = "All clear"
                    gist_parts.append(
                        f'<span style="font-size:12px;"><b>{vname}</b> → '
                        f'<span style="color:var(--green);">{tp}✔</span> '
                        f'<span style="color:var(--amber);">{tw}⚠</span> '
                        f'<span style="color:var(--red);">{tf}✖</span> '
                        f'<span style="color:{verdict_color};font-weight:700;">{verdict_text}</span></span>'
                    )
            if gist_parts:
                st.markdown(
                    f'<div style="background:var(--bg-muted);border-radius:var(--r-sm);padding:10px 16px;'
                    f'margin-bottom:12px;display:flex;gap:20px;flex-wrap:wrap;align-items:center;">'
                    f'<span style="color:var(--text3);font-weight:600;font-size:10px;'
                    f'text-transform:uppercase;letter-spacing:0.5px;">FEASIBILITY GIST</span>'
                    f'{" &nbsp;·&nbsp; ".join(gist_parts)}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            _pm2 = _get_port_master(selected_port)
            feas_checker = FeasibilityChecker(sched_config, port_master=_pm2)
            feas_matrix = feas_checker.check_all(vessel_data, cp_berths)

            render_feasibility_matrix(
                feasibility_matrix=feas_matrix,
                vessels=vessel_data,
                berths=cp_berths,
                current_assignments=active_result.assignments,
                overrides=overrides_map if has_overrides() else None,
            )

        # ══════════════════════════════════════════════════════════════
        #  SECTION 6: AI EXPLANATIONS — Full Structured Breakdown
        # ══════════════════════════════════════════════════════════════
        with st.expander("🧠 AI Assignment Explanations", expanded=False):
            for a in active_result.assignments:
                vid = a.vessel_id
                se = struct_explanations.get(vid)
                if se:
                    # Build a lightweight BerthOption-like object for _render_structured_breakdown
                    class _OptProxy:
                        pass
                    opt_proxy = _OptProxy()
                    opt_proxy.berth_code = a.berth_code
                    opt_proxy.rank = 0  # Not ranked in optimizer — single assignment
                    opt_proxy.confidence = confidence_data.get(vid, 0)
                    _render_structured_breakdown(opt_proxy, se)
                else:
                    # Fallback to AgenticExplainer if struct explanation unavailable
                    explainer = AgenticExplainer()
                    explanation = explainer.explain_assignment(
                        a, active_result, vessels_dict, berths_dict,
                    )
                    is_modified = vid in overrides_map
                    conf_val = confidence_data.get(vid, 0)
                    conf_color = "var(--green)" if conf_val > 60 else ("var(--amber)" if conf_val > 30 else "var(--red)")
                    mod_badge = (
                        '<span style="background:var(--amber-bg);color:var(--amber-text);'
                        'padding:2px 10px;border-radius:12px;font-size:10px;font-weight:700;'
                        'margin-left:8px;">⚠ MODIFIED</span>'
                        if is_modified else
                        '<span style="background:var(--green-bg);color:var(--green-text);'
                        'padding:2px 10px;border-radius:12px;font-size:10px;font-weight:700;'
                        'margin-left:8px;">✅ OPTIMAL</span>'
                    )
                    reasons_html = "".join(
                        f'<div style="display:flex;align-items:flex-start;gap:10px;'
                        f'padding:6px 0;border-bottom:1px solid var(--bg-muted);">'
                        f'<span style="color:var(--green);font-size:14px;min-width:18px;">✓</span>'
                        f'<span style="color:var(--text2);font-size:13px;flex:1;'
                        f'line-height:1.5;">{r}</span>'
                        f'</div>'
                        for r in explanation.reasons
                    )
                    st.markdown(
                        f'<div style="background:var(--bg-card);border:1px solid var(--border);'
                        f'border-radius:var(--r);padding:18px 22px;margin-bottom:12px;box-shadow:var(--shadow);">'
                        f'<div style="display:flex;align-items:center;justify-content:space-between;'
                        f'margin-bottom:12px;flex-wrap:wrap;gap:8px;">'
                        f'<div style="display:flex;align-items:center;gap:8px;">'
                        f'<span style="font-size:16px;font-weight:800;color:var(--text);">'
                        f'🏗️ {explanation.headline}</span>{mod_badge}</div>'
                        f'<span style="color:{conf_color};font-weight:800;font-size:16px;">'
                        f'{conf_val:.0f}%</span></div>'
                        f'<div>{reasons_html}</div>'
                        f'<div style="padding:8px 12px;background:var(--bg-muted);'
                        f'border-radius:var(--r-xs);font-size:12px;color:var(--text2);margin-top:8px;">'
                        f'💰 {explanation.cost_note}</div></div>',
                        unsafe_allow_html=True,
                    )

        # ML Prediction Summary
        if ml_predictions:
            with st.expander("🤖 ML Service Time Predictions", expanded=False):
                ml_data = []
                for vid, pred_h in ml_predictions.items():
                    v = vessels_dict.get(vid)
                    ml_data.append({
                        "Vessel": v.name or vid if v else vid,
                        "Predicted Service (h)": f"{pred_h:.1f}",
                        "Used in Optimizer": "Yes" if v and v.service_time_minutes == int(pred_h * 60) else "No",
                    })
                st.dataframe(pd.DataFrame(ml_data), use_container_width=True, hide_index=True)

    elif result.unassigned_vessels:
        st.error(f"Could not assign vessels: {', '.join(result.unassigned_vessels)}")


