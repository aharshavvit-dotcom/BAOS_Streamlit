"""
Data Quality Badge Component — Shows spec data health status.
Renders a compact visual badge showing data quality gate (GREEN/YELLOW/RED)
and optional detail tooltip.
"""
from __future__ import annotations
import streamlit as st


def render_data_quality_badge(
    gate: str = "unknown",
    score: float = 0.0,
    berth_count: int = 0,
    spec_coverage: float = 0.0,
    constraint_count: int = 0,
    compact: bool = False,
):
    """
    Render a data quality status badge.

    Args:
        gate: "GREEN", "YELLOW", "RED", or "unknown"
        score: Overall quality score (0-100)
        berth_count: Number of berths with spec data
        spec_coverage: % of constraints from spec sheets
        constraint_count: Total constraints loaded
        compact: If True, render minimal badge (for sidebar)
    """
    gate_upper = gate.upper() if gate else "UNKNOWN"

    # Color mapping
    colors = {
        "GREEN": {"bg": "rgba(16,185,129,0.15)", "border": "#10b981", "text": "#10b981", "dot": "#10b981"},
        "YELLOW": {"bg": "rgba(251,191,36,0.15)", "border": "#fbbf24", "text": "#f59e0b", "dot": "#fbbf24"},
        "RED": {"bg": "rgba(239,68,68,0.15)", "border": "#ef4444", "text": "#ef4444", "dot": "#ef4444"},
        "UNKNOWN": {"bg": "rgba(100,116,139,0.15)", "border": "#64748b", "text": "#64748b", "dot": "#64748b"},
    }
    c = colors.get(gate_upper, colors["UNKNOWN"])

    if compact:
        # Sidebar-style compact badge
        html = (
            f'<div style="display:flex;align-items:center;gap:6px;padding:4px 0;">'
            f'<div style="width:8px;height:8px;border-radius:50%;background:{c["dot"]};"></div>'
            f'<span style="font-size:11px;color:{c["text"]};font-weight:600;">'
            f'Data: {gate_upper}</span>'
            f'<span style="font-size:10px;color:#64748b;">{score:.0f}/100</span>'
            f'</div>'
        )
        st.markdown(html, unsafe_allow_html=True)
        return

    # Full badge with details
    html = (
        f'<div style="background:{c["bg"]};border:1px solid {c["border"]};'
        f'border-radius:10px;padding:12px 16px;margin:8px 0;">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;">'
        f'<div style="display:flex;align-items:center;gap:8px;">'
        f'<div style="width:10px;height:10px;border-radius:50%;background:{c["dot"]};'
        f'box-shadow:0 0 6px {c["dot"]}40;"></div>'
        f'<span style="font-size:13px;font-weight:700;color:{c["text"]};">'
        f'Data Quality: {gate_upper}</span>'
        f'</div>'
        f'<span style="font-size:20px;font-weight:800;color:{c["text"]};">'
        f'{score:.0f}<span style="font-size:11px;color:#64748b;">/100</span></span>'
        f'</div>'
    )

    if berth_count > 0 or constraint_count > 0:
        html += (
            f'<div style="display:flex;gap:16px;margin-top:8px;padding-top:8px;'
            f'border-top:1px solid {c["border"]}30;">'
            f'<div style="font-size:11px;color:#94a3b8;">'
            f'<strong style="color:#e2e8f0;">{berth_count}</strong> Berths</div>'
            f'<div style="font-size:11px;color:#94a3b8;">'
            f'<strong style="color:#e2e8f0;">{constraint_count}</strong> Constraints</div>'
            f'<div style="font-size:11px;color:#94a3b8;">'
            f'<strong style="color:#e2e8f0;">{spec_coverage:.0f}%</strong> Spec-backed</div>'
            f'</div>'
        )

    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_uncertainty_range(
    label: str,
    point: float,
    lower: float,
    upper: float,
    unit: str = "h",
    icon: str = "",
):
    """
    Render a value with uncertainty range bar.

    Args:
        label: Description (e.g., "Service Time")
        point: Point estimate (P50)
        lower: Lower bound (P25)
        upper: Upper bound (P75)
        unit: Unit suffix (e.g., "h", "min")
        icon: Optional icon emoji
    """
    width_pct = 0
    if upper > 0:
        lo_pct = max(0, (lower / upper) * 100)
        pt_pct = max(0, min(100, (point / upper) * 100))
        width_pct = 100 - lo_pct
    else:
        lo_pct = 0
        pt_pct = 50

    icon_html = f"{icon} " if icon else ""

    html = (
        f'<div style="margin:6px 0;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;'
        f'margin-bottom:3px;">'
        f'<span style="font-size:11px;color:#94a3b8;">{icon_html}{label}</span>'
        f'<span style="font-size:13px;font-weight:700;color:#e2e8f0;">'
        f'{point:.1f}{unit}'
        f'<span style="font-size:10px;color:#64748b;font-weight:400;"> '
        f'({lower:.1f}-{upper:.1f})</span></span>'
        f'</div>'
        # Range bar
        f'<div style="height:6px;background:#1e293b;border-radius:3px;position:relative;">'
        f'<div style="position:absolute;left:{lo_pct:.0f}%;width:{width_pct:.0f}%;'
        f'height:100%;background:linear-gradient(90deg,#3b82f6,#8b5cf6);'
        f'border-radius:3px;opacity:0.7;"></div>'
        f'<div style="position:absolute;left:{pt_pct:.0f}%;top:-2px;'
        f'width:4px;height:10px;background:#fff;border-radius:2px;'
        f'box-shadow:0 0 4px rgba(255,255,255,0.5);"></div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_model_metrics_card(
    model_name: str,
    metrics: dict,
    top_features: list = None,
):
    """
    Render a compact model performance card.

    Args:
        model_name: Display name (e.g., "Service Time Predictor")
        metrics: Dict of metric values
        top_features: Optional list of (feature_name, importance) tuples
    """
    # Build metric pills
    pills_html = ""
    metric_labels = {
        "mae": ("MAE", "h"),
        "r2": ("R2", ""),
        "accuracy": ("Acc", ""),
        "top3_accuracy": ("Top-3", ""),
        "coverage_pct": ("Coverage", "%"),
        "avg_uncertainty_width_h": ("Uncert.", "h"),
    }
    for key, (label, suffix) in metric_labels.items():
        val = metrics.get(key) or metrics.get("test", {}).get(key)
        if val is not None:
            if isinstance(val, float) and val < 1 and key in ("r2", "accuracy", "top3_accuracy"):
                display = f"{val*100:.1f}%"
            elif isinstance(val, float):
                display = f"{val:.2f}{suffix}"
            else:
                display = f"{val}{suffix}"
            pills_html += (
                f'<span style="background:rgba(99,102,241,0.15);color:#818cf8;'
                f'padding:2px 8px;border-radius:4px;font-size:10px;font-weight:600;'
                f'margin-right:4px;">{label}: {display}</span>'
            )

    # Feature importance bars
    feat_html = ""
    if top_features:
        max_imp = max(imp for _, imp in top_features) if top_features else 1
        for feat, imp in top_features[:5]:
            bar_w = (imp / max_imp) * 100
            feat_name = feat.replace("_", " ").title()[:20]
            feat_html += (
                f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0;">'
                f'<span style="font-size:9px;color:#94a3b8;width:80px;'
                f'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{feat_name}</span>'
                f'<div style="flex:1;height:4px;background:#1e293b;border-radius:2px;">'
                f'<div style="width:{bar_w:.0f}%;height:100%;background:#6366f1;'
                f'border-radius:2px;"></div></div>'
                f'<span style="font-size:9px;color:#64748b;">{imp:.3f}</span>'
                f'</div>'
            )

    html = (
        f'<div style="background:rgba(30,41,59,0.5);border:1px solid #334155;'
        f'border-radius:8px;padding:10px 12px;margin:4px 0;">'
        f'<div style="font-size:12px;font-weight:700;color:#e2e8f0;margin-bottom:6px;">'
        f'{model_name}</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:4px;margin-bottom:4px;">'
        f'{pills_html}</div>'
    )
    if feat_html:
        html += (
            f'<div style="margin-top:6px;padding-top:6px;border-top:1px solid #334155;">'
            f'<div style="font-size:9px;color:#64748b;margin-bottom:3px;'
            f'text-transform:uppercase;letter-spacing:0.5px;">Top Features</div>'
            f'{feat_html}</div>'
        )
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)
