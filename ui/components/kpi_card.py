"""
KPI Card Component — Reusable metric display tiles
Renders equal-height, aligned KPI cards with icon + value + label + optional delta.
"""
from __future__ import annotations
import streamlit as st


def render_kpi_card(
    icon: str,
    value: str,
    label: str,
    delta: str = "",
    delta_type: str = "neutral",
    value_color: str = "",
):
    """
    Render a single KPI card.

    Args:
        icon: Emoji or icon character
        value: Main display value (e.g., "85%", "2.3h")
        label: Description label below value
        delta: Optional delta text (e.g., "+5%", "-1.2h")
        delta_type: "positive", "negative", or "neutral"
        value_color: Optional CSS color for the value text
    """
    color_style = f'color:{value_color} !important;' if value_color else ''
    delta_html = ""
    if delta:
        delta_html = f'<div class="kpi-delta {delta_type}">{delta}</div>'

    html = (
        f'<div class="kpi-card fade-in">'
        f'<div class="kpi-icon">{icon}</div>'
        f'<div class="kpi-value" style="{color_style}">{value}</div>'
        f'<div class="kpi-label">{label}</div>'
        f'{delta_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_row(kpis: list):
    """
    Render a row of KPI cards in a CSS grid.

    Args:
        kpis: List of dicts, each containing:
              icon, value, label, and optionally delta, delta_type, value_color
    """
    cards_html = ""
    for kpi in kpis:
        color_style = f'color:{kpi.get("value_color", "")} !important;' if kpi.get("value_color") else ''
        delta_html = ""
        if kpi.get("delta"):
            dt = kpi.get("delta_type", "neutral")
            delta_html = f'<div class="kpi-delta {dt}">{kpi["delta"]}</div>'

        cards_html += (
            f'<div class="kpi-card fade-in">'
            f'<div class="kpi-icon">{kpi["icon"]}</div>'
            f'<div class="kpi-value" style="{color_style}">{kpi["value"]}</div>'
            f'<div class="kpi-label">{kpi["label"]}</div>'
            f'{delta_html}'
            f'</div>'
        )

    html = f'<div class="kpi-row">{cards_html}</div>'
    st.markdown(html, unsafe_allow_html=True)
