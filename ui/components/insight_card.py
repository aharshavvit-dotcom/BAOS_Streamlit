"""
Insight Card Component — AI reasoning display with pros/cons and confidence.
"""
from __future__ import annotations
import streamlit as st


def render_insight_card(
    title: str,
    body: str,
    confidence: float = 0.0,
    risk: float = 0.0,
    pros: list = None,
    cons: list = None,
    icon: str = "🧠",
):
    """
    Render an AI insight/reasoning card.

    Args:
        title: Card title (e.g., "Berth NCQ1 Analysis")
        body: Main explanation text
        confidence: Confidence percentage (0-100)
        risk: Risk percentage (0-100)
        pros: List of advantage strings
        cons: List of consideration strings
        icon: Emoji icon for the card
    """
    pros = pros or []
    cons = cons or []

    if confidence > 60:
        conf_class, conf_label = "high", "HIGH"
    elif confidence > 30:
        conf_class, conf_label = "medium", "MEDIUM"
    else:
        conf_class, conf_label = "low", "LOW"

    if risk < 30:
        risk_class, risk_label = "high", "LOW"
    elif risk < 60:
        risk_class, risk_label = "medium", "MEDIUM"
    else:
        risk_class, risk_label = "low", "HIGH"

    pros_html = "".join(f'<div class="rec-pro">{p}</div>' for p in pros[:4])
    cons_html = "".join(f'<div class="rec-con">{c}</div>' for c in cons[:4])

    proscons_section = ""
    if pros or cons:
        proscons_section = (
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px;">'
            f'<div>{pros_html}</div>'
            f'<div>{cons_html}</div>'
            f'</div>'
        )

    html = (
        f'<div class="insight-card fade-in">'
        f'<div class="insight-card-title">'
        f'{icon} {title} '
        f'<span class="insight-tag {conf_class}">Confidence: {conf_label} ({confidence:.0f}%)</span> '
        f'<span class="insight-tag {risk_class}">Risk: {risk_label} ({risk:.0f}%)</span>'
        f'</div>'
        f'<div class="insight-card-body">{body}</div>'
        f'{proscons_section}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
