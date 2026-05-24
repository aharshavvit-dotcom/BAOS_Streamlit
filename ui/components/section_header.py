"""
Section Header Component — Consistent section titles with optional badge.
"""
from __future__ import annotations
import streamlit as st


def render_section_header(
    title: str,
    subtitle: str = "",
    icon: str = "",
    badge_text: str = "",
    badge_type: str = "info",
):
    """
    Render a styled section header.

    Args:
        title: Section title text
        subtitle: Optional subtitle/description
        icon: Optional emoji icon before title
        badge_text: Optional badge label (e.g., "3 Results", "AI Ready")
        badge_type: "success", "warning", or "info"
    """
    icon_html = f"{icon} " if icon else ""
    badge_html = ""
    if badge_text:
        badge_html = f' <span class="section-badge {badge_type}">{badge_text}</span>'

    sub_html = ""
    if subtitle:
        sub_html = f'<p class="section-header-sub">{subtitle}</p>'

    # Build as single-line HTML to prevent Streamlit markdown parser from breaking it
    html = (
        f'<div class="section-header fade-in">'
        f'<div class="section-header-title">{icon_html}{title}{badge_html}</div>'
        f'{sub_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

