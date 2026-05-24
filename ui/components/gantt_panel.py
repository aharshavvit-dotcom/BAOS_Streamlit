"""
Gantt Panel Component — Visual schedule/timeline for berth recommendations.
Shows estimated berth occupancy windows as horizontal bars.
"""
from __future__ import annotations
import streamlit as st
from datetime import datetime, timedelta


def render_gantt_panel(options: list, eta: datetime = None):
    """
    Render a Gantt-like schedule visualization for berth recommendations.

    Args:
        options: List of BerthOption objects (must have berth_code, expected_wait_hours,
                 expected_service_hours, rank)
        eta: Vessel ETA datetime. If None, uses current time.
    """
    if not options:
        return

    if eta is None:
        eta = datetime.now()

    max_end_h = max(
        (opt.expected_wait_hours + opt.expected_service_hours) for opt in options
    )
    total_span_h = max(max_end_h, 24)

    bars_html = ""
    for i, opt in enumerate(options):
        rank_class = f"rank{min(opt.rank, 3)}"
        berth_start = eta + timedelta(hours=opt.expected_wait_hours)

        wait_pct = min((opt.expected_wait_hours / total_span_h) * 100, 80) if total_span_h > 0 else 0
        svc_pct = min((opt.expected_service_hours / total_span_h) * 100, 80) if total_span_h > 0 else 0

        wait_label = f"{opt.expected_wait_hours:.1f}h wait"
        svc_label = f"{opt.expected_service_hours:.0f}h service"
        berth_time = berth_start.strftime("%H:%M")

        wait_bar = (
            f'<div style="width:{wait_pct}%;min-width:40px;height:22px;'
            f'background:var(--bg-muted);border-radius:4px 0 0 4px;'
            f'display:flex;align-items:center;padding:0 6px;'
            f'font-size:10px;color:var(--text3) !important;">'
            f'{wait_label}</div>'
        )
        svc_bar = (
            f'<div class="gantt-bar {rank_class}" '
            f'style="width:{svc_pct}%;min-width:60px;">'
            f'{svc_label} · starts {berth_time}</div>'
        )

        bars_html += (
            f'<div class="gantt-timeline">'
            f'<div class="gantt-label">#{opt.rank} {opt.berth_name}</div>'
            f'<div style="flex:1;display:flex;align-items:center;gap:2px;">'
            f'{wait_bar}{svc_bar}'
            f'</div></div>'
        )

    # Timeline axis
    axis_parts = []
    step = max(int(total_span_h // 6), 1)
    for h in range(0, int(total_span_h) + 1, step):
        t = eta + timedelta(hours=h)
        axis_parts.append(
            f'<span style="font-size:10px;color:var(--text3) !important;">{t.strftime("%H:%M")}</span>'
        )
    axis_html = (
        f'<div style="display:flex;justify-content:space-between;padding-left:88px;margin-top:8px;">'
        f'{"".join(axis_parts)}'
        f'</div>'
    )

    html = (
        f'<div class="gantt-panel fade-in">'
        f'<div style="font-size:14px;font-weight:700;margin-bottom:12px;color:var(--text) !important;">'
        f'📅 Estimated Schedule</div>'
        f'{bars_html}'
        f'{axis_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
