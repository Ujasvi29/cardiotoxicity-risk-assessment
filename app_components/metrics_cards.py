"""Metric card UI components for scientific dashboard."""

import streamlit as st


def render_metric_card(label: str, value: str, subtext: str = ""):
    """Render a clean, high-contrast metric card."""
    st.markdown(
        f"""
        <div style="background: #1e293b; border: 1px solid #334155; border-radius: 8px; 
                    padding: 14px 18px; box-shadow: 0 2px 6px rgba(0,0,0,0.12); margin-bottom: 10px;">
            <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">
                {label}
            </div>
            <div style="color: #f8fafc; font-size: 1.6rem; font-weight: 700; margin: 4px 0;">
                {value}
            </div>
            <div style="color: #64748b; font-size: 0.78rem; line-height: 1.3;">
                {subtext}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
