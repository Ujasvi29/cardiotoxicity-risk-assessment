"""Application header and research integrity components."""

import streamlit as st


def render_header(title: str, subtitle: str, category: str = "Research Platform"):
    """Render a clean, professional clinical dashboard header."""
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); 
                    padding: 22px 26px; border-radius: 10px; margin-bottom: 22px; 
                    border-left: 5px solid #2563eb; box-shadow: 0 4px 14px rgba(0,0,0,0.25);">
            <div style="font-size: 0.8rem; font-weight: 700; text-transform: uppercase; 
                        letter-spacing: 1.5px; color: #60a5fa; margin-bottom: 5px;">
                {category} • Cardiotoxicity Research
            </div>
            <h1 style="color: #ffffff; margin: 0 0 6px 0; font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em;">
                {title}
            </h1>
            <p style="color: #94a3b8; font-size: 0.98rem; margin: 0; line-height: 1.5;">
                {subtitle}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_integrity_banner():
    """Render the persistent medical research integrity notice."""
    st.markdown(
        """
        <div style="background-color: #2e1a05; border-left: 4px solid #d97706; 
                    padding: 12px 16px; border-radius: 6px; margin-bottom: 18px;">
            <div style="display: flex; align-items: flex-start; gap: 10px;">
                <span style="color: #f59e0b; font-size: 1.1rem; line-height: 1.2;">[Notice]</span>
                <div>
                    <strong style="color: #fef3c7; font-size: 0.9rem;">Research Data Governance Notice:</strong>
                    <p style="color: #fde68a; font-size: 0.85rem; margin: 3px 0 0 0; line-height: 1.45;">
                        The original dataset does not provide a verified image-to-clinical-record mapping. Therefore, real-data supervised multimodal training is currently restricted. 
                        Architectural workflows, attention-gated fusion, and classification mechanics are demonstrated via verified mathematical fixtures without fabricating patient pairings.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_synthetic_notice():
    """Render a prominent simulation badge for synthetic tensor demonstrations."""
    st.markdown(
        """
        <div style="background-color: #172554; border: 1px solid #3b82f6; 
                    padding: 8px 14px; border-radius: 6px; margin: 12px 0 16px 0; text-align: center;">
            <span style="color: #93c5fd; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.5px;">
                SIMULATED TECHNICAL DEMONSTRATION — NOT REAL PATIENT RESULTS
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tech_badge(text: str, color: str = "#3b82f6"):
    """Render a styled badge pill for architectural components."""
    return f"""<span style="background-color: {color}22; color: {color}; 
                            border: 1px solid {color}55; padding: 2px 8px; 
                            border-radius: 6px; font-size: 0.78rem; font-weight: 600;">{text}</span>"""
