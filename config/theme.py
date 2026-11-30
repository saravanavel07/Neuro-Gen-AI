"""Scientific dark theme, color system, typography, and CSS injections for neuro.gen."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

PALETTE: dict[str, str] = {
    "primary_green": "#123D2B",
    "accent_green": "#38A66A",
    "light_green": "#8DB99B",
    "deep_black": "#0B0F0D",
    "surface_black": "#121815",
    "elevated_black": "#17201B",
    "white": "#FFFFFF",
    "muted_text": "#A5B0A9",
    "border": "#26362D",
    "warning": "#D4A74F",
    "danger": "#D96B6B",
}


def get_theme_css(reduced_motion: bool = False) -> str:
    """Return the complete CSS stylesheet for neuro.gen."""
    motion_rule = (
        """
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }
        """
        if reduced_motion
        else ""
    )

    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {{
        --ng-primary-green: {PALETTE['primary_green']};
        --ng-accent-green: {PALETTE['accent_green']};
        --ng-light-green: {PALETTE['light_green']};
        --ng-deep-black: {PALETTE['deep_black']};
        --ng-surface-black: {PALETTE['surface_black']};
        --ng-elevated-black: {PALETTE['elevated_black']};
        --ng-white: {PALETTE['white']};
        --ng-muted-text: {PALETTE['muted_text']};
        --ng-border: {PALETTE['border']};
    }}

    html, body, [class*="css"], .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: var(--ng-white);
        background-color: var(--ng-deep-black);
        font-size: 14px;
        line-height: 1.55;
    }}

    .stApp {{
        background-color: #0B0F0D;
        background-image:
            radial-gradient(circle at 18% 12%, rgba(18, 61, 43, 0.34) 0%, transparent 45%),
            radial-gradient(circle at 82% 80%, rgba(56, 166, 106, 0.08) 0%, transparent 42%),
            linear-gradient(to right, rgba(38, 54, 45, 0.22) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(38, 54, 45, 0.22) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
        background-attachment: fixed;
    }}

    /* Keep Streamlit top header subtle and aligned with dark background */
    header[data-testid="stHeader"] {{
        background: rgba(11, 15, 13, 0.78);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(38, 54, 45, 0.55);
    }}

    /* Sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: #0E1411;
        border-right: 1px solid #26362D;
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.25rem;
        padding-bottom: 1.5rem;
    }}

    /* Typography discipline: normal readable sizes, minimal bolding */
    h1, h2, h3, h4 {{
        font-family: 'Inter', sans-serif;
        color: #FFFFFF;
        letter-spacing: -0.015em;
        font-weight: 500;
    }}
    h1 {{ font-size: 1.65rem; line-height: 1.25; margin-bottom: 0.4rem; }}
    h2 {{ font-size: 1.25rem; line-height: 1.3; margin-bottom: 0.35rem; }}
    h3 {{ font-size: 1.05rem; line-height: 1.35; margin-bottom: 0.25rem; }}
    p, li, label {{
        color: #E6ECE8;
        font-weight: 400;
    }}
    .ng-muted {{
        color: #A5B0A9;
        font-size: 0.875rem;
    }}
    .ng-mono {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
    }}

    /* Scientific surface cards */
    .ng-card {{
        background: linear-gradient(180deg, rgba(18, 24, 21, 0.96) 0%, rgba(14, 19, 16, 0.98) 100%);
        border: 1px solid #26362D;
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.9rem;
        transition: border-color 0.22s ease, transform 0.22s ease, background 0.22s ease;
    }}
    .ng-card:hover {{
        border-color: #38A66A;
        transform: translateY(-1px);
    }}
    .ng-card-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.55rem;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid rgba(38, 54, 45, 0.65);
    }}
    .ng-card-title {{
        font-size: 0.95rem;
        font-weight: 500;
        color: #FFFFFF;
        margin: 0;
    }}
    .ng-tag {{
        display: inline-block;
        padding: 0.14rem 0.52rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
        background: rgba(18, 61, 43, 0.65);
        border: 1px solid #26362D;
        color: #8DB99B;
        letter-spacing: 0.03em;
    }}
    .ng-tag-accent {{
        background: rgba(56, 166, 106, 0.16);
        border-color: #38A66A;
        color: #8DB99B;
    }}
    .ng-tag-warn {{
        background: rgba(212, 167, 79, 0.14);
        border-color: rgba(212, 167, 79, 0.55);
        color: #E7C983;
    }}
    .ng-tag-danger {{
        background: rgba(217, 107, 107, 0.14);
        border-color: rgba(217, 107, 107, 0.55);
        color: #F09C9C;
    }}

    /* Metric card */
    .ng-metric {{
        background: #121815;
        border: 1px solid #26362D;
        border-radius: 9px;
        padding: 0.95rem 1.05rem;
        transition: border-color 0.2s ease;
    }}
    .ng-metric:hover {{
        border-color: #38A66A;
    }}
    .ng-metric-label {{
        font-size: 0.78rem;
        color: #A5B0A9;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.3rem;
    }}
    .ng-metric-value {{
        font-size: 1.45rem;
        font-weight: 500;
        color: #FFFFFF;
        font-family: 'JetBrains Mono', monospace;
        line-height: 1.2;
    }}
    .ng-metric-sub {{
        font-size: 0.76rem;
        color: #8DB99B;
        margin-top: 0.28rem;
    }}

    /* Page header banner */
    .ng-page-header {{
        border-bottom: 1px solid #26362D;
        padding-bottom: 0.85rem;
        margin-bottom: 1.25rem;
        animation: ngFadeSlideIn 0.35s ease-out;
    }}
    .ng-page-kicker {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        color: #38A66A;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.2rem;
    }}
    .ng-page-title {{
        font-size: 1.5rem;
        font-weight: 500;
        color: #FFFFFF;
        margin: 0 0 0.25rem 0;
    }}
    .ng-page-desc {{
        font-size: 0.9rem;
        color: #A5B0A9;
        margin: 0;
    }}

    /* Pipeline stage indicator */
    .ng-pipeline {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.4rem;
        padding: 0.75rem 0.95rem;
        background: #121815;
        border: 1px solid #26362D;
        border-radius: 9px;
        margin-bottom: 1rem;
    }}
    .ng-stage {{
        padding: 0.32rem 0.65rem;
        border-radius: 5px;
        background: #0B0F0D;
        border: 1px solid #26362D;
        font-size: 0.78rem;
        color: #A5B0A9;
        font-family: 'JetBrains Mono', monospace;
    }}
    .ng-stage.active {{
        background: rgba(18, 61, 43, 0.75);
        border-color: #38A66A;
        color: #FFFFFF;
    }}
    .ng-arrow {{
        color: #38A66A;
        font-size: 0.85rem;
    }}

    /* Animated experiment processing bar */
    .ng-pulse-line {{
        height: 2px;
        width: 100%;
        background: linear-gradient(90deg, transparent 0%, #123D2B 25%, #38A66A 50%, #8DB99B 65%, transparent 100%);
        background-size: 200% 100%;
        animation: ngSweep 3.6s linear infinite;
        border-radius: 2px;
        margin: 0.5rem 0;
    }}

    /* Buttons */
    .stButton > button {{
        background-color: #123D2B;
        color: #FFFFFF;
        border: 1px solid #38A66A;
        border-radius: 6px;
        font-size: 0.86rem;
        font-weight: 500;
        padding: 0.45rem 1rem;
        transition: background-color 0.18s ease, border-color 0.18s ease, transform 0.15s ease;
    }}
    .stButton > button:hover {{
        background-color: #19533B;
        border-color: #8DB99B;
        color: #FFFFFF;
    }}
    .stButton > button[kind="secondary"] {{
        background-color: #121815;
        border-color: #26362D;
        color: #E6ECE8;
    }}
    .stButton > button[kind="secondary"]:hover {{
        border-color: #38A66A;
        background-color: #17201B;
    }}

    /* Inputs & selectboxes */
    .stTextInput input, .stNumberInput input, .stTextArea textarea,
    div[data-baseweb="select"] > div {{
        background-color: #121815 !important;
        border-color: #26362D !important;
        color: #FFFFFF !important;
        border-radius: 6px !important;
    }}
    .stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus {{
        border-color: #38A66A !important;
        box-shadow: 0 0 0 1px rgba(56, 166, 106, 0.35) !important;
    }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.4rem;
        border-bottom: 1px solid #26362D;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: transparent;
        color: #A5B0A9;
        border-radius: 6px 6px 0 0;
        padding: 0.45rem 0.9rem;
        font-size: 0.85rem;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: #121815 !important;
        color: #FFFFFF !important;
        border: 1px solid #26362D !important;
        border-bottom: 2px solid #38A66A !important;
    }}

    /* Dataframes */
    div[data-testid="stDataFrame"] {{
        border: 1px solid #26362D;
        border-radius: 8px;
        overflow: hidden;
    }}

    @keyframes ngFadeSlideIn {{
        from {{ opacity: 0; transform: translateY(6px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes ngSweep {{
        0% {{ background-position: 200% 0; }}
        100% {{ background-position: -200% 0; }}
    }}

    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }}
    }}
    {motion_rule}
    </style>
    """


def inject_global_theme(reduced_motion: bool = False) -> None:
    """Inject global CSS styling into the active Streamlit page."""
    st.markdown(get_theme_css(reduced_motion=reduced_motion), unsafe_allow_html=True)


def render_page_header(kicker: str, title: str, description: str) -> None:
    """Render a consistent, restrained scientific page header."""
    st.markdown(
        f"""
        <div class="ng-page-header">
            <div class="ng-page-kicker">{html.escape(kicker)}</div>
            <h1 class="ng-page-title">{html.escape(title)}</h1>
            <p class="ng-page-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: Any, sublabel: str = "") -> None:
    """Render a scientific KPI card with safe HTML escaping."""
    sub_html = (
        f'<div class="ng-metric-sub">{html.escape(str(sublabel))}</div>'
        if sublabel
        else ""
    )
    st.markdown(
        f"""
        <div class="ng-metric">
            <div class="ng-metric-label">{html.escape(str(label))}</div>
            <div class="ng-metric-value">{html.escape(str(value))}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
