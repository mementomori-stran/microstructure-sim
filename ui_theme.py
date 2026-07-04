"""Shared sober white theme for all Streamlit pages."""
from __future__ import annotations

import streamlit as st

INK = "#111111"
GRAY = "#8a8a8a"
FAINT = "#c9c9c9"
HAIRLINE = "#e5e5e5"
BAND = "rgba(17,17,17,0.06)"
GHOST = "rgba(17,17,17,0.12)"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stHeader"] {{ background: #ffffff; }}
        html, body, [class*="st-"] {{ font-family: {FONT}; }}
        [data-testid="stSidebar"] {{
            background: #ffffff;
            border-right: 1px solid {HAIRLINE};
        }}
        h1 {{ font-weight: 400; font-size: 1.5rem; letter-spacing: 0.01em; }}
        h2 {{ font-weight: 400; font-size: 1.05rem; border-bottom: 1px solid {HAIRLINE};
              padding-bottom: 0.3rem; }}
        h3, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{
            font-weight: 400; font-size: 0.95rem; color: {INK};
        }}
        [data-testid="stCaptionContainer"] {{ color: {GRAY}; }}
        .stTabs [data-baseweb="tab"] {{
            color: {GRAY}; font-size: 0.9rem; background: transparent;
        }}
        .stTabs [aria-selected="true"] {{
            color: {INK}; border-bottom: 1px solid {INK};
        }}
        .stTabs [data-baseweb="tab-highlight"] {{ background-color: {INK}; }}
        .stTabs [data-baseweb="tab-border"] {{ background-color: {HAIRLINE}; }}
        [data-testid="stCode"], .stCode, pre {{
            background: #ffffff !important;
            border: 1px solid {HAIRLINE};
            border-radius: 0;
        }}
        [data-testid="stDataFrame"] {{ border: 1px solid {HAIRLINE}; }}
        table {{ font-size: 0.85rem; }}
        thead th {{ font-weight: 400; color: {GRAY}; text-transform: lowercase; }}
        .verdict {{
            border-top: 1px solid {HAIRLINE};
            padding-top: 0.8rem; margin-top: 0.4rem;
            color: {INK}; font-size: 0.9rem;
        }}
        #MainMenu, footer {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )
