"""Shared visual theme for the LabLens Streamlit app."""
import streamlit as st

def apply_theme() -> None:
    """Apply the LabLens light SaaS visual system."""
    st.markdown("""
    <style>
      :root { --ll-ink: #0f172a; --ll-muted: #64748b; --ll-blue: #2563eb; }
      .stApp { background: #f8fafc; color: var(--ll-ink); }
      [data-testid="stHeader"] { background: rgba(248,250,252,.88); }
      [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #e2e8f0; }
      [data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
      [data-testid="stMetric"] { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,.03); }
      [data-testid="stMetricLabel"] { color: #64748b; }
      [data-testid="stTabs"] button { font-weight: 600; }
      [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] { border-radius: 12px; overflow: hidden; }
      div.stButton > button, div.stDownloadButton > button { border-radius: 9px; font-weight: 600; min-height: 2.6rem; }
      div[data-testid="stAlert"] { border-radius: 10px; }
      h1, h2, h3 { letter-spacing: -0.025em; }
      .ll-eyebrow { color: #2563eb; font-size: .75rem; font-weight: 750; letter-spacing: .11em; text-transform: uppercase; margin-bottom: .35rem; }
      .ll-subtitle { color: #64748b; font-size: 1rem; margin-top: -.5rem; }
      .ll-panel { background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 1.1rem 1.25rem; margin: .5rem 0 1rem; }
    </style>
    """, unsafe_allow_html=True)
