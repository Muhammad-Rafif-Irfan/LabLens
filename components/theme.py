"""Shared visual theme for the LabLens financial workspace."""
import streamlit as st


def apply_theme() -> None:
    st.markdown("""
    <style>
      :root { --ink:#172033; --muted:#718096; --blue:#315ee8; --line:#e8edf4; }
      .stApp { background:#f7f9fc; color:var(--ink); }
      [data-testid="stHeader"] { background:rgba(247,249,252,.92); }
      [data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
      [data-testid="stSidebar"] .block-container { padding-top:1.4rem; }
      .block-container { max-width:1320px; padding-top:2.2rem; padding-bottom:3rem; }
      h1,h2,h3 { letter-spacing:-.035em; color:#172033; }
      h1 { font-weight:720; }
      [data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:17px 19px; box-shadow:0 2px 8px rgba(25,42,70,.025); }
      [data-testid="stMetricLabel"] { color:#718096; }
      [data-testid="stTabs"] button { font-weight:600; }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; background:#fff; }
      div.stButton > button, div.stDownloadButton > button { border-radius:10px; min-height:2.65rem; font-weight:650; padding-left:1.1rem; padding-right:1.1rem; }
      div.stButton > button[kind="primary"] { background:#315ee8; border-color:#315ee8; }
      div[data-testid="stAlert"] { border-radius:12px; }
      .ll-eyebrow { color:#315ee8; font-size:.72rem; font-weight:800; letter-spacing:.14em; margin-bottom:.65rem; }
      .ll-subtitle { color:#718096; font-size:1.02rem; margin-top:-.6rem; margin-bottom:1.2rem; }
      .ll-hero { font-size:clamp(3.2rem,6vw,5.6rem); line-height:1.02; font-weight:760; letter-spacing:-.075em; color:#172033; margin:.5rem 0 1.3rem; }
      .ll-hero span { color:#315ee8; }
      .ll-hero-copy { color:#64748b; font-size:1.12rem; line-height:1.75; max-width:560px; margin-bottom:1.7rem; }
      .ll-preview { background:linear-gradient(145deg,#fff,#f2f6ff); border:1px solid #e5eaf3; border-radius:22px; padding:1.6rem; box-shadow:0 24px 65px rgba(32,55,100,.10); }
      .ll-preview-top { display:flex; align-items:center; gap:.55rem; color:#7b8798; font-size:.65rem; font-weight:800; letter-spacing:.1em; }
      .ll-dot { width:8px;height:8px;border-radius:50%;background:#315ee8;display:inline-block; }
      .ll-live { margin-left:auto; background:#eaf1ff;color:#315ee8;padding:.25rem .5rem;border-radius:5px; }
      .ll-preview-title { font-size:1.35rem;font-weight:700;letter-spacing:-.04em;margin:1.5rem 0; }
      .ll-preview-metrics { display:grid;grid-template-columns:1fr 1fr;gap:12px; }
      .ll-preview-metrics div { background:#fff;border:1px solid #e8edf4;border-radius:12px;padding:1rem; }
      .ll-preview-metrics small,.ll-preview-metrics em { display:block;color:#8490a2;font-size:.7rem;font-style:normal; }
      .ll-preview-metrics b { display:block;font-size:1.6rem;letter-spacing:-.04em;margin:.35rem 0;color:#172033; }
      .ll-chart-bars { height:135px;display:flex;align-items:end;gap:10px;border-bottom:1px solid #e8edf4;padding:12px 8px 0; }
      .ll-chart-bars i { flex:1;background:linear-gradient(180deg,#7fa0ff,#315ee8);border-radius:5px 5px 0 0;opacity:.9; }
      .ll-chart-labels { display:flex;justify-content:space-between;color:#98a2b3;font-size:.65rem;padding:7px 5px; }
      .ll-preview-alert { display:flex;align-items:center;gap:12px;background:#fff;border:1px solid #e8edf4;border-radius:12px;padding:13px;margin-top:1rem; }
      .ll-preview-alert>span { color:#d68b23;font-size:1.2rem; }
      .ll-preview-alert div { flex:1; }
      .ll-preview-alert b,.ll-preview-alert small { display:block; }
      .ll-preview-alert b { font-size:.78rem; }
      .ll-preview-alert small { color:#8490a2;font-size:.67rem;margin-top:3px; }
      .ll-preview-alert strong { color:#315ee8;font-size:.7rem; }
      .ll-section-head { text-align:center;margin:5rem auto 2rem;max-width:650px; }
      .ll-section-head h2,.ll-method h2 { font-size:2.25rem;letter-spacing:-.055em; }
      .ll-section-head p { color:#718096;line-height:1.6; }
      .ll-feature { height:100%;background:#fff;border:1px solid #e8edf4;border-radius:16px;padding:1.5rem; }
      .ll-feature-icon { width:40px;height:40px;display:grid;place-items:center;background:#edf2ff;color:#315ee8;border-radius:12px;font-size:1.3rem; }
      .ll-feature h3 { font-size:1.12rem;margin:1.1rem 0 .5rem; }
      .ll-feature p { color:#718096;font-size:.9rem;line-height:1.65; }
      .ll-method { display:flex;justify-content:space-between;align-items:center;gap:2rem;background:#fff;border:1px solid #e8edf4;border-radius:18px;padding:2rem;margin-top:4rem; }
      .ll-steps { display:grid;gap:1rem;color:#526078;font-size:.9rem; }
      .ll-steps b { color:#315ee8;margin-right:1rem; }
      @media(max-width:760px) { .ll-method{display:block}.ll-steps{margin-top:1.5rem}.ll-hero{font-size:3.4rem} }
    </style>
    """, unsafe_allow_html=True)
