"""Blunder Radar - Streamlit entry point.  Run from the repo root:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Blunder Radar", page_icon=str(Path(__file__).resolve().parent / "assets" / "logo_icon.svg"), layout="wide", initial_sidebar_state="expanded")

from blunder_radar import theme  # noqa: E402
from views import about, findings, nav, replay, simulator  # noqa: E402

theme.inject_css()
theme.brand_sidebar()

nav.PAGES.update(
    findings=st.Page(findings.render, title="Key findings", icon=":material/lightbulb:", default=True),
    replay=st.Page(replay.render, title="Game replay", icon=":material/replay:", url_path="replay"),
    simulator=st.Page(simulator.render, title="Risk simulator", icon=":material/tune:", url_path="simulator"),
    about=st.Page(about.render, title="About the model", icon=":material/insights:", url_path="about"),
)
pg = st.navigation(list(nav.PAGES.values()))
pg.run()

with st.sidebar:
    st.markdown("---")
    st.caption("Blunder risk at the start of every turn, explained with SHAP.\n\n"
               "UPF · Visual Analytics · data: Lichess open database (CC0)")
