"""FCA Intelligence Studio — point d'entrée Streamlit.

Lancer :  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="FCA Intelligence Studio", page_icon="⚽", layout="wide",
                   initial_sidebar_state="expanded")

from core.context import get_context  # noqa: E402
from core.ui import global_filters, inject_css  # noqa: E402

inject_css()
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")
ctx = get_context()
st.session_state["ctx"] = ctx

pages = [
    st.Page("views/overview.py", title="01 · Intelligence Overview", icon=":material/insights:", default=True),
    st.Page("views/shot_explorer.py", title="02 · Tactical Shot Explorer", icon=":material/sports_soccer:"),
    st.Page("views/xg_lab.py", title="03 · xG Prediction Lab", icon=":material/science:"),
    st.Page("views/knowledge.py", title="04 · Cognitive Knowledge Explorer", icon=":material/hub:"),
    st.Page("views/architecture.py", title="05 · Architecture & validation", icon=":material/account_tree:"),
]
nav = st.navigation(pages)
global_filters(ctx.shots, ctx.source)
nav.run()
