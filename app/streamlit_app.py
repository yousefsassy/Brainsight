"""Local BrainSight research application."""

import streamlit as st
import ui

st.set_page_config(page_title="BrainSight AI", page_icon=":material/neurology:", layout="wide")
ui.inject_theme()
pages = [
    st.Page("views/analysis.py", title="MRI Analyzer", default=True),
    st.Page("views/results.py", title="Research Results"),
]
current = st.navigation(pages, position="hidden")
with st.container(key="nav"):
    brand, links = st.columns([1, 1], vertical_alignment="center")
    brand.html('<div class="brand"><i></i> BrainSight <span>AI</span></div>')
    with links.container(horizontal=True, horizontal_alignment="right"):
        for page in pages:
            st.page_link(page, width="content")
current.run()
st.caption("Academic research prototype · Single-slice predictions only · Not for clinical use")
