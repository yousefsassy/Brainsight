"""BrainSight AI research workstation (M8). Launch from the repository root:

uv sync --group app
uv run --group app streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import services
import streamlit as st
import ui

st.set_page_config(
    page_title="BrainSight AI",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_theme()

PAGES = [
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("views/analysis.py", title="MRI Analysis", icon=":material/biotech:"),
    st.Page("views/compare.py", title="Architecture Comparison", icon=":material/compare:"),
    st.Page("views/results.py", title="Experimental Results", icon=":material/monitoring:"),
    st.Page("views/report.py", title="Reporting", icon=":material/description:"),
]
page = st.navigation(PAGES, position="hidden")


def sidebar() -> None:
    with st.sidebar:
        st.html(
            f'<div class="bs-brand">{ui.LOGO}<div><b>BrainSight AI</b>'
            "<small>Research workstation · M8</small></div></div>"
        )
        for p in PAGES:
            st.page_link(p)

        rows = services.runs()
        active = services.training_active()
        current = next((r for r in rows if r["status"] == "running"), None)
        n_ckpt = len(services.checkpoints())
        st.html('<div class="bs-side-label">System</div>')
        training = ui.chip("training active", "running") if active else ui.chip("idle", "ok")
        details = [
            ("Training", training),
            ("Current run", ui.esc(current["experiment"]) if current else "—"),
            ("Epoch", ui.esc(current["epochs"]) if current else "—"),
            ("Checkpoints", f"{n_ckpt} completed"),
            ("Inference", "CPU" + (" · GPU locked" if active else "")),
            ("LLM", "disabled (training)" if active else "on request"),
        ]
        st.html(
            '<table class="bs-kv">'
            + "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in details)
            + "</table>"
        )
        st.html(
            '<div class="bs-foot">Research prototype. Outputs are segmented FLAIR abnormalities on '
            "single 2-D slices, not diagnoses, and are not clinically validated.</div>"
        )


sidebar()
page.run()
