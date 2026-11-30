"""Main Streamlit application entrypoint for neuro.gen — Neuro-Symbolic Intelligence Platform."""

from __future__ import annotations

import streamlit as st

from config.settings import configure_logging, get_settings
from config.theme import inject_global_theme
from database.db import get_db
from modules.api_playground import render_api_playground_page
from modules.dashboard import render_dashboard_page
from modules.datasets import render_datasets_page
from modules.evaluation import render_evaluation_page
from modules.experiments import render_experiments_page
from modules.explanations import render_explanations_page
from modules.home import render_home_page
from modules.hybrid import render_hybrid_page
from modules.knowledge_graph import render_knowledge_graph_page
from modules.neural import render_neural_page
from modules.settings_page import render_settings_page
from modules.symbolic import render_symbolic_page
from visualizations.dna_animation import render_dna_helix
from visualizations.particle_system import inject_particle_background

PAGES = [
    "Home / Overview",
    "Intelligence Dashboard",
    "Neural Engine",
    "Symbolic Reasoning Engine",
    "Hybrid Intelligence Engine",
    "Knowledge Graph",
    "Decision Explanation",
    "Experiment Laboratory",
    "Dataset Management",
    "Model Evaluation",
    "API Playground",
    "System Settings",
]


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    favicon_path = settings.assets_dir / "favicon.svg"
    st.set_page_config(
        page_title="neuro.gen — Neuro-Symbolic Intelligence Platform",
        page_icon=str(favicon_path) if favicon_path.exists() else None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Initialize database schema & seed baseline records once
    get_db()

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = PAGES[0]
    if "reduced_motion" not in st.session_state:
        st.session_state["reduced_motion"] = False
    if "particles_enabled" not in st.session_state:
        st.session_state["particles_enabled"] = True

    reduced_motion = bool(st.session_state["reduced_motion"])
    particles_enabled = bool(st.session_state["particles_enabled"])

    inject_global_theme(reduced_motion=reduced_motion)
    inject_particle_background(enabled=particles_enabled, reduced_motion=reduced_motion)

    # Sidebar Branding & Navigation
    with st.sidebar:
        render_dna_helix(height=105, compact=True, reduced_motion=reduced_motion)
        st.markdown(
            """
            <div style="text-align:center;margin-bottom:0.85rem;">
              <div style="font-size:1.25rem;font-weight:600;letter-spacing:-0.02em;color:#FFFFFF;">
                neuro<span style="color:#38A66A;">.gen</span>
              </div>
              <div style="font-size:0.73rem;color:#A5B0A9;letter-spacing:0.04em;">
                NEURO-SYMBOLIC PLATFORM
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        current_idx = PAGES.index(st.session_state["active_page"]) if st.session_state["active_page"] in PAGES else 0
        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            index=current_idx,
            label_visibility="collapsed",
        )
        if selected_page != st.session_state["active_page"]:
            st.session_state["active_page"] = selected_page
            st.rerun()

        st.markdown("---")
        st.caption(f"v{settings.version} · Python + PyTorch + SymPy + SQLite")

    # Page Routing
    page = st.session_state["active_page"]
    if page == "Home / Overview":
        render_home_page()
    elif page == "Intelligence Dashboard":
        render_dashboard_page()
    elif page == "Neural Engine":
        render_neural_page()
    elif page == "Symbolic Reasoning Engine":
        render_symbolic_page()
    elif page == "Hybrid Intelligence Engine":
        render_hybrid_page()
    elif page == "Knowledge Graph":
        render_knowledge_graph_page()
    elif page == "Decision Explanation":
        render_explanations_page()
    elif page == "Experiment Laboratory":
        render_experiments_page()
    elif page == "Dataset Management":
        render_datasets_page()
    elif page == "Model Evaluation":
        render_evaluation_page()
    elif page == "API Playground":
        render_api_playground_page()
    elif page == "System Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
