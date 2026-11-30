"""System Settings page for motion preferences, SQLite diagnostics, and environment status."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import get_settings
from config.theme import render_metric_card, render_page_header
from database.db import get_db


def render_settings_page() -> None:
    render_page_header(
        "ENVIRONMENT & ACCESSIBILITY",
        "System Settings",
        "Configure animation preferences, inspect SQLite table storage, and verify runtime configuration.",
    )

    settings = get_settings()
    db = get_db()

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Interface & Motion Preferences")
        reduced = st.toggle(
            "Reduced Motion Mode (Accessibility)",
            value=st.session_state.get("reduced_motion", False),
            help="Disables ambient particle drift, DNA oscillation, and network pulse animations.",
        )
        particles = st.toggle(
            "Ambient Micro-Particle Background",
            value=st.session_state.get("particles_enabled", True),
        )
        if reduced != st.session_state.get("reduced_motion", False) or particles != st.session_state.get("particles_enabled", True):
            st.session_state["reduced_motion"] = reduced
            st.session_state["particles_enabled"] = particles
            st.rerun()

    with c2:
        st.markdown("#### Runtime Environment")
        st.markdown(
            f"""
            <div class="ng-card">
              <div class="ng-muted">Environment: <span class="ng-mono" style="color:#FFFFFF;">{settings.environment}</span></div>
              <div class="ng-muted">SQLite Path: <span class="ng-mono" style="color:#8DB99B;">{settings.db_path.name}</span></div>
              <div class="ng-muted">API Target: <span class="ng-mono" style="color:#FFFFFF;">{settings.api_base_url}</span></div>
              <div class="ng-muted">Models Directory: <span class="ng-mono" style="color:#FFFFFF;">{settings.saved_models_dir.name}/</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### SQLite Table Diagnostics")
    tables = [
        "users",
        "datasets",
        "models",
        "symbolic_rules",
        "knowledge_graph_entities",
        "knowledge_graph_relationships",
        "experiments",
        "predictions",
        "decision_explanations",
        "api_keys",
    ]
    counts: list[dict[str, object]] = []
    with db.connection() as conn:
        for tbl in tables:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            counts.append({"table_name": tbl, "row_count": int(cnt)})

    st.dataframe(pd.DataFrame(counts), use_container_width=True, hide_index=True)

    summary = db.get_dashboard_summary()
    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card("Total Tables", len(tables), "SQLite WAL mode")
    with m2:
        render_metric_card("Active Rules", summary["active_rules"])
    with m3:
        render_metric_card("Persisted Predictions", summary["hybrid_decisions"])
