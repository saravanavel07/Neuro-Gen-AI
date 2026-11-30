"""Home / Overview landing page for neuro.gen."""

from __future__ import annotations

import streamlit as st

from database.db import get_db
from visualizations.dna_animation import render_dna_helix
from visualizations.neural_visualization import render_neuro_symbolic_network_svg


def render_home_page() -> None:
    """Render the scientific landing page for neuro.gen."""
    reduced_motion = st.session_state.get("reduced_motion", False)
    db = get_db()
    summary = db.get_dashboard_summary()

    # Hero Section
    col_left, col_right = st.columns([1.45, 1.0], gap="large")

    with col_left:
        st.markdown(
            """
            <div style="padding-top:0.6rem;">
              <div class="ng-page-kicker">NEURO-SYMBOLIC INTELLIGENCE PLATFORM &middot; PYTHON NATIVE</div>
              <h1 style="font-size:2.05rem;line-height:1.22;font-weight:500;color:#FFFFFF;margin:0.35rem 0 0.75rem 0;">
                Where Neural Intelligence Meets Symbolic Reasoning.
              </h1>
              <p style="font-size:0.98rem;color:#A5B0A9;max-width:600px;margin-bottom:1.15rem;">
                An integrated intelligence environment combining learned representations,
                structured knowledge and logical inference.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        btn_c1, btn_c2, _ = st.columns([1.15, 1.25, 1.2])
        with btn_c1:
            if st.button("Launch Workspace", type="primary", use_container_width=True):
                st.session_state["active_page"] = "Intelligence Dashboard"
                st.rerun()
        with btn_c2:
            if st.button("Explore Architecture", type="secondary", use_container_width=True):
                st.session_state["show_architecture_detail"] = not st.session_state.get(
                    "show_architecture_detail", False
                )

        st.markdown(
            f"""
            <div style="display:flex;gap:1.5rem;margin-top:1.15rem;padding-top:0.85rem;border-top:1px solid #26362D;">
              <div>
                <div class="ng-muted" style="font-size:0.74rem;">REGISTERED MODELS</div>
                <div class="ng-mono" style="font-size:1.05rem;color:#FFFFFF;">{summary['active_models']}</div>
              </div>
              <div>
                <div class="ng-muted" style="font-size:0.74rem;">ACTIVE LOGIC RULES</div>
                <div class="ng-mono" style="font-size:1.05rem;color:#8DB99B;">{summary['active_rules']}</div>
              </div>
              <div>
                <div class="ng-muted" style="font-size:0.74rem;">HYBRID DECISIONS</div>
                <div class="ng-mono" style="font-size:1.05rem;color:#38A66A;">{summary['hybrid_decisions']}</div>
              </div>
              <div>
                <div class="ng-muted" style="font-size:0.74rem;">DATASETS</div>
                <div class="ng-mono" style="font-size:1.05rem;color:#FFFFFF;">{summary['available_datasets']}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div class="ng-card" style="text-align:center;padding:1rem;">
              <div class="ng-card-header">
                <span class="ng-card-title">neuro.gen Helix Core</span>
                <span class="ng-tag ng-tag-accent">DUAL-STRAND</span>
              </div>
            """,
            unsafe_allow_html=True,
        )
        render_dna_helix(height=230, compact=False, reduced_motion=reduced_motion)
        st.markdown(
            """
              <div class="ng-muted" style="font-size:0.78rem;margin-top:0.35rem;">
                Strand A: Neural Pattern Recognition &nbsp;&bull;&nbsp; Strand B: Symbolic Axioms
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Live Neural-Symbolic Topology Visualization
    render_neuro_symbolic_network_svg(height=295, reduced_motion=reduced_motion)

    # Optional expanded architecture walkthrough triggered by "Explore Architecture"
    if st.session_state.get("show_architecture_detail", False):
        st.markdown(
            """
            <div class="ng-card">
              <div class="ng-card-header">
                <span class="ng-card-title">Neuro-Symbolic Execution Architecture</span>
                <span class="ng-tag">6-STAGE PIPELINE</span>
              </div>
              <div class="ng-pipeline">
                <span class="ng-stage active">1. Input Data</span><span class="ng-arrow">&rarr;</span>
                <span class="ng-stage active">2. Preprocessing</span><span class="ng-arrow">&rarr;</span>
                <span class="ng-stage active">3. Neural Prediction</span><span class="ng-arrow">&rarr;</span>
                <span class="ng-stage active">4. Symbolic Rule Evaluation</span><span class="ng-arrow">&rarr;</span>
                <span class="ng-stage active">5. Conflict Resolution</span><span class="ng-arrow">&rarr;</span>
                <span class="ng-stage active">6. Explainable Decision</span>
              </div>
              <p class="ng-muted" style="margin:0;">
                Every inference passes through deterministic imputation and scaling, PyTorch or Scikit-learn probability estimation,
                prioritized forward-chaining rule evaluation (with SymPy-verified boolean expressions), explicit conflict resolution,
                and SQLite audit logging.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        arch_c1, arch_c2 = st.columns(2)
        with arch_c1:
            if st.button("Open Hybrid Intelligence Engine", use_container_width=True):
                st.session_state["active_page"] = "Hybrid Intelligence Engine"
                st.rerun()
        with arch_c2:
            if st.button("Open Neural Engine", use_container_width=True):
                st.session_state["active_page"] = "Neural Engine"
                st.rerun()

    # Three Technology Pillars
    st.markdown("### Core Scientific Pillars")
    p1, p2, p3 = st.columns(3, gap="medium")

    with p1:
        st.markdown(
            """
            <div class="ng-card" style="height:100%;">
              <div class="ng-card-header">
                <span class="ng-card-title">01. Neural Representation</span>
                <span class="ng-tag">PYTORCH + SKLEARN</span>
              </div>
              <p class="ng-muted">
                Trains multi-layer tabular neural networks and gradient-boosted ensembles on real CSV datasets with automated
                imputation, scaling, ROC-AUC scoring, and confusion matrices.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p2:
        st.markdown(
            """
            <div class="ng-card" style="height:100%;">
              <div class="ng-card-header">
                <span class="ng-card-title">02. Symbolic Inference</span>
                <span class="ng-tag">LOGIC + SYMPY</span>
              </div>
              <p class="ng-muted">
                Executes prioritized IF-THEN rules, AND/OR clauses, multi-step forward chaining, conflict detection,
                and structured Knowledge Graph traversals with verifiable traces.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p3:
        st.markdown(
            """
            <div class="ng-card" style="height:100%;">
              <div class="ng-card-header">
                <span class="ng-card-title">03. Hybrid Arbitration</span>
                <span class="ng-tag ng-tag-accent">EXPLAINABLE AI</span>
              </div>
              <p class="ng-muted">
                Reconciles statistical neural confidence against domain guardrails using configurable decision policies,
                producing auditable explanations persisted in SQLite.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
