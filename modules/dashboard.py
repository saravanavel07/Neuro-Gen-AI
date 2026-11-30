"""Intelligence Dashboard displaying real database-backed metrics and charts."""

from __future__ import annotations

import json
from collections import Counter

import pandas as pd
import streamlit as st

from config.settings import get_settings
from config.theme import render_metric_card, render_page_header
from core.hybrid_engine import HybridEngine
from core.neural_engine import NeuralEngine
from core.rule_manager import RuleManager
from database.db import get_db
from visualizations.neural_visualization import (
    build_comparison_chart,
    build_distribution_chart,
    build_loss_curve_chart,
)


def _run_quick_baseline_bootstrap() -> None:
    """Train an initial real PyTorch model on sample_data.csv and record a real baseline experiment."""
    settings = get_settings()
    db = get_db()
    sample_path = settings.datasets_dir / "sample_data.csv"
    df = pd.read_csv(sample_path)
    feature_cols = [c for c in df.columns if c not in {"transaction_id", "risk_level"}]

    neural = NeuralEngine()
    res = neural.train(
        df=df,
        target_column="risk_level",
        feature_columns=feature_cols,
        algorithm="PyTorch TabularMLP",
        model_name="neurogen_baseline_mlp",
        epochs=28,
        learning_rate=0.004,
    )
    db.save_model_record(
        name=res.model_name,
        algorithm=res.algorithm,
        dataset_name="sample_data.csv",
        target_column=res.target_column,
        feature_columns=res.feature_columns,
        artifact_path=res.artifact_path,
        accuracy=res.accuracy,
        precision_score=res.precision,
        recall_score=res.recall,
        f1_score=res.f1,
        roc_auc=res.roc_auc,
        training_time_sec=res.training_time_sec,
        inference_time_ms=res.inference_time_ms,
        loss_history=res.loss_history,
        confusion_matrix=res.confusion_matrix,
        class_labels=res.class_labels,
    )

    hybrid = HybridEngine(neural_engine=neural, db=db)
    rules = RuleManager(db).load_rules(enabled_only=True)
    eval_summary = hybrid.evaluate_dataset_hybrid(
        df=df,
        model_bundle=res.bundle,
        target_column="risk_level",
        rules=rules,
        policy="confidence_weighted",
    )
    exp_id = db.create_experiment(
        name="Sample Baseline: TabularMLP + Guardrails",
        experiment_type="hybrid_benchmark",
        dataset_name="sample_data.csv",
        model_name=res.model_name,
        decision_policy="confidence_weighted",
        neural_accuracy=eval_summary["neural_accuracy"],
        hybrid_accuracy=eval_summary["hybrid_accuracy"],
        symbolic_rule_count=len(rules),
        status="completed",
        is_sample=True,
        metrics=eval_summary,
        notes="Sample demonstration executed locally on sample_data.csv.",
    )
    # Persist 5 sample hybrid predictions for immediate audit trail inspection
    for row in df.head(5)[feature_cols].to_dict(orient="records"):
        hybrid.analyze_record(
            input_data=row,
            model_bundle=res.bundle,
            rules=rules,
            policy="confidence_weighted",
            persist=True,
            experiment_id=exp_id,
        )


def render_dashboard_page() -> None:
    render_page_header(
        "TELEMETRY & OBSERVABILITY",
        "Intelligence Dashboard",
        "Live metrics aggregated strictly from SQLite models, symbolic rule evaluations, and hybrid experiments.",
    )

    db = get_db()
    summary = db.get_dashboard_summary()
    models = db.list_models()
    experiments = db.list_experiments(limit=50)
    predictions = db.list_predictions(limit=200)
    datasets = db.list_datasets()
    rules = db.list_rules()

    if summary["active_models"] == 0:
        st.info(
            "No neural models have been trained yet. All metrics below reflect live SQLite records (currently 0). "
            "You can train a real PyTorch baseline on sample_data.csv in one click or head to the Neural Engine."
        )
        if st.button("Run Initial Sample Demonstration (Trains Real PyTorch MLP)", type="primary"):
            with st.spinner("Training PyTorch TabularMLP & running Neuro-Symbolic evaluation..."):
                _run_quick_baseline_bootstrap()
            st.success("Baseline model and sample demonstration records created.")
            st.rerun()

    # KPI Row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_metric_card("Total Experiments", summary["total_experiments"], "Stored in SQLite")
    with k2:
        acc_str = f"{summary['best_neural_accuracy']:.1%}" if summary["best_neural_accuracy"] is not None else "N/A"
        render_metric_card("Best Neural Acc", acc_str, "Validated test split")
    with k3:
        sym_execs = len(predictions)
        render_metric_card("Symbolic Execs", sym_execs, f"{summary['active_rules']} active rules")
    with k4:
        render_metric_card("Hybrid Decisions", summary["hybrid_decisions"], "Audited traces")
    with k5:
        render_metric_card("Active Models", summary["active_models"], "Saved in registry")
    with k6:
        render_metric_card("Datasets", summary["available_datasets"], "Ready for training")

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Charts Row 1
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        if models:
            selected_model = models[0]
            loss_hist = json.loads(selected_model["loss_history_json"] or "[]")
            if loss_hist:
                fig_loss = build_loss_curve_chart(
                    loss_hist,
                    title=f"Training Loss — {selected_model['name']}",
                )
                st.plotly_chart(fig_loss, use_container_width=True)
            else:
                st.markdown(
                    "<div class='ng-card'><h4>Training Loss</h4><p class='ng-muted'>Selected tree/linear model does not emit epoch loss curves. Train PyTorch TabularMLP to inspect epoch curves.</p></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div class='ng-card'><h4>Neural Training Loss</h4><p class='ng-muted'>No trained models recorded yet.</p></div>",
                unsafe_allow_html=True,
            )

    with c2:
        if experiments:
            st.plotly_chart(
                build_comparison_chart(experiments[:8], title="Neural vs Hybrid Experiment Accuracy"),
                use_container_width=True,
            )
        else:
            st.markdown(
                "<div class='ng-card'><h4>Hybrid Decision Comparison</h4><p class='ng-muted'>Run an experiment in the Experiment Laboratory to compare Neural vs Hybrid accuracy.</p></div>",
                unsafe_allow_html=True,
            )

    # Charts Row 2
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        if predictions:
            dist_counts = Counter(p["hybrid_prediction"] for p in predictions)
            st.plotly_chart(
                build_distribution_chart(dict(dist_counts), title="Hybrid Decision Distribution"),
                use_container_width=True,
            )
        else:
            st.markdown(
                "<div class='ng-card'><h4>Prediction Distribution</h4><p class='ng-muted'>No hybrid predictions recorded yet.</p></div>",
                unsafe_allow_html=True,
            )

    with c4:
        if predictions:
            policy_counts = Counter(p["decision_policy"] for p in predictions)
            st.plotly_chart(
                build_distribution_chart(dict(policy_counts), title="Reasoning Executions by Policy"),
                use_container_width=True,
            )
        else:
            st.markdown(
                "<div class='ng-card'><h4>Reasoning Activity</h4><p class='ng-muted'>Execute inferences in Symbolic or Hybrid Engine to populate reasoning telemetry.</p></div>",
                unsafe_allow_html=True,
            )

    # Recent Experiment & Model Tables
    t1, t2 = st.tabs(["Recent Experiments", "Registered Models & Datasets"])
    with t1:
        if experiments:
            exp_df = pd.DataFrame(experiments)[
                [
                    "id",
                    "name",
                    "experiment_type",
                    "dataset_name",
                    "model_name",
                    "decision_policy",
                    "neural_accuracy",
                    "hybrid_accuracy",
                    "is_sample",
                    "created_at",
                ]
            ]
            st.dataframe(exp_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No experiments stored yet.")

    with t2:
        col_m, col_d = st.columns(2)
        with col_m:
            st.markdown("**Trained Models**")
            if models:
                st.dataframe(
                    pd.DataFrame(models)[["name", "algorithm", "accuracy", "f1_score", "inference_time_ms"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No models registered.")
        with col_d:
            st.markdown("**Datasets**")
            if datasets:
                st.dataframe(
                    pd.DataFrame(datasets)[["name", "row_count", "column_count", "missing_values_count"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.caption("No datasets registered.")
