"""Model Evaluation page for metrics, confusion matrices, ROC-AUC, and Neural vs Hybrid comparison."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config.theme import render_metric_card, render_page_header
from database.db import get_db
from visualizations.neural_visualization import (
    build_comparison_chart,
    build_confusion_matrix_chart,
    build_loss_curve_chart,
)


def render_evaluation_page() -> None:
    render_page_header(
        "BENCHMARKING & DIAGNOSTICS",
        "Model Evaluation",
        "Compare precision, recall, F1, ROC-AUC, latency, confusion matrices, and Neural vs Hybrid experiment outcomes.",
    )

    db = get_db()
    models = db.list_models()
    experiments = db.list_experiments(limit=50)

    if not models:
        st.info("No trained models recorded yet. Train a model in the Neural Engine to inspect evaluation benchmarks.")
        return

    # Model Leaderboard
    st.markdown("#### Model Registry Leaderboard")
    lb_df = pd.DataFrame(models)[
        [
            "name",
            "algorithm",
            "dataset_name",
            "accuracy",
            "precision_score",
            "recall_score",
            "f1_score",
            "roc_auc",
            "training_time_sec",
            "inference_time_ms",
        ]
    ]
    st.dataframe(lb_df, use_container_width=True, hide_index=True)

    selected_model = st.selectbox("Select Model for Detailed Inspection", options=[m["name"] for m in models])
    m = db.get_model(selected_model)

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_metric_card("Accuracy", f"{m['accuracy']:.1%}")
    with k2:
        render_metric_card("Precision", f"{m['precision_score']:.1%}")
    with k3:
        render_metric_card("Recall", f"{m['recall_score']:.1%}")
    with k4:
        render_metric_card("F1 Score", f"{m['f1_score']:.1%}")
    with k5:
        auc_txt = f"{m['roc_auc']:.3f}" if m["roc_auc"] is not None else "N/A"
        render_metric_card("ROC-AUC", auc_txt)
    with k6:
        render_metric_card("Inference", f"{m['inference_time_ms']:.2f} ms")

    c1, c2 = st.columns(2)
    with c1:
        cm = json.loads(m["confusion_matrix_json"] or "[]")
        labels = json.loads(m["class_labels_json"] or "[]")
        if cm and labels:
            st.plotly_chart(build_confusion_matrix_chart(cm, labels, title=f"Confusion Matrix — {m['name']}"), use_container_width=True)
    with c2:
        loss_hist = json.loads(m["loss_history_json"] or "[]")
        if loss_hist:
            st.plotly_chart(build_loss_curve_chart(loss_hist, title=f"Loss Curve — {m['name']}"), use_container_width=True)
        else:
            st.markdown(
                "<div class='ng-card'><h4>Epoch Loss Curve</h4><p class='ng-muted'>Available for PyTorch TabularMLP and MLPClassifier runs.</p></div>",
                unsafe_allow_html=True,
            )

    if experiments:
        st.markdown("#### Neural vs Hybrid Benchmark Comparison")
        st.plotly_chart(build_comparison_chart(experiments[:10]), use_container_width=True)
