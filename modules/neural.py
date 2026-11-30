"""Neural Engine workspace for CSV training, PyTorch/Scikit-learn models, and predictions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import get_settings, safe_resolve_in_dir
from config.theme import render_metric_card, render_page_header
from core.neural_engine import NeuralEngine
from database.db import get_db
from visualizations.neural_visualization import build_confusion_matrix_chart, build_loss_curve_chart


def render_neural_page() -> None:
    render_page_header(
        "DEEP TABULAR LEARNING",
        "Neural Engine",
        "Preprocess tabular datasets, train PyTorch neural networks or Scikit-learn classifiers, inspect metrics, and run inference.",
    )

    settings = get_settings()
    db = get_db()
    neural = NeuralEngine()

    tab_train, tab_predict = st.tabs(["Train & Save Model", "Load Model & Run Predictions"])

    with tab_train:
        datasets = db.list_datasets()
        ds_names = [d["name"] for d in datasets]

        c_src1, c_src2 = st.columns([1.2, 1.0])
        with c_src1:
            selected_ds_name = st.selectbox(
                "Select Registered Dataset",
                options=ds_names if ds_names else ["No datasets found"],
            )
        with c_src2:
            uploaded = st.file_uploader("Or Upload New CSV Dataset", type=["csv"], key="neural_csv_upload")
            if uploaded is not None:
                safe_path = safe_resolve_in_dir(settings.datasets_dir, uploaded.name)
                safe_path.write_bytes(uploaded.getvalue())
                df_up = pd.read_csv(safe_path)
                db.register_dataset(
                    name=safe_path.name,
                    file_path=str(safe_path),
                    row_count=len(df_up),
                    column_count=len(df_up.columns),
                    columns=list(df_up.columns),
                    missing_values_count=int(df_up.isna().sum().sum()),
                    duplicate_rows_count=int(df_up.duplicated().sum()),
                    description="Uploaded via Neural Engine.",
                )
                st.success(f"Saved dataset '{safe_path.name}' ({len(df_up)} rows).")
                selected_ds_name = safe_path.name

        ds_record = db.get_dataset(selected_ds_name)
        if not ds_record or not Path(ds_record["file_path"]).exists():
            st.warning("Please upload or register a CSV dataset to begin training.")
            return

        df = pd.read_csv(ds_record["file_path"])
        with st.expander(f"Dataset Preview — {selected_ds_name} ({len(df)} rows x {len(df.columns)} cols)", expanded=False):
            st.dataframe(df.head(15), use_container_width=True, hide_index=True)

        # Preprocessing & Training Configuration
        st.markdown("#### Model & Preprocessing Configuration")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            default_target_idx = list(df.columns).index("risk_level") if "risk_level" in df.columns else len(df.columns) - 1
            target_col = st.selectbox("Target Column", options=list(df.columns), index=default_target_idx)
        with col_b:
            algorithm = st.selectbox("Classification Algorithm", options=NeuralEngine.SUPPORTED_ALGORITHMS)
        with col_c:
            default_model_name = f"{algorithm.split()[0].lower()}_{Path(selected_ds_name).stem}"
            model_name = st.text_input("Model Name", value=default_model_name)

        candidate_features = [c for c in df.columns if c != target_col and c != "transaction_id"]
        feature_cols = st.multiselect(
            "Feature Columns",
            options=[c for c in df.columns if c != target_col],
            default=candidate_features,
        )

        col_h1, col_h2, col_h3, col_h4 = st.columns(4)
        with col_h1:
            test_size = st.slider("Test Split Ratio", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
        with col_h2:
            epochs = st.slider("Epochs (PyTorch)", min_value=10, max_value=120, value=35, step=5)
        with col_h3:
            lr = st.select_slider("Learning Rate", options=[0.0005, 0.001, 0.003, 0.005, 0.01], value=0.003)
        with col_h4:
            drop_missing_target = st.checkbox("Drop missing target rows", value=True)

        if st.button("Train Neural Model", type="primary"):
            if not feature_cols:
                st.error("Select at least one feature column.")
            else:
                train_df = df.dropna(subset=[target_col]) if drop_missing_target else df
                st.markdown('<div class="ng-pulse-line"></div>', unsafe_allow_html=True)
                progress_bar = st.progress(0, text="Initializing preprocessing & tensors...")

                def _on_epoch(ep: int, total_ep: int, tr_loss: float, val_acc: float) -> None:
                    pct = int((ep / total_ep) * 100)
                    progress_bar.progress(
                        pct,
                        text=f"Epoch {ep}/{total_ep} | Train Loss: {tr_loss:.4f} | Val Acc: {val_acc:.1%}",
                    )

                try:
                    res = neural.train(
                        df=train_df,
                        target_column=target_col,
                        feature_columns=feature_cols,
                        algorithm=algorithm,
                        model_name=model_name.strip() or "neurogen_model",
                        test_size=test_size,
                        epochs=epochs,
                        learning_rate=lr,
                        progress_callback=_on_epoch if algorithm == "PyTorch TabularMLP" else None,
                    )
                    progress_bar.progress(100, text="Training & evaluation complete.")
                    db.save_model_record(
                        name=res.model_name,
                        algorithm=res.algorithm,
                        dataset_name=selected_ds_name,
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
                    st.session_state["last_trained_model"] = res
                    st.success(f"Model '{res.model_name}' trained and saved to {Path(res.artifact_path).name}.")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

        if "last_trained_model" in st.session_state:
            res = st.session_state["last_trained_model"]
            st.markdown("#### Evaluation Summary")
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                render_metric_card("Accuracy", f"{res.accuracy:.1%}")
            with m2:
                render_metric_card("Precision", f"{res.precision:.1%}")
            with m3:
                render_metric_card("Recall", f"{res.recall:.1%}")
            with m4:
                render_metric_card("F1 Score", f"{res.f1:.1%}")
            with m5:
                auc_str = f"{res.roc_auc:.3f}" if res.roc_auc is not None else "N/A"
                render_metric_card("ROC-AUC", auc_str, f"{res.inference_time_ms:.2f} ms/sample")

            ch1, ch2 = st.columns(2)
            with ch1:
                if res.loss_history:
                    st.plotly_chart(build_loss_curve_chart(res.loss_history), use_container_width=True)
            with ch2:
                st.plotly_chart(
                    build_confusion_matrix_chart(res.confusion_matrix, res.class_labels),
                    use_container_width=True,
                )

    with tab_predict:
        models = db.list_models()
        if not models:
            st.info("No saved models available yet. Train a model in the first tab.")
            return

        model_names = [m["name"] for m in models]
        chosen_name = st.selectbox("Select Saved Model", options=model_names)
        model_rec = db.get_model(chosen_name)
        bundle = neural.load_model(model_rec["artifact_path"])

        st.caption(
            f"Algorithm: {model_rec['algorithm']} | Target: {model_rec['target_column']} | "
            f"Test Accuracy: {model_rec['accuracy']:.1%}"
        )

        st.markdown("#### Single-Record Neural Inference")
        features_input: dict[str, object] = {}
        cols_grid = st.columns(3)
        for idx, feat in enumerate(bundle["feature_columns"]):
            with cols_grid[idx % 3]:
                if feat in bundle["numeric_cols"]:
                    default_val = 58000.0 if "amount" in feat else (0.82 if "score" in feat or "velocity" in feat else 45.0)
                    features_input[feat] = st.number_input(feat, value=float(default_val), key=f"np_{feat}")
                elif feat in {"location_mismatch", "unusual_activity"}:
                    features_input[feat] = st.selectbox(feat, options=["true", "false"], key=f"np_{feat}")
                elif feat == "channel":
                    features_input[feat] = st.selectbox(
                        feat, options=["web_portal", "mobile_app", "wire_desk", "api_gateway"], key=f"np_{feat}"
                    )
                elif feat == "merchant_category":
                    features_input[feat] = st.selectbox(
                        feat,
                        options=["institutional_fx", "crypto_exchange", "cloud_infra", "retail_electronics", "healthcare_billing", "travel_booking"],
                        key=f"np_{feat}",
                    )
                else:
                    features_input[feat] = st.text_input(feat, value="", key=f"np_{feat}")

        if st.button("Run Neural Prediction", type="primary"):
            pred = neural.predict_single(bundle, features_input)
            r1, r2, r3 = st.columns(3)
            with r1:
                render_metric_card("Predicted Class", pred.predicted_label)
            with r2:
                render_metric_card("Confidence", f"{pred.confidence:.1%}")
            with r3:
                render_metric_card("Inference Time", f"{pred.inference_time_ms:.3f} ms")
            st.json(pred.probabilities)
