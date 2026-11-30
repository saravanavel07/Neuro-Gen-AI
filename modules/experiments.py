"""Experiment Laboratory for end-to-end neuro-symbolic experimentation and report export."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import get_settings, safe_resolve_in_dir
from config.theme import render_metric_card, render_page_header
from core.decision_engine import DecisionEngine
from core.hybrid_engine import HybridEngine
from core.neural_engine import NeuralEngine
from core.rule_manager import RuleManager
from database.db import get_db


def render_experiments_page() -> None:
    render_page_header(
        "RESEARCH WORKBENCH",
        "Experiment Laboratory",
        "Configure datasets, neural models, symbolic rule sets, and decision policies to execute and persist benchmark experiments.",
    )

    settings = get_settings()
    db = get_db()
    neural = NeuralEngine()
    hybrid = HybridEngine(neural_engine=neural, db=db)
    rule_mgr = RuleManager(db)

    datasets = db.list_datasets()
    models = db.list_models()
    rules = rule_mgr.load_rules(enabled_only=True)

    with st.form("run_experiment_form"):
        st.markdown("#### Configure New Experiment")
        c1, c2 = st.columns(2)
        with c1:
            exp_name = st.text_input("Experiment Name", value="Neuro-Symbolic Benchmark Run")
            ds_name = st.selectbox("Dataset", options=[d["name"] for d in datasets] if datasets else ["sample_data.csv"])
            policy = st.selectbox("Decision Policy", options=list(DecisionEngine.POLICIES.keys()))
        with c2:
            model_opts = ["Train New PyTorch TabularMLP", "Train New RandomForestClassifier"] + [m["name"] for m in models]
            model_choice = st.selectbox("Neural Model Source", options=model_opts)
            conf_thresh = st.slider("Confidence Threshold", 0.50, 0.95, 0.72, 0.02)
            notes = st.text_input("Research Notes", placeholder="Hypothesis or experimental configuration notes")

        uploaded_exp = st.file_uploader("Optional: Upload CSV for Experiment", type=["csv"])
        run_btn = st.form_submit_button("Run & Persist Experiment", type="primary")

    if run_btn:
        if uploaded_exp is not None:
            safe_p = safe_resolve_in_dir(settings.datasets_dir, uploaded_exp.name)
            safe_p.write_bytes(uploaded_exp.getvalue())
            df_up = pd.read_csv(safe_p)
            db.register_dataset(
                name=safe_p.name,
                file_path=str(safe_p),
                row_count=len(df_up),
                column_count=len(df_up.columns),
                columns=list(df_up.columns),
                missing_values_count=int(df_up.isna().sum().sum()),
                duplicate_rows_count=int(df_up.duplicated().sum()),
            )
            ds_name = safe_p.name

        ds_rec = db.get_dataset(ds_name)
        if not ds_rec or not Path(ds_rec["file_path"]).exists():
            st.error("Selected dataset file could not be found.")
            return

        df = pd.read_csv(ds_rec["file_path"])
        target_col = ds_rec.get("target_column") or ("risk_level" if "risk_level" in df.columns else df.columns[-1])
        feature_cols = [c for c in df.columns if c not in {target_col, "transaction_id"}]

        st.markdown('<div class="ng-pulse-line"></div>', unsafe_allow_html=True)
        with st.spinner("Executing neural & symbolic pipelines..."):
            if model_choice.startswith("Train New"):
                algo = "PyTorch TabularMLP" if "PyTorch" in model_choice else "RandomForestClassifier"
                gen_name = f"exp_{algo.split()[0].lower()}_{Path(ds_name).stem}"
                tr_res = neural.train(
                    df=df,
                    target_column=target_col,
                    feature_columns=feature_cols,
                    algorithm=algo,
                    model_name=gen_name,
                    epochs=28,
                )
                db.save_model_record(
                    name=tr_res.model_name,
                    algorithm=tr_res.algorithm,
                    dataset_name=ds_name,
                    target_column=tr_res.target_column,
                    feature_columns=tr_res.feature_columns,
                    artifact_path=tr_res.artifact_path,
                    accuracy=tr_res.accuracy,
                    precision_score=tr_res.precision,
                    recall_score=tr_res.recall,
                    f1_score=tr_res.f1,
                    roc_auc=tr_res.roc_auc,
                    training_time_sec=tr_res.training_time_sec,
                    inference_time_ms=tr_res.inference_time_ms,
                    loss_history=tr_res.loss_history,
                    confusion_matrix=tr_res.confusion_matrix,
                    class_labels=tr_res.class_labels,
                )
                bundle = tr_res.bundle
                used_model_name = tr_res.model_name
            else:
                m_rec = db.get_model(model_choice)
                bundle = neural.load_model(m_rec["artifact_path"])
                used_model_name = m_rec["name"]

            eval_res = hybrid.evaluate_dataset_hybrid(
                df=df,
                model_bundle=bundle,
                target_column=target_col,
                rules=rules,
                policy=policy,
                confidence_threshold=conf_thresh,
            )
            exp_id = db.create_experiment(
                name=exp_name,
                experiment_type="hybrid_benchmark",
                dataset_name=ds_name,
                model_name=used_model_name,
                decision_policy=policy,
                neural_accuracy=eval_res["neural_accuracy"],
                hybrid_accuracy=eval_res["hybrid_accuracy"],
                symbolic_rule_count=len(rules),
                status="completed",
                is_sample=False,
                metrics=eval_res,
                notes=notes,
            )
            st.session_state["last_exp_eval"] = {"id": exp_id, "name": exp_name, "model": used_model_name, **eval_res}
        st.success(f"Experiment #{exp_id} saved to SQLite.")

    if "last_exp_eval" in st.session_state:
        ev = st.session_state["last_exp_eval"]
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Samples Evaluated", ev["sample_count"])
        with m2:
            render_metric_card("Neural Accuracy", f"{ev['neural_accuracy']:.1%}")
        with m3:
            render_metric_card("Hybrid Accuracy", f"{ev['hybrid_accuracy']:.1%}")
        with m4:
            render_metric_card("Symbolic Overrides", ev["symbolic_overrides"], f"Agreements: {ev['agreements']}")

        st.dataframe(pd.DataFrame(ev["preview_rows"]), use_container_width=True, hide_index=True)

    # Saved Experiments & Export
    st.markdown("#### Stored Experiments")
    all_exps = db.list_experiments(limit=100)
    if all_exps:
        st.dataframe(
            pd.DataFrame(all_exps)[["id", "name", "dataset_name", "model_name", "decision_policy", "neural_accuracy", "hybrid_accuracy", "created_at"]],
            use_container_width=True,
            hide_index=True,
        )
        export_md = "\n".join(
            [f"# neuro.gen Experiment Report\n"]
            + [
                f"- **#{e['id']} {e['name']}** | Model: `{e['model_name']}` | Policy: `{e['decision_policy']}` | "
                f"Neural: `{e['neural_accuracy']}` | Hybrid: `{e['hybrid_accuracy']}` | Rules: `{e['symbolic_rule_count']}`"
                for e in all_exps
            ]
        )
        c_dl1, c_dl2 = st.columns(2)
        with c_dl1:
            st.download_button("Export Experiments (JSON)", data=json.dumps(all_exps, indent=2), file_name="neurogen_experiments.json", mime="application/json")
        with c_dl2:
            st.download_button("Export Report (Markdown)", data=export_md, file_name="neurogen_experiment_report.md", mime="text/markdown")
