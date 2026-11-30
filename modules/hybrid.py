"""Hybrid Intelligence Engine page coupling neural predictions with symbolic reasoning."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import get_settings
from config.theme import render_metric_card, render_page_header
from core.decision_engine import DecisionEngine
from core.hybrid_engine import HybridEngine
from core.neural_engine import NeuralEngine
from database.db import get_db


def render_hybrid_page() -> None:
    render_page_header(
        "CENTRAL NEURO-SYMBOLIC CORE",
        "Hybrid Intelligence Engine",
        "Execute the full Input -> Preprocessing -> Neural -> Symbolic -> Conflict Resolution -> Hybrid Decision pipeline.",
    )

    st.markdown(
        """
        <div class="ng-pipeline">
          <span class="ng-stage active">Input Data</span><span class="ng-arrow">&rarr;</span>
          <span class="ng-stage active">Preprocessing</span><span class="ng-arrow">&rarr;</span>
          <span class="ng-stage active">Neural Prediction</span><span class="ng-arrow">&rarr;</span>
          <span class="ng-stage active">Symbolic Evaluation</span><span class="ng-arrow">&rarr;</span>
          <span class="ng-stage active">Conflict Resolution</span><span class="ng-arrow">&rarr;</span>
          <span class="ng-stage active">Hybrid Decision</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    db = get_db()
    neural = NeuralEngine()
    hybrid = HybridEngine(neural_engine=neural, db=db)
    models = db.list_models()

    if not models:
        st.warning("No trained neural model is registered yet. Train a quick PyTorch TabularMLP on sample_data.csv to unlock Hybrid Inference.")
        if st.button("Train Default PyTorch Model on sample_data.csv", type="primary"):
            sample_csv = get_settings().datasets_dir / "sample_data.csv"
            df = pd.read_csv(sample_csv)
            feat_cols = [c for c in df.columns if c not in {"transaction_id", "risk_level"}]
            with st.spinner("Training PyTorch TabularMLP..."):
                res = neural.train(df, "risk_level", feat_cols, algorithm="PyTorch TabularMLP", model_name="neurogen_hybrid_mlp", epochs=30)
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
            st.success("Default model ready.")
            st.rerun()
        return

    # Configuration Row
    c_cfg1, c_cfg2, c_cfg3 = st.columns([1.1, 1.3, 0.9])
    with c_cfg1:
        model_name = st.selectbox("Neural Model", options=[m["name"] for m in models])
        model_rec = db.get_model(model_name)
        bundle = neural.load_model(model_rec["artifact_path"])
    with c_cfg2:
        policy = st.selectbox(
            "Decision Resolution Policy",
            options=list(DecisionEngine.POLICIES.keys()),
            format_func=lambda k: f"{k} — {DecisionEngine.POLICIES[k].split('(')[0].strip()}",
        )
    with c_cfg3:
        conf_threshold = st.slider("Confidence Threshold", 0.50, 0.95, 0.72, 0.02)

    st.caption(DecisionEngine.POLICIES[policy])

    # Input Data Builder
    st.markdown("#### Input Signal Payload")
    preset = st.radio(
        "Scenario Preset",
        options=["High-Risk Anomaly", "Borderline / Conflict Case", "Clean Established Account"],
        horizontal=True,
    )
    if preset == "High-Risk Anomaly":
        preset_vals = {
            "transaction_amount": 72500.0,
            "location_mismatch": "true",
            "unusual_activity": "true",
            "velocity_score": 0.88,
            "account_age_days": 22,
            "device_trust_score": 0.28,
            "channel": "wire_desk",
            "merchant_category": "crypto_exchange",
            "prior_alerts": 3,
        }
    elif preset == "Borderline / Conflict Case":
        preset_vals = {
            "transaction_amount": 54000.0,
            "location_mismatch": "true",
            "unusual_activity": "true",
            "velocity_score": 0.35,
            "account_age_days": 650,
            "device_trust_score": 0.82,
            "channel": "web_portal",
            "merchant_category": "cloud_infra",
            "prior_alerts": 0,
        }
    else:
        preset_vals = {
            "transaction_amount": 850.0,
            "location_mismatch": "false",
            "unusual_activity": "false",
            "velocity_score": 0.12,
            "account_age_days": 1100,
            "device_trust_score": 0.95,
            "channel": "mobile_app",
            "merchant_category": "retail_electronics",
            "prior_alerts": 0,
        }

    input_payload: dict[str, object] = {}
    cols = st.columns(3)
    for idx, feat in enumerate(bundle["feature_columns"]):
        with cols[idx % 3]:
            default_v = preset_vals.get(feat)
            if feat in bundle["numeric_cols"]:
                input_payload[feat] = st.number_input(feat, value=float(default_v if default_v is not None else 0.0), key=f"hyb_{feat}")
            elif feat in {"location_mismatch", "unusual_activity"}:
                opts = ["true", "false"]
                d_idx = 0 if str(default_v).lower() == "true" else 1
                input_payload[feat] = st.selectbox(feat, options=opts, index=d_idx, key=f"hyb_{feat}")
            elif feat == "channel":
                opts = ["web_portal", "mobile_app", "wire_desk", "api_gateway"]
                d_idx = opts.index(default_v) if default_v in opts else 0
                input_payload[feat] = st.selectbox(feat, options=opts, index=d_idx, key=f"hyb_{feat}")
            elif feat == "merchant_category":
                opts = ["institutional_fx", "crypto_exchange", "cloud_infra", "retail_electronics", "healthcare_billing", "travel_booking"]
                d_idx = opts.index(default_v) if default_v in opts else 0
                input_payload[feat] = st.selectbox(feat, options=opts, index=d_idx, key=f"hyb_{feat}")
            else:
                input_payload[feat] = st.text_input(feat, value=str(default_v or ""), key=f"hyb_{feat}")

    if st.button("Execute Hybrid Analysis", type="primary"):
        st.markdown('<div class="ng-pulse-line"></div>', unsafe_allow_html=True)
        result = hybrid.analyze_record(
            input_data=input_payload,
            model_bundle=bundle,
            policy=policy,
            confidence_threshold=conf_threshold,
            persist=True,
        )
        st.session_state["last_hybrid_result"] = result

    res = st.session_state.get("last_hybrid_result")
    if res is not None:
        st.markdown("---")
        st.markdown("### Comparative Intelligence Outputs")
        a_col, b_col, c_col = st.columns(3, gap="medium")

        with a_col:
            st.markdown("#### A. Neural Prediction")
            render_metric_card(
                "Neural Output",
                res.neural_result.predicted_label,
                f"Confidence: {res.neural_result.confidence:.1%}",
            )
            st.json(res.neural_result.probabilities)

        with b_col:
            st.markdown("#### B. Symbolic Reasoning")
            render_metric_card(
                "Symbolic Output",
                res.symbolic_result.primary_conclusion_value,
                f"{len(res.symbolic_result.matched_rules)} rule(s) matched",
            )
            if res.symbolic_result.matched_rules:
                for mr in res.symbolic_result.matched_rules:
                    st.markdown(f"- **{mr['rule_name']}** (P{mr['priority']}) &rarr; `{mr['conclusion_key']} = {mr['conclusion_value']}`")
            else:
                st.caption("No symbolic rules fired.")

        with c_col:
            st.markdown("#### C. Combined Hybrid Decision")
            render_metric_card(
                "Final Decision",
                res.policy_result.final_decision,
                f"{res.policy_result.agreement_status} | {res.total_latency_ms:.2f} ms",
            )
            import html

            st.markdown(
                f"<div class='ng-card'><p style='margin:0;font-size:0.86rem;'>{html.escape(res.policy_result.resolution_notes)}</p></div>",
                unsafe_allow_html=True,
            )

        # Full inspection panels
        e1, e2 = st.columns(2)
        with e1:
            st.markdown("**Supporting Facts**")
            if res.symbolic_result.supporting_facts:
                for sf in res.symbolic_result.supporting_facts:
                    st.write(f"- `{sf}`")
            else:
                st.caption("No supporting symbolic facts triggered.")
        with e2:
            st.markdown("**Contradictions & Conflicts**")
            if res.policy_result.contradictory_facts:
                for cf in res.policy_result.contradictory_facts:
                    st.warning(cf)
            else:
                st.success("No contradictions detected between neural and symbolic outputs.")

        with st.expander("Complete Reasoning Trace & Persisted Audit Explanation", expanded=True):
            st.write(res.explanation_text)
            if res.symbolic_result.reasoning_trace:
                st.dataframe(pd.DataFrame(res.symbolic_result.reasoning_trace), use_container_width=True, hide_index=True)
            st.caption(f"Audit record persisted to SQLite (prediction_id={res.prediction_id}).")
