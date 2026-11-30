"""API Playground page for secure API key generation and endpoint testing."""

from __future__ import annotations

import json

import pandas as pd
import requests
import streamlit as st

from api.authentication import generate_api_key
from config.settings import get_settings
from config.theme import render_page_header
from core.hybrid_engine import HybridEngine
from core.neural_engine import NeuralEngine
from core.rule_manager import RuleManager
from core.symbolic_engine import SymbolicEngine
from database.db import get_db


def render_api_playground_page() -> None:
    render_page_header(
        "PROGRAMMATIC ACCESS & SECURITY",
        "API Playground",
        "Provision cryptographically random API keys (stored as HMAC hashes) and test neuro.gen REST endpoints locally.",
    )

    settings = get_settings()
    db = get_db()

    tab_test, tab_keys = st.tabs(["Endpoint Tester", "API Keys & Authentication"])

    with tab_keys:
        st.markdown("#### Generate API Key")
        with st.form("gen_api_key_form"):
            key_label = st.text_input("Key Label", value="research-client")
            key_role = st.selectbox("Role", options=["api_client", "researcher", "automation"])
            if st.form_submit_button("Generate Secure Key", type="primary"):
                created = generate_api_key(key_name=key_label or "client", role=key_role, db=db)
                st.session_state["newly_created_api_key"] = created["api_key"]
                st.success("API key created. Copy it now—only its HMAC hash is retained in SQLite.")

        if "newly_created_api_key" in st.session_state:
            st.code(st.session_state["newly_created_api_key"], language="text")

        st.markdown("#### Registered API Keys")
        keys = db.list_api_keys()
        if keys:
            st.dataframe(pd.DataFrame(keys), use_container_width=True, hide_index=True)
            active_ids = [k["id"] for k in keys if k["is_active"]]
            if active_ids:
                revoke_id = st.selectbox("Revoke Active Key ID", options=active_ids)
                if st.button("Revoke Selected Key"):
                    db.revoke_api_key(int(revoke_id))
                    st.warning(f"Revoked API key #{revoke_id}.")
                    st.rerun()
        else:
            st.caption("No API keys generated yet.")

    with tab_test:
        mode = st.radio(
            "Execution Mode",
            options=["In-Process Engine Preview (No separate API server required)", "Live HTTP Request to FastAPI Server"],
            horizontal=True,
        )
        endpoint = st.selectbox(
            "Endpoint",
            options=[
                "GET /api/v1/health",
                "POST /api/v1/symbolic/infer",
                "POST /api/v1/neural/predict",
                "POST /api/v1/hybrid/analyze",
                "GET /api/v1/experiments",
            ],
        )

        default_payload = {
            "facts": {
                "transaction_amount": 64000,
                "location_mismatch": True,
                "unusual_activity": True,
                "velocity_score": 0.85,
                "account_age_days": 24,
                "device_trust_score": 0.30,
                "channel": "wire_desk",
                "merchant_category": "crypto_exchange",
                "prior_alerts": 2,
            },
            "target_key": "risk_level",
        }
        if "neural" in endpoint or "hybrid" in endpoint:
            default_payload = {
                "features": default_payload["facts"],
                "policy": "confidence_weighted",
            }

        payload_str = st.text_area("JSON Request Body", value=json.dumps(default_payload, indent=2), height=200)
        api_key_input = st.text_input(
            "X-API-Key Header (for Live HTTP mode)",
            value=st.session_state.get("newly_created_api_key", ""),
            type="password",
        )

        if st.button("Send Request", type="primary"):
            try:
                body = json.loads(payload_str or "{}")
            except json.JSONDecodeError as exc:
                st.error(f"Invalid JSON payload: {exc}")
                return

            if mode.startswith("Live HTTP"):
                method, path = endpoint.split(" ", 1)
                url = f"{settings.api_base_url.rstrip('/')}{path}"
                headers = {"Content-Type": "application/json"}
                if api_key_input:
                    headers["X-API-Key"] = api_key_input
                try:
                    resp = (
                        requests.get(url, headers=headers, timeout=10)
                        if method == "GET"
                        else requests.post(url, json=body, headers=headers, timeout=10)
                    )
                    st.write(f"**Status:** `{resp.status_code}`")
                    st.json(resp.json())
                except Exception as exc:
                    st.error(
                        f"Could not reach FastAPI server at {url}. Start it with `uvicorn api.main:app --port 8000`. ({exc})"
                    )
            else:
                if endpoint.endswith("/health"):
                    st.json({"status": "healthy", "service": "neuro.gen", "summary": db.get_dashboard_summary()})
                elif endpoint.endswith("/experiments"):
                    st.json({"experiments": db.list_experiments(limit=25)})
                elif endpoint.endswith("/symbolic/infer"):
                    rules = RuleManager(db).load_rules(enabled_only=True)
                    res = SymbolicEngine().infer(body.get("facts", body), rules, target_key=body.get("target_key", "risk_level"))
                    st.json(
                        {
                            "primary_conclusion_key": res.primary_conclusion_key,
                            "primary_conclusion_value": res.primary_conclusion_value,
                            "matched_rules": res.matched_rules,
                            "explanation": res.explanation,
                        }
                    )
                else:
                    models = db.list_models()
                    if not models:
                        st.warning("Train a model in Neural Engine first to test neural/hybrid prediction endpoints.")
                    else:
                        neural = NeuralEngine()
                        bundle = neural.load_model(models[0]["artifact_path"])
                        feats = body.get("features", body)
                        if endpoint.endswith("/neural/predict"):
                            nr = neural.predict_single(bundle, feats)
                            st.json(
                                {
                                    "model_name": models[0]["name"],
                                    "predicted_label": nr.predicted_label,
                                    "confidence": nr.confidence,
                                    "probabilities": nr.probabilities,
                                }
                            )
                        else:
                            hr = HybridEngine(neural_engine=neural, db=db).analyze_record(
                                input_data=feats,
                                model_bundle=bundle,
                                policy=body.get("policy", "confidence_weighted"),
                                persist=True,
                            )
                            st.json(
                                {
                                    "prediction_id": hr.prediction_id,
                                    "neural_prediction": hr.neural_result.predicted_label,
                                    "symbolic_prediction": hr.symbolic_result.primary_conclusion_value,
                                    "hybrid_decision": hr.policy_result.final_decision,
                                    "explanation": hr.explanation_text,
                                }
                            )

        with st.expander("Launch Local FastAPI Server & cURL Example"):
            st.code("uvicorn api.main:app --host 127.0.0.1 --port 8000", language="bash")
            st.code(
                'curl -X POST http://127.0.0.1:8000/api/v1/symbolic/infer \\\n'
                '  -H "Content-Type: application/json" \\\n'
                '  -H "X-API-Key: <YOUR_GENERATED_KEY>" \\\n'
                '  -d \'{"facts": {"transaction_amount": 65000, "location_mismatch": true, "unusual_activity": true}}\'',
                language="bash",
            )
