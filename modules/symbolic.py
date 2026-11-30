"""Symbolic Reasoning Engine workspace for rule authoring, editing, and forward-chaining inference."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config.theme import render_metric_card, render_page_header
from core.rule_manager import RuleManager
from core.symbolic_engine import SymbolicEngine, parse_rule_text
from database.db import get_db


def render_symbolic_page() -> None:
    render_page_header(
        "DETERMINISTIC LOGIC & SYMPY",
        "Symbolic Reasoning Engine",
        "Author prioritized IF-THEN rules with AND/OR conditions, validate logical facts, detect rule conflicts, and inspect inference traces.",
    )

    db = get_db()
    rule_mgr = RuleManager(db)
    sym_engine = SymbolicEngine()

    tab_infer, tab_rules = st.tabs(["Execute Symbolic Inference", "Manage Rules (Create / Edit / Delete)"])

    with tab_infer:
        col_facts, col_res = st.columns([1.0, 1.25], gap="large")

        with col_facts:
            st.markdown("#### Input Logical Facts")
            preset = st.selectbox(
                "Load Fact Scenario",
                options=[
                    "High-Risk Wire Anomaly (Matches Example Rule)",
                    "Trusted Established Account",
                    "New Account Velocity Burst",
                    "Custom Facts",
                ],
            )
            if preset.startswith("High-Risk"):
                defaults = {
                    "transaction_amount": 65000.0,
                    "location_mismatch": "true",
                    "unusual_activity": "true",
                    "velocity_score": 0.84,
                    "account_age_days": 30,
                    "device_trust_score": 0.32,
                    "prior_alerts": 2,
                }
            elif preset.startswith("Trusted"):
                defaults = {
                    "transaction_amount": 1200.0,
                    "location_mismatch": "false",
                    "unusual_activity": "false",
                    "velocity_score": 0.14,
                    "account_age_days": 820,
                    "device_trust_score": 0.94,
                    "prior_alerts": 0,
                }
            elif preset.startswith("New Account"):
                defaults = {
                    "transaction_amount": 18500.0,
                    "location_mismatch": "false",
                    "unusual_activity": "true",
                    "velocity_score": 0.89,
                    "account_age_days": 14,
                    "device_trust_score": 0.25,
                    "prior_alerts": 1,
                }
            else:
                defaults = {
                    "transaction_amount": 25000.0,
                    "location_mismatch": "false",
                    "unusual_activity": "false",
                    "velocity_score": 0.50,
                    "account_age_days": 180,
                    "device_trust_score": 0.65,
                    "prior_alerts": 0,
                }

            facts_input: dict[str, object] = {}
            facts_input["transaction_amount"] = st.number_input("transaction_amount", value=float(defaults["transaction_amount"]))
            facts_input["location_mismatch"] = st.selectbox(
                "location_mismatch", options=["true", "false"], index=0 if defaults["location_mismatch"] == "true" else 1
            )
            facts_input["unusual_activity"] = st.selectbox(
                "unusual_activity", options=["true", "false"], index=0 if defaults["unusual_activity"] == "true" else 1
            )
            facts_input["velocity_score"] = st.slider("velocity_score", 0.0, 1.0, float(defaults["velocity_score"]), 0.01)
            facts_input["account_age_days"] = st.number_input("account_age_days", min_value=0, value=int(defaults["account_age_days"]))
            facts_input["device_trust_score"] = st.slider("device_trust_score", 0.0, 1.0, float(defaults["device_trust_score"]), 0.01)
            facts_input["prior_alerts"] = st.number_input("prior_alerts", min_value=0, value=int(defaults["prior_alerts"]))

            extra_fact_json = st.text_input("Optional Extra Facts (JSON)", value="{}")
            target_key = st.text_input("Target Conclusion Key", value="risk_level")

            if st.button("Execute Symbolic Inference", type="primary", use_container_width=True):
                try:
                    extra = json.loads(extra_fact_json or "{}")
                    if isinstance(extra, dict):
                        facts_input.update(extra)
                    rules = rule_mgr.load_rules(enabled_only=True)
                    result = sym_engine.infer(facts=facts_input, rules=rules, target_key=target_key.strip() or "risk_level")
                    st.session_state["last_symbolic_result"] = result
                except Exception as exc:
                    st.error(f"Inference error: {exc}")

        with col_res:
            st.markdown("#### Inference Output & Reasoning Trace")
            res = st.session_state.get("last_symbolic_result")
            if res is None:
                st.info("Configure input facts on the left and click Execute Symbolic Inference.")
            else:
                m1, m2, m3 = st.columns(3)
                with m1:
                    render_metric_card("Conclusion", res.primary_conclusion_value, res.primary_conclusion_key)
                with m2:
                    render_metric_card("Matched Rules", len(res.matched_rules))
                with m3:
                    render_metric_card("Conflicts", len(res.conflicts))

                import html

                st.markdown(
                    f"<div class='ng-card'><div class='ng-card-header'><span class='ng-card-title'>Logical Explanation</span></div><p>{html.escape(res.explanation)}</p></div>",
                    unsafe_allow_html=True,
                )

                if res.conflicts:
                    st.warning("Rule Conflicts Detected:")
                    for c in res.conflicts:
                        st.write(f"- **{c['conclusion_key']}**: {c['resolution']}")

                if res.matched_rules:
                    st.markdown("**Matched Rules & SymPy Expressions**")
                    for mr in res.matched_rules:
                        with st.expander(f"[Priority {mr['priority']}] {mr['rule_name']} -> {mr['conclusion_key']} = {mr['conclusion_value']}", expanded=True):
                            st.code(mr["sympy_form"], language="text")
                            st.dataframe(pd.DataFrame(mr["clauses"])[["field", "op", "expected", "actual", "matched"]], use_container_width=True, hide_index=True)

                if res.reasoning_trace:
                    st.markdown("**Forward-Chaining Trace**")
                    st.dataframe(pd.DataFrame(res.reasoning_trace)[["step", "iteration", "rule", "priority", "assertion"]], use_container_width=True, hide_index=True)

    with tab_rules:
        rules_rows = db.list_rules(enabled_only=False)
        st.markdown(f"#### Active & Stored Rules ({len(rules_rows)})")
        if rules_rows:
            st.dataframe(
                pd.DataFrame(rules_rows)[["id", "name", "priority", "enabled", "rule_text"]],
                use_container_width=True,
                hide_index=True,
            )

        c_new, c_edit = st.columns(2, gap="large")
        with c_new:
            st.markdown("#### Create New Rule")
            with st.form("create_rule_form"):
                new_name = st.text_input("Rule Name", placeholder="e.g. Crypto High Velocity Alert")
                new_text = st.text_area(
                    "Rule Expression (IF ... THEN ...)",
                    value="IF transaction_amount > 50000 AND location_mismatch = true AND unusual_activity = true THEN risk_level = HIGH",
                    height=95,
                )
                new_prio = st.slider("Priority (1-100)", 1, 100, 80)
                new_desc = st.text_input("Description", placeholder="Rationale for domain rule")
                new_enabled = st.checkbox("Enabled", value=True)
                submitted = st.form_submit_button("Create Rule", type="primary")
                if submitted:
                    try:
                        parse_rule_text(new_text)
                        rule_mgr.create_from_text(
                            name=new_name,
                            rule_text=new_text,
                            priority=new_prio,
                            enabled=new_enabled,
                            description=new_desc,
                        )
                        st.success(f"Rule '{new_name}' created.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Invalid rule: {exc}")

        with c_edit:
            st.markdown("#### Edit or Delete Rule")
            if rules_rows:
                rule_map = {f"#{r['id']} — {r['name']}": r for r in rules_rows}
                selected_label = st.selectbox("Select Rule to Modify", options=list(rule_map.keys()))
                target_r = rule_map[selected_label]

                with st.form("edit_rule_form"):
                    ed_name = st.text_input("Rule Name", value=target_r["name"])
                    ed_text = st.text_area("Rule Expression", value=target_r["rule_text"], height=95)
                    ed_prio = st.slider("Priority", 1, 100, int(target_r["priority"]))
                    ed_desc = st.text_input("Description", value=target_r.get("description", ""))
                    ed_enabled = st.checkbox("Enabled", value=bool(target_r["enabled"]))
                    col_u, col_d = st.columns(2)
                    save_btn = col_u.form_submit_button("Update Rule")
                    del_btn = col_d.form_submit_button("Delete Rule")

                    if save_btn:
                        try:
                            rule_mgr.update_from_text(
                                rule_id=int(target_r["id"]),
                                name=ed_name,
                                rule_text=ed_text,
                                priority=ed_prio,
                                enabled=ed_enabled,
                                description=ed_desc,
                            )
                            st.success("Rule updated.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Update failed: {exc}")
                    if del_btn:
                        rule_mgr.delete_rule(int(target_r["id"]))
                        st.warning(f"Deleted rule #{target_r['id']}.")
                        st.rerun()
