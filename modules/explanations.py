"""Decision Explanation audit trail workspace."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config.theme import render_metric_card, render_page_header
from database.db import get_db


def render_explanations_page() -> None:
    render_page_header(
        "TRANSPARENT AUDIT TRAIL",
        "Decision Explanation",
        "Inspect complete neuro-symbolic explanations generated from actual neural outputs, matched rules, and fact traces.",
    )

    db = get_db()
    records = db.list_decision_explanations(limit=100)

    if not records:
        st.info(
            "No decision explanations have been persisted yet. Execute an analysis in the Hybrid Intelligence Engine "
            "or run a baseline demonstration from the Intelligence Dashboard."
        )
        return

    # Filters
    f1, f2 = st.columns(2)
    with f1:
        decisions = ["ALL"] + sorted({r["hybrid_decision"] for r in records})
        filter_dec = st.selectbox("Filter by Hybrid Decision", options=decisions)
    with f2:
        policies = ["ALL"] + sorted({r["decision_policy"] for r in records})
        filter_pol = st.selectbox("Filter by Policy", options=policies)

    filtered = [
        r
        for r in records
        if (filter_dec == "ALL" or r["hybrid_decision"] == filter_dec)
        and (filter_pol == "ALL" or r["decision_policy"] == filter_pol)
    ]

    if not filtered:
        st.warning("No records match the selected filters.")
        return

    summary_rows = [
        {
            "id": r["prediction_id"],
            "model": r["model_name"],
            "neural": r["neural_prediction"],
            "confidence": f"{r['model_confidence']:.1%}",
            "symbolic": r["symbolic_prediction"],
            "hybrid": r["hybrid_decision"],
            "policy": r["decision_policy"],
            "created_at": r["created_at"],
        }
        for r in filtered
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    selected_id = st.selectbox(
        "Inspect Decision Audit Record",
        options=[r["prediction_id"] for r in filtered],
        format_func=lambda pid: f"Prediction #{pid}",
    )
    chosen = next(r for r in filtered if r["prediction_id"] == selected_id)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Neural Prediction", chosen["neural_prediction"], f"Conf: {chosen['model_confidence']:.1%}")
    with m2:
        render_metric_card("Symbolic Output", chosen["symbolic_prediction"])
    with m3:
        render_metric_card("Hybrid Decision", chosen["hybrid_decision"], chosen["decision_policy"])
    with m4:
        render_metric_card("Latency", f"{chosen['inference_time_ms']:.2f} ms")

    import html

    st.markdown(
        f"<div class='ng-card'><div class='ng-card-header'><span class='ng-card-title'>Audit Explanation</span></div><p>{html.escape(chosen['explanation_text'])}</p></div>",
        unsafe_allow_html=True,
    )

    c_in, c_facts = st.columns(2)
    with c_in:
        st.markdown("#### Original Input")
        st.json(json.loads(chosen["input_json"]))
    with c_facts:
        st.markdown("#### Supporting & Contradictory Facts")
        supp = json.loads(chosen["supporting_facts_json"])
        contr = json.loads(chosen["contradictory_facts_json"])
        st.markdown("**Supporting Facts:**")
        if supp:
            for s in supp:
                st.write(f"- `{s}`")
        else:
            st.caption("None")
        st.markdown("**Contradictory Facts / Conflicts:**")
        if contr:
            for c in contr:
                st.warning(c)
        else:
            st.success("None")

    st.markdown("#### Matched Rules & Reasoning Trace")
    matched = json.loads(chosen["matched_rules_json"])
    if matched:
        for mr in matched:
            st.markdown(f"- **{mr['rule_name']}** (Priority {mr['priority']}) &rarr; `{mr['conclusion_key']} = {mr['conclusion_value']}`")
    else:
        st.caption("No symbolic rules matched.")

    trace = json.loads(chosen["reasoning_trace_json"])
    if trace:
        st.dataframe(pd.DataFrame(trace), use_container_width=True, hide_index=True)

    st.download_button(
        "Export Audit Record (JSON)",
        data=json.dumps(chosen, indent=2),
        file_name=f"neurogen_explanation_{selected_id}.json",
        mime="application/json",
    )
