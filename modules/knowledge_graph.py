"""Interactive Knowledge Graph page powered by NetworkX, Plotly, and SQLite."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config.theme import render_metric_card, render_page_header
from database.db import get_db
from visualizations.graph_visualization import (
    build_knowledge_graph_figure,
    build_networkx_graph,
    find_inference_path,
)


def render_knowledge_graph_page() -> None:
    render_page_header(
        "STRUCTURED ONTOLOGY & INFERENCE PATHS",
        "Knowledge Graph",
        "Inspect, filter, edit, and traverse entities, facts, rules, and neuro-symbolic inference pathways.",
    )

    db = get_db()
    entities = db.list_kg_entities()
    relationships = db.list_kg_relationships()

    all_types = sorted({e["entity_type"] for e in entities}) if entities else ["Entity", "Fact", "Rule", "Model", "Outcome"]

    # Controls bar
    c1, c2, c3 = st.columns([1.2, 1.3, 0.9])
    with c1:
        search_q = st.text_input("Search Entities", placeholder="Search node name, type, or description...")
    with c2:
        selected_types = st.multiselect("Filter Entity Types", options=all_types, default=all_types)
    with c3:
        layout_mode = st.selectbox("Graph Layout", options=["spring", "kamada_kawai", "circular", "shell"])

    graph = build_networkx_graph(
        entities=entities,
        relationships=relationships,
        allowed_types=selected_types,
        search_query=search_q,
    )

    # Inference Path Highlighter
    node_names = sorted(list(graph.nodes))
    highlighted_path: list[str] = []
    if len(node_names) >= 2:
        p1, p2, p3 = st.columns([1.1, 1.1, 0.8])
        with p1:
            default_src = node_names.index("TransactionEvent") if "TransactionEvent" in node_names else 0
            src_node = st.selectbox("Inference Path Source", options=node_names, index=default_src)
        with p2:
            default_dst = node_names.index("RiskLevel_HIGH") if "RiskLevel_HIGH" in node_names else len(node_names) - 1
            dst_node = st.selectbox("Inference Path Target", options=node_names, index=default_dst)
        with p3:
            highlight_enabled = st.checkbox("Highlight Path", value=True)
        if highlight_enabled:
            highlighted_path = find_inference_path(graph, src_node, dst_node)

    k1, k2, k3 = st.columns(3)
    with k1:
        render_metric_card("Visible Nodes", len(graph.nodes), f"Total stored: {len(entities)}")
    with k2:
        render_metric_card("Visible Edges", len(graph.edges), f"Total stored: {len(relationships)}")
    with k3:
        path_txt = " -> ".join(highlighted_path) if highlighted_path else "No directed path"
        render_metric_card("Reasoning Path Length", max(len(highlighted_path) - 1, 0), path_txt[:42])

    st.plotly_chart(
        build_knowledge_graph_figure(graph, layout_mode=layout_mode, highlighted_path=highlighted_path),
        use_container_width=True,
    )
    if highlighted_path:
        st.success("Reasoning Path: " + " -> ".join(highlighted_path))

    # Graph CRUD Tabs
    t_nodes, t_edges = st.tabs(["Manage Nodes (Create / Edit / Delete)", "Manage Relationships"])

    with t_nodes:
        col_create, col_edit = st.columns(2, gap="large")
        with col_create:
            st.markdown("#### Create Node")
            with st.form("kg_create_node"):
                n_name = st.text_input("Entity Name", placeholder="e.g. CrossBorderWire")
                n_type = st.selectbox("Entity Type", options=["Entity", "Fact", "Rule", "Model", "RuleEngine", "Inference", "Outcome"])
                n_desc = st.text_input("Description", placeholder="Role in ontology")
                n_props = st.text_input("Properties (JSON)", value="{}")
                if st.form_submit_button("Add Entity", type="primary"):
                    try:
                        props_obj = json.loads(n_props or "{}")
                        db.create_kg_entity(n_name, n_type, props_obj, n_desc)
                        st.success(f"Created node '{n_name}'.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not create node: {exc}")

        with col_edit:
            st.markdown("#### Edit or Delete Node")
            if entities:
                ent_map = {f"{e['name']} ({e['entity_type']})": e for e in entities}
                chosen_ent_key = st.selectbox("Select Entity", options=list(ent_map.keys()))
                chosen_ent = ent_map[chosen_ent_key]
                with st.form("kg_edit_node"):
                    ed_name = st.text_input("Entity Name", value=chosen_ent["name"])
                    type_opts = ["Entity", "Fact", "Rule", "Model", "RuleEngine", "Inference", "Outcome"]
                    t_idx = type_opts.index(chosen_ent["entity_type"]) if chosen_ent["entity_type"] in type_opts else 0
                    ed_type = st.selectbox("Entity Type", options=type_opts, index=t_idx)
                    ed_desc = st.text_input("Description", value=chosen_ent.get("description", ""))
                    ed_props = st.text_input("Properties (JSON)", value=chosen_ent.get("properties_json", "{}"))
                    b_upd, b_del = st.columns(2)
                    if b_upd.form_submit_button("Update Entity"):
                        try:
                            db.update_kg_entity(int(chosen_ent["id"]), ed_name, ed_type, json.loads(ed_props or "{}"), ed_desc)
                            st.success("Entity updated.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Update failed: {exc}")
                    if b_del.form_submit_button("Delete Entity"):
                        db.delete_kg_entity(int(chosen_ent["id"]))
                        st.warning(f"Deleted entity '{chosen_ent['name']}'.")
                        st.rerun()

    with t_edges:
        col_rel_add, col_rel_del = st.columns(2, gap="large")
        with col_rel_add:
            st.markdown("#### Create Relationship")
            if len(entities) >= 2:
                id_map = {f"{e['name']} ({e['entity_type']})": int(e["id"]) for e in entities}
                with st.form("kg_add_rel"):
                    src_lbl = st.selectbox("Source Node", options=list(id_map.keys()), key="rel_src")
                    dst_lbl = st.selectbox("Target Node", options=list(id_map.keys()), key="rel_dst")
                    rel_type = st.text_input("Relationship Type", value="TRIGGERS")
                    rel_w = st.slider("Weight", 0.1, 1.0, 0.9, 0.05)
                    if st.form_submit_button("Create Relationship", type="primary"):
                        db.create_kg_relationship(id_map[src_lbl], id_map[dst_lbl], rel_type, rel_w)
                        st.success("Relationship added.")
                        st.rerun()
        with col_rel_del:
            st.markdown("#### Existing Relationships")
            if relationships:
                rel_df = pd.DataFrame(relationships)[["id", "source_name", "relation_type", "target_name", "weight"]]
                st.dataframe(rel_df, use_container_width=True, hide_index=True)
                del_id = st.number_input("Relationship ID to Delete", min_value=1, value=int(relationships[0]["id"]), step=1)
                if st.button("Delete Relationship"):
                    db.delete_kg_relationship(int(del_id))
                    st.warning(f"Deleted relationship #{int(del_id)}.")
                    st.rerun()
