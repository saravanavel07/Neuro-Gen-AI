"""Interactive NetworkX + Plotly Knowledge Graph visualization for neuro.gen."""

from __future__ import annotations

from typing import Any, Optional

import networkx as nx
import plotly.graph_objects as go

from config.theme import PALETTE

ENTITY_COLORS: dict[str, str] = {
    "Entity": "#FFFFFF",
    "Fact": "#8DB99B",
    "Model": "#38A66A",
    "RuleEngine": "#38A66A",
    "Rule": "#D4A74F",
    "Inference": "#38A66A",
    "Outcome": "#E07A7A",
}


def build_networkx_graph(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    allowed_types: Optional[list[str]] = None,
    search_query: str = "",
) -> nx.DiGraph:
    """Construct a directed NetworkX graph filtered by entity type and search term."""
    graph = nx.DiGraph()
    type_filter = set(allowed_types) if allowed_types else None
    q = search_query.strip().lower()

    included_ids: set[int] = set()
    for ent in entities:
        if type_filter and ent["entity_type"] not in type_filter:
            continue
        if q and q not in ent["name"].lower() and q not in ent["entity_type"].lower() and q not in ent.get("description", "").lower():
            continue
        included_ids.add(int(ent["id"]))

    # If search query matched specific nodes, also include immediate neighbors for context
    if q and included_ids:
        neighbor_ids = set(included_ids)
        for rel in relationships:
            s_id, t_id = int(rel["source_id"]), int(rel["target_id"])
            if s_id in included_ids or t_id in included_ids:
                neighbor_ids.add(s_id)
                neighbor_ids.add(t_id)
        included_ids = neighbor_ids

    for ent in entities:
        eid = int(ent["id"])
        if eid in included_ids:
            graph.add_node(
                ent["name"],
                entity_id=eid,
                entity_type=ent["entity_type"],
                description=ent.get("description", ""),
            )

    id_to_name = {int(e["id"]): e["name"] for e in entities}
    for rel in relationships:
        s_id, t_id = int(rel["source_id"]), int(rel["target_id"])
        if s_id in included_ids and t_id in included_ids:
            graph.add_edge(
                id_to_name[s_id],
                id_to_name[t_id],
                relation_type=rel["relation_type"],
                weight=float(rel.get("weight", 1.0)),
            )

    return graph


def find_inference_path(graph: nx.DiGraph, source_node: str, target_node: str) -> list[str]:
    """Find shortest directed reasoning path between two knowledge graph nodes."""
    if source_node not in graph or target_node not in graph:
        return []
    try:
        return nx.shortest_path(graph, source=source_node, target=target_node)
    except nx.NetworkXNoPath:
        return []


def build_knowledge_graph_figure(
    graph: nx.DiGraph,
    layout_mode: str = "spring",
    highlighted_path: Optional[list[str]] = None,
    height: int = 540,
) -> go.Figure:
    """Render a NetworkX graph as an interactive Plotly figure in the neuro.gen palette."""
    fig = go.Figure()
    if len(graph.nodes) == 0:
        fig.update_layout(
            paper_bgcolor=PALETTE["surface_black"],
            plot_bgcolor=PALETTE["deep_black"],
            height=height,
            annotations=[
                dict(
                    text="No knowledge graph entities match the current filter.",
                    showarrow=False,
                    font=dict(color=PALETTE["muted_text"], size=13),
                )
            ],
        )
        return fig

    if layout_mode == "circular":
        pos = nx.circular_layout(graph)
    elif layout_mode == "kamada_kawai":
        pos = nx.kamada_kawai_layout(graph)
    elif layout_mode == "shell":
        pos = nx.shell_layout(graph)
    else:
        pos = nx.spring_layout(graph, seed=42, k=1.25 / max(len(graph.nodes) ** 0.5, 1))

    path_edges: set[tuple[str, str]] = set()
    path_nodes: set[str] = set(highlighted_path or [])
    if highlighted_path and len(highlighted_path) > 1:
        for i in range(len(highlighted_path) - 1):
            path_edges.add((highlighted_path[i], highlighted_path[i + 1]))

    # Draw standard edges & highlighted path edges separately
    std_x, std_y = [], []
    hi_x, hi_y = [], []
    edge_mid_x, edge_mid_y, edge_labels = [], [], []

    for u, v, data in graph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        if (u, v) in path_edges:
            hi_x.extend([x0, x1, None])
            hi_y.extend([y0, y1, None])
        else:
            std_x.extend([x0, x1, None])
            std_y.extend([y0, y1, None])
        edge_mid_x.append((x0 + x1) / 2.0)
        edge_mid_y.append((y0 + y1) / 2.0)
        edge_labels.append(f"{u} --[{data.get('relation_type', 'REL')}]--> {v} (w={data.get('weight', 1.0):.2f})")

    if std_x:
        fig.add_trace(
            go.Scatter(
                x=std_x,
                y=std_y,
                line=dict(width=1.2, color="#2D4639"),
                hoverinfo="none",
                mode="lines",
                name="Relationships",
            )
        )
    if hi_x:
        fig.add_trace(
            go.Scatter(
                x=hi_x,
                y=hi_y,
                line=dict(width=3.0, color=PALETTE["accent_green"]),
                hoverinfo="none",
                mode="lines",
                name="Highlighted Path",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=edge_mid_x,
            y=edge_mid_y,
            mode="markers",
            marker=dict(size=6, color="rgba(56,166,106,0.25)"),
            text=edge_labels,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # Group nodes by entity_type for clean legend & coloring
    types_present = sorted({data.get("entity_type", "Entity") for _, data in graph.nodes(data=True)})
    for etype in types_present:
        nx_list, ny_list, texts, hovers, sizes, line_colors = [], [], [], [], [], []
        for node, data in graph.nodes(data=True):
            if data.get("entity_type", "Entity") != etype:
                continue
            x, y = pos[node]
            nx_list.append(x)
            ny_list.append(y)
            texts.append(node)
            deg = graph.degree(node)
            desc = data.get("description", "")
            hovers.append(f"<b>{node}</b><br>Type: {etype}<br>Degree: {deg}<br>{desc}")
            is_hi = node in path_nodes
            sizes.append(22 if is_hi else 16)
            line_colors.append("#FFFFFF" if is_hi else "#0B0F0D")

        fig.add_trace(
            go.Scatter(
                x=nx_list,
                y=ny_list,
                mode="markers+text",
                name=etype,
                text=texts,
                textposition="top center",
                textfont=dict(size=10, color="#E6ECE8"),
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    size=sizes,
                    color=ENTITY_COLORS.get(etype, PALETTE["light_green"]),
                    line=dict(width=2, color=line_colors),
                ),
            )
        )

    fig.update_layout(
        paper_bgcolor=PALETTE["surface_black"],
        plot_bgcolor=PALETTE["deep_black"],
        height=height,
        margin=dict(l=16, r=16, t=36, b=16),
        title=dict(
            text="Interactive Neuro-Symbolic Knowledge Graph",
            font=dict(family="Inter, sans-serif", size=14, color="#FFFFFF"),
            x=0.02,
        ),
        legend=dict(
            bgcolor="rgba(18,24,21,0.8)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
            font=dict(size=11, color="#FFFFFF"),
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig
