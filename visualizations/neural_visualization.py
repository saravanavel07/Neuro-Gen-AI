"""Live neural-symbolic network SVG animation and Plotly scientific charts."""

from __future__ import annotations

import json
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from config.theme import PALETTE


def render_neuro_symbolic_network_svg(
    height: int = 310,
    reduced_motion: bool = False,
) -> None:
    """
    Render an interactive-looking live SVG visualization featuring:
    - Floating neural network nodes
    - Moving data pulses along synaptic links
    - Symbolic reasoning pathway & live scientific connection lines
    """
    layers = [
        [(70, 65), (70, 125), (70, 185), (70, 245)],     # Input signals
        [(205, 85), (205, 155), (205, 225)],             # Hidden latent layer
        [(340, 110), (340, 200)],                        # Neural readout
    ]
    symbolic_nodes = [
        (495, 75, "Rule R1"),
        (495, 155, "Rule R2"),
        (495, 235, "Logic Gate"),
    ]
    hybrid_node = (650, 155, "Hybrid Verdict")

    edges_svg: list[str] = []
    pulses_svg: list[str] = []
    edge_idx = 0

    # Neural synaptic links + moving pulses
    for l_idx in range(len(layers) - 1):
        for x1, y1 in layers[l_idx]:
            for x2, y2 in layers[l_idx + 1]:
                edge_idx += 1
                edges_svg.append(
                    f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                    f'stroke="#26362D" stroke-width="1.3" opacity="0.85"/>'
                )
                if not reduced_motion and edge_idx % 2 == 0:
                    dur = 2.2 + (edge_idx % 4) * 0.45
                    begin = (edge_idx % 5) * 0.35
                    pulses_svg.append(
                        f'<circle r="2.6" fill="#38A66A">'
                        f'<animateMotion dur="{dur:.1f}s" begin="{begin:.2f}s" repeatCount="indefinite" '
                        f'path="M {x1} {y1} L {x2} {y2}"/>'
                        f'</circle>'
                    )

    # Neural -> Symbolic coupling & Hybrid links
    for nx, ny in layers[-1]:
        for sx, sy, _ in symbolic_nodes:
            edges_svg.append(
                f'<path d="M {nx} {ny} C {nx+65} {ny}, {sx-65} {sy}, {sx} {sy}" '
                f'stroke="#123D2B" stroke-width="1.5" stroke-dasharray="4 3" fill="none"/>'
            )
            if not reduced_motion:
                pulses_svg.append(
                    f'<circle r="2.4" fill="#8DB99B">'
                    f'<animateMotion dur="3.1s" repeatCount="indefinite" '
                    f'path="M {nx} {ny} C {nx+65} {ny}, {sx-65} {sy}, {sx} {sy}"/>'
                    f'</circle>'
                )

    hx, hy, _ = hybrid_node
    for idx, (sx, sy, _) in enumerate(symbolic_nodes):
        edges_svg.append(
            f'<path d="M {sx} {sy} C {sx+65} {sy}, {hx-65} {hy}, {hx} {hy}" '
            f'stroke="#38A66A" stroke-width="1.7" fill="none" opacity="0.72"/>'
        )
        if not reduced_motion:
            pulses_svg.append(
                f'<circle r="3.0" fill="#FFFFFF">'
                f'<animateMotion dur="{2.4 + idx*0.35:.2f}s" repeatCount="indefinite" '
                f'path="M {sx} {sy} C {sx+65} {sy}, {hx-65} {hy}, {hx} {hy}"/>'
                f'</circle>'
            )

    # Direct neural skip connection to Hybrid Verdict
    edges_svg.append(
        f'<path d="M 340 110 C 440 28, 560 28, {hx} {hy-10}" '
        f'stroke="#8DB99B" stroke-width="1.3" stroke-dasharray="5 4" fill="none" opacity="0.65"/>'
    )

    nodes_svg: list[str] = []
    for l_idx, layer in enumerate(layers):
        for n_idx, (x, y) in enumerate(layer):
            fill = "#123D2B" if l_idx < 2 else "#38A66A"
            stroke = "#8DB99B" if l_idx == 0 else "#FFFFFF"
            anim = (
                ""
                if reduced_motion
                else f'style="animation: ngFloatNode {3.0 + (n_idx%3)*0.4:.1f}s ease-in-out {(l_idx+n_idx)*0.2:.1f}s infinite;"'
            )
            nodes_svg.append(
                f'<circle cx="{x}" cy="{y}" r="9" fill="{fill}" stroke="{stroke}" stroke-width="1.6" {anim}/>'
            )

    for sx, sy, lbl in symbolic_nodes:
        nodes_svg.append(
            f'<rect x="{sx-34}" y="{sy-13}" width="68" height="26" rx="5" fill="#121815" stroke="#38A66A" stroke-width="1.4"/>'
            f'<text x="{sx}" y="{sy+4}" text-anchor="middle" fill="#FFFFFF" font-size="10" font-family="JetBrains Mono, monospace">{lbl}</text>'
        )

    nodes_svg.append(
        f'<rect x="{hx-52}" y="{hy-19}" width="104" height="38" rx="7" fill="#123D2B" stroke="#8DB99B" stroke-width="1.8"/>'
        f'<text x="{hx}" y="{hy+4}" text-anchor="middle" fill="#FFFFFF" font-size="11" font-family="Inter, sans-serif" font-weight="500">Hybrid Decision</text>'
    )

    html_block = f"""
    <div style="background:#121815;border:1px solid #26362D;border-radius:10px;padding:0.75rem 1rem;margin-bottom:0.75rem;">
      <style>
        @keyframes ngFloatNode {{
          0%, 100% {{ transform: translateY(0px); }}
          50% {{ transform: translateY(-2.5px); }}
        }}
      </style>
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
        <span style="font-family:JetBrains Mono,monospace;font-size:0.74rem;color:#8DB99B;letter-spacing:0.06em;">
          NEURO-SYMBOLIC SIGNAL TOPOLOGY
        </span>
        <span style="font-family:JetBrains Mono,monospace;font-size:0.72rem;color:#A5B0A9;">
          Learned Latents &rarr; Logical Constraints &rarr; Verified Output
        </span>
      </div>
      <svg viewBox="0 0 730 295" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg">
        <rect x="0" y="0" width="730" height="295" rx="8" fill="#0B0F0D"/>
        <text x="70" y="26" text-anchor="middle" fill="#A5B0A9" font-size="10" font-family="JetBrains Mono, monospace">INPUT</text>
        <text x="205" y="26" text-anchor="middle" fill="#A5B0A9" font-size="10" font-family="JetBrains Mono, monospace">NEURAL LATENT</text>
        <text x="340" y="26" text-anchor="middle" fill="#A5B0A9" font-size="10" font-family="JetBrains Mono, monospace">PROBS</text>
        <text x="495" y="26" text-anchor="middle" fill="#A5B0A9" font-size="10" font-family="JetBrains Mono, monospace">SYMBOLIC RULES</text>
        <text x="650" y="26" text-anchor="middle" fill="#8DB99B" font-size="10" font-family="JetBrains Mono, monospace">OUTPUT</text>
        {''.join(edges_svg)}
        {''.join(pulses_svg)}
        {''.join(nodes_svg)}
      </svg>
    </div>
    """
    st.markdown(html_block, unsafe_allow_html=True)


def _apply_scientific_layout(fig: go.Figure, title: str, height: int = 320) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(family="Inter, sans-serif", size=14, color="#FFFFFF"), x=0.02),
        paper_bgcolor=PALETTE["surface_black"],
        plot_bgcolor=PALETTE["deep_black"],
        font=dict(family="Inter, sans-serif", size=12, color=PALETTE["muted_text"]),
        height=height,
        margin=dict(l=42, r=24, t=46, b=38),
        legend=dict(
            bgcolor="rgba(18,24,21,0.7)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
            font=dict(size=11, color="#FFFFFF"),
        ),
        xaxis=dict(gridcolor="rgba(38,54,45,0.45)", zerolinecolor=PALETTE["border"]),
        yaxis=dict(gridcolor="rgba(38,54,45,0.45)", zerolinecolor=PALETTE["border"]),
    )
    return fig


def build_loss_curve_chart(loss_history: list[dict[str, Any]], title: str = "Neural Training & Validation Loss") -> go.Figure:
    fig = go.Figure()
    if loss_history:
        epochs = [pt.get("epoch", idx + 1) for idx, pt in enumerate(loss_history)]
        train_loss = [pt.get("train_loss", 0.0) for pt in loss_history]
        val_loss = [pt.get("val_loss", pt.get("train_loss", 0.0)) for pt in loss_history]
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=train_loss,
                mode="lines+markers",
                name="Train Loss",
                line=dict(color=PALETTE["accent_green"], width=2.2),
                marker=dict(size=5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=val_loss,
                mode="lines",
                name="Validation Loss",
                line=dict(color=PALETTE["light_green"], width=2, dash="dot"),
            )
        )
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Cross-Entropy Loss")
    return _apply_scientific_layout(fig, title)


def build_confusion_matrix_chart(
    cm: list[list[int]], class_labels: list[str], title: str = "Confusion Matrix"
) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_labels,
            y=class_labels,
            colorscale=[[0.0, "#0B0F0D"], [0.5, "#123D2B"], [1.0, "#38A66A"]],
            text=cm,
            texttemplate="%{text}",
            textfont=dict(color="#FFFFFF", size=13),
            showscale=True,
        )
    )
    fig.update_xaxes(title_text="Predicted Class")
    fig.update_yaxes(title_text="Actual Class", autorange="reversed")
    return _apply_scientific_layout(fig, title, height=340)


def build_distribution_chart(counts: dict[str, int], title: str = "Prediction Distribution") -> go.Figure:
    labels = list(counts.keys())
    values = list(counts.values())
    colors = [PALETTE["accent_green"], PALETTE["light_green"], PALETTE["primary_green"], "#547A64"]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(
                    color=[colors[i % len(colors)] for i in range(len(labels))],
                    line=dict(color=PALETTE["border"], width=1),
                ),
                text=values,
                textposition="auto",
            )
        ]
    )
    fig.update_xaxes(title_text="Predicted Outcome")
    fig.update_yaxes(title_text="Count")
    return _apply_scientific_layout(fig, title)


def build_comparison_chart(experiments: list[dict[str, Any]], title: str = "Neural vs Hybrid Accuracy") -> go.Figure:
    names = [exp["name"][:24] for exp in experiments]
    neural_vals = [float(exp["neural_accuracy"] or 0.0) * 100.0 for exp in experiments]
    hybrid_vals = [float(exp["hybrid_accuracy"] or exp["neural_accuracy"] or 0.0) * 100.0 for exp in experiments]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(name="Neural Only (%)", x=names, y=neural_vals, marker_color=PALETTE["light_green"])
    )
    fig.add_trace(
        go.Bar(name="Hybrid Neuro-Symbolic (%)", x=names, y=hybrid_vals, marker_color=PALETTE["accent_green"])
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Accuracy (%)", range=[0, 105])
    return _apply_scientific_layout(fig, title)
