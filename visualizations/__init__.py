"""Visualization components and animated scientific graphics for neuro.gen."""

from visualizations.dna_animation import render_dna_helix
from visualizations.graph_visualization import build_knowledge_graph_figure
from visualizations.neural_visualization import (
    build_comparison_chart,
    build_confusion_matrix_chart,
    build_distribution_chart,
    build_loss_curve_chart,
    render_neuro_symbolic_network_svg,
)
from visualizations.particle_system import inject_particle_background

__all__ = [
    "render_dna_helix",
    "inject_particle_background",
    "render_neuro_symbolic_network_svg",
    "build_loss_curve_chart",
    "build_confusion_matrix_chart",
    "build_distribution_chart",
    "build_comparison_chart",
    "build_knowledge_graph_figure",
]
