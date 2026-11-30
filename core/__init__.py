"""Core Neuro-Symbolic intelligence engines for neuro.gen."""

from __future__ import annotations

from typing import Any

__all__ = [
    "SymbolicEngine",
    "SymbolicRule",
    "SymbolicInferenceResult",
    "RuleManager",
    "NeuralEngine",
    "TrainingResult",
    "NeuralPredictionResult",
    "DecisionEngine",
    "DecisionPolicyResult",
    "HybridEngine",
    "HybridAnalysisResult",
]


def __getattr__(name: str) -> Any:
    if name in {"SymbolicEngine", "SymbolicRule", "SymbolicInferenceResult"}:
        from core import symbolic_engine

        return getattr(symbolic_engine, name)
    if name == "RuleManager":
        from core import rule_manager

        return rule_manager.RuleManager
    if name in {"NeuralEngine", "TrainingResult", "NeuralPredictionResult"}:
        from core import neural_engine

        return getattr(neural_engine, name)
    if name in {"DecisionEngine", "DecisionPolicyResult"}:
        from core import decision_engine

        return getattr(decision_engine, name)
    if name in {"HybridEngine", "HybridAnalysisResult"}:
        from core import hybrid_engine

        return getattr(hybrid_engine, name)
    raise AttributeError(f"module 'core' has no attribute {name!r}")
