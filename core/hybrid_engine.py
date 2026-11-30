"""End-to-end Hybrid Intelligence Engine integrating Neural, Symbolic, and Decision modules."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from core.decision_engine import DecisionEngine, DecisionPolicyResult
from core.neural_engine import NeuralEngine, NeuralPredictionResult
from core.rule_manager import RuleManager
from core.symbolic_engine import SymbolicEngine, SymbolicInferenceResult, SymbolicRule
from database.db import DatabaseManager, get_db


@dataclass
class HybridAnalysisResult:
    input_data: dict[str, Any]
    model_name: str
    neural_result: NeuralPredictionResult
    symbolic_result: SymbolicInferenceResult
    policy_result: DecisionPolicyResult
    total_latency_ms: float
    explanation_text: str
    prediction_id: Optional[int] = None
    pipeline_stages: list[dict[str, str]] = field(default_factory=list)


class HybridEngine:
    """Executes the full Neuro-Symbolic pipeline and persists audit trails."""

    def __init__(
        self,
        neural_engine: Optional[NeuralEngine] = None,
        symbolic_engine: Optional[SymbolicEngine] = None,
        decision_engine: Optional[DecisionEngine] = None,
        rule_manager: Optional[RuleManager] = None,
        db: Optional[DatabaseManager] = None,
    ) -> None:
        self.db = db or get_db()
        self.neural_engine = neural_engine or NeuralEngine()
        self.symbolic_engine = symbolic_engine or SymbolicEngine()
        self.decision_engine = decision_engine or DecisionEngine()
        self.rule_manager = rule_manager or RuleManager(self.db)

    def analyze_record(
        self,
        input_data: dict[str, Any],
        model_bundle: dict[str, Any],
        rules: Optional[list[SymbolicRule]] = None,
        policy: str = "confidence_weighted",
        confidence_threshold: float = 0.72,
        persist: bool = True,
        experiment_id: Optional[int] = None,
    ) -> HybridAnalysisResult:
        """
        Execute the 6-stage Hybrid Intelligence Pipeline:
        Input Data -> Preprocessing -> Neural Prediction -> Symbolic Rule Evaluation
        -> Conflict Resolution -> Hybrid Decision -> Explainable Output
        """
        t_start = time.perf_counter()

        # Stage 1 & 2: Input normalization + Neural inference
        neural_res = self.neural_engine.predict_single(model_bundle, input_data)

        # Stage 3: Inject neural signals into symbolic working memory for coupled inference
        coupled_facts = dict(input_data)
        coupled_facts["neural_prediction"] = neural_res.predicted_label
        coupled_facts["neural_confidence"] = neural_res.confidence

        active_rules = rules if rules is not None else self.rule_manager.load_rules(enabled_only=True)
        target_key = model_bundle.get("target_column", "risk_level")
        symbolic_res = self.symbolic_engine.infer(
            facts=coupled_facts,
            rules=active_rules,
            target_key=target_key,
        )

        # Stage 4 & 5: Conflict Resolution & Hybrid Decision
        policy_res = self.decision_engine.resolve(
            neural_result=neural_res,
            symbolic_result=symbolic_res,
            policy=policy,
            confidence_threshold=confidence_threshold,
        )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 4)

        # Stage 6: Explainable Output synthesis
        explanation_text = (
            f"Hybrid Verdict: {policy_res.final_decision} [{policy_res.agreement_status}]. "
            f"Neural engine ({model_bundle.get('model_name', 'model')}) predicted '{neural_res.predicted_label}' "
            f"with {neural_res.confidence:.1%} confidence. "
            f"{symbolic_res.explanation} "
            f"{policy_res.resolution_notes}"
        )

        pipeline_stages = [
            {"stage": "Input Data", "status": f"{len(input_data)} features"},
            {"stage": "Preprocessing", "status": "Imputed & Scaled"},
            {"stage": "Neural Prediction", "status": f"{neural_res.predicted_label} ({neural_res.confidence:.1%})"},
            {"stage": "Symbolic Evaluation", "status": f"{len(symbolic_res.matched_rules)} rule(s) matched"},
            {"stage": "Conflict Resolution", "status": policy_res.agreement_status},
            {"stage": "Hybrid Decision", "status": policy_res.final_decision},
        ]

        prediction_id: Optional[int] = None
        if persist:
            prediction_id = self.db.record_prediction_and_explanation(
                experiment_id=experiment_id,
                model_name=model_bundle.get("model_name", "unknown_model"),
                input_data=input_data,
                neural_prediction=neural_res.predicted_label,
                neural_confidence=neural_res.confidence,
                symbolic_prediction=symbolic_res.primary_conclusion_value,
                hybrid_prediction=policy_res.final_decision,
                decision_policy=policy,
                inference_time_ms=total_ms,
                matched_rules=symbolic_res.matched_rules,
                supporting_facts=symbolic_res.supporting_facts,
                contradictory_facts=policy_res.contradictory_facts,
                explanation_text=explanation_text,
                reasoning_trace=symbolic_res.reasoning_trace,
                is_sample=False,
            )

        return HybridAnalysisResult(
            input_data=input_data,
            model_name=model_bundle.get("model_name", "unknown_model"),
            neural_result=neural_res,
            symbolic_result=symbolic_res,
            policy_result=policy_res,
            total_latency_ms=total_ms,
            explanation_text=explanation_text,
            prediction_id=prediction_id,
            pipeline_stages=pipeline_stages,
        )

    def evaluate_dataset_hybrid(
        self,
        df: pd.DataFrame,
        model_bundle: dict[str, Any],
        target_column: str,
        rules: Optional[list[SymbolicRule]] = None,
        policy: str = "confidence_weighted",
        confidence_threshold: float = 0.72,
    ) -> dict[str, Any]:
        """Compare Neural vs Hybrid accuracy across a labeled DataFrame."""
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not in DataFrame.")
        clean_df = df.dropna(subset=[target_column]).copy()
        feature_cols = model_bundle["feature_columns"]
        active_rules = rules if rules is not None else self.rule_manager.load_rules(enabled_only=True)

        neural_preds = self.neural_engine.predict_batch(model_bundle, clean_df[feature_cols])
        y_true = clean_df[target_column].astype(str).str.upper().tolist()

        neural_correct = 0
        hybrid_correct = 0
        overrides = 0
        agreements = 0
        rows_summary: list[dict[str, Any]] = []

        records = clean_df[feature_cols].to_dict(orient="records")
        for idx, (rec, n_res, truth) in enumerate(zip(records, neural_preds, y_true)):
            coupled = dict(rec)
            coupled["neural_prediction"] = n_res.predicted_label
            coupled["neural_confidence"] = n_res.confidence
            sym_res = self.symbolic_engine.infer(coupled, active_rules, target_key=target_column)
            pol_res = self.decision_engine.resolve(
                n_res, sym_res, policy=policy, confidence_threshold=confidence_threshold
            )

            n_label = n_res.predicted_label.upper()
            h_label = pol_res.final_decision.upper()
            if n_label == truth:
                neural_correct += 1
            if h_label == truth:
                hybrid_correct += 1
            if pol_res.agreement_status == "SYMBOLIC_OVERRIDE":
                overrides += 1
            elif pol_res.agreement_status == "AGREEMENT":
                agreements += 1

            if idx < 100:
                rows_summary.append(
                    {
                        "row_index": idx,
                        "ground_truth": truth,
                        "neural_pred": n_label,
                        "neural_conf": n_res.confidence,
                        "symbolic_pred": sym_res.primary_conclusion_value,
                        "hybrid_pred": h_label,
                        "status": pol_res.agreement_status,
                    }
                )

        n_total = max(len(y_true), 1)
        return {
            "sample_count": len(y_true),
            "neural_accuracy": round(neural_correct / n_total, 4),
            "hybrid_accuracy": round(hybrid_correct / n_total, 4),
            "symbolic_overrides": overrides,
            "agreements": agreements,
            "policy": policy,
            "preview_rows": rows_summary,
        }
