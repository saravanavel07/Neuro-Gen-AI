"""Configurable Neuro-Symbolic conflict resolution and decision policy engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.neural_engine import NeuralPredictionResult
from core.symbolic_engine import SymbolicInferenceResult


@dataclass
class DecisionPolicyResult:
    final_decision: str
    policy_used: str
    agreement_status: str  # "AGREEMENT", "SYMBOLIC_OVERRIDE", "NEURAL_FALLBACK", "CONFLICT_ESCALATED"
    contradictory_facts: list[str] = field(default_factory=list)
    resolution_notes: str = ""


class DecisionEngine:
    """Combines neural predictions with symbolic inference outputs using explicit policies."""

    POLICIES = {
        "confidence_weighted": "Confidence-Weighted Arbitration (overrides neural when symbolic priority >= 80 or neural confidence < 0.72)",
        "symbolic_override": "Symbolic Guardrail Override (symbolic conclusion governs whenever any rule matches target)",
        "neural_primary": "Neural Primary (neural prediction leads unless critical symbolic veto fires at priority >= 90)",
        "consensus_strict": "Strict Neuro-Symbolic Consensus (requires agreement; flags discrepancies for review)",
    }

    def resolve(
        self,
        neural_result: NeuralPredictionResult,
        symbolic_result: SymbolicInferenceResult,
        policy: str = "confidence_weighted",
        confidence_threshold: float = 0.72,
    ) -> DecisionPolicyResult:
        """Resolve final hybrid decision from neural probabilities and symbolic inference."""
        if policy not in self.POLICIES:
            raise ValueError(f"Unknown decision policy: {policy}")

        neural_label = str(neural_result.predicted_label).upper()
        neural_conf = float(neural_result.confidence)
        sym_label = str(symbolic_result.primary_conclusion_value).upper()
        target_key = symbolic_result.primary_conclusion_key

        target_rules = [
            r
            for r in symbolic_result.matched_rules
            if r["conclusion_key"] == target_key
        ]
        top_priority = max((int(r["priority"]) for r in target_rules), default=0)

        contradictions: list[str] = []
        for c in symbolic_result.conflicts:
            contradictions.append(
                f"Symbolic conflict on {c['conclusion_key']}: {', '.join(c['conflicting_values'])} ({c['resolution']})"
            )

        if sym_label != "INDETERMINATE" and sym_label != neural_label:
            contradictions.append(
                f"Neural model predicted '{neural_label}' ({neural_conf:.1%} confidence), while symbolic rule(s) inferred '{sym_label}' (max priority {top_priority})."
            )

        # Check auxiliary audit flags from symbolic derived facts
        audit_flag = symbolic_result.derived_facts.get("audit_flag")
        if audit_flag:
            contradictions.append(f"Auxiliary symbolic guardrail triggered: audit_flag = {audit_flag}")

        if sym_label == "INDETERMINATE":
            return DecisionPolicyResult(
                final_decision=neural_label,
                policy_used=policy,
                agreement_status="NEURAL_FALLBACK",
                contradictory_facts=contradictions,
                resolution_notes=(
                    f"No symbolic rule matched '{target_key}'; hybrid decision adopts neural prediction '{neural_label}' ({neural_conf:.1%})."
                ),
            )

        if sym_label == neural_label:
            return DecisionPolicyResult(
                final_decision=neural_label,
                policy_used=policy,
                agreement_status="AGREEMENT",
                contradictory_facts=contradictions,
                resolution_notes=(
                    f"Neural prediction '{neural_label}' ({neural_conf:.1%}) and symbolic inference '{sym_label}' align."
                ),
            )

        # Disagreement resolution based on selected policy
        if policy == "symbolic_override":
            return DecisionPolicyResult(
                final_decision=sym_label,
                policy_used=policy,
                agreement_status="SYMBOLIC_OVERRIDE",
                contradictory_facts=contradictions,
                resolution_notes=(
                    f"Policy 'symbolic_override' enforced symbolic verdict '{sym_label}' over neural '{neural_label}' ({neural_conf:.1%})."
                ),
            )

        if policy == "neural_primary":
            if top_priority >= 90:
                return DecisionPolicyResult(
                    final_decision=sym_label,
                    policy_used=policy,
                    agreement_status="SYMBOLIC_OVERRIDE",
                    contradictory_facts=contradictions,
                    resolution_notes=(
                        f"Critical symbolic veto (priority {top_priority} >= 90) overrode neural prediction '{neural_label}' -> '{sym_label}'."
                    ),
                )
            return DecisionPolicyResult(
                final_decision=neural_label,
                policy_used=policy,
                agreement_status="NEURAL_FALLBACK",
                contradictory_facts=contradictions,
                resolution_notes=(
                    f"Policy 'neural_primary' retained '{neural_label}' ({neural_conf:.1%}) because symbolic priority ({top_priority}) < 90."
                ),
            )

        if policy == "consensus_strict":
            return DecisionPolicyResult(
                final_decision="REVIEW_REQUIRED",
                policy_used=policy,
                agreement_status="CONFLICT_ESCALATED",
                contradictory_facts=contradictions,
                resolution_notes=(
                    f"Strict consensus failed: neural='{neural_label}' vs symbolic='{sym_label}'. Escalated to REVIEW_REQUIRED."
                ),
            )

        # Default: confidence_weighted
        if top_priority >= 80 or neural_conf < confidence_threshold:
            return DecisionPolicyResult(
                final_decision=sym_label,
                policy_used=policy,
                agreement_status="SYMBOLIC_OVERRIDE",
                contradictory_facts=contradictions,
                resolution_notes=(
                    f"Confidence-weighted arbitration selected symbolic '{sym_label}' "
                    f"(rule priority={top_priority}, neural confidence={neural_conf:.1%}, threshold={confidence_threshold:.1%})."
                ),
            )

        return DecisionPolicyResult(
            final_decision=neural_label,
            policy_used=policy,
            agreement_status="NEURAL_FALLBACK",
            contradictory_facts=contradictions,
            resolution_notes=(
                f"Confidence-weighted arbitration retained high-confidence neural '{neural_label}' ({neural_conf:.1%}) over priority-{top_priority} symbolic rule."
            ),
        )
