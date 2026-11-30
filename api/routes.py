"""Validated FastAPI REST endpoints for neuro.gen intelligence engines."""

from __future__ import annotations

import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from api.authentication import require_api_key
from core.hybrid_engine import HybridEngine
from core.neural_engine import NeuralEngine
from core.rule_manager import RuleManager
from core.symbolic_engine import SymbolicEngine
from database.db import get_db

router = APIRouter(prefix="/api/v1", tags=["neuro.gen"])


class NeuralPredictRequest(BaseModel):
    model_name: Optional[str] = Field(default=None, description="Registered model name. Uses latest trained model if omitted.")
    features: dict[str, Any] = Field(..., min_length=1, description="Feature key-value payload.")


class NeuralPredictResponse(BaseModel):
    model_name: str
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    inference_time_ms: float


class SymbolicInferRequest(BaseModel):
    facts: dict[str, Any] = Field(..., min_length=1, description="Input logical facts dictionary.")
    target_key: str = Field(default="risk_level", description="Primary conclusion key to resolve.")


class SymbolicInferResponse(BaseModel):
    primary_conclusion_key: str
    primary_conclusion_value: str
    matched_rules: list[dict[str, Any]]
    supporting_facts: list[str]
    conflicts: list[dict[str, Any]]
    reasoning_trace: list[dict[str, Any]]
    explanation: str


class HybridAnalyzeRequest(BaseModel):
    model_name: Optional[str] = Field(default=None, description="Registered model name. Uses latest trained model if omitted.")
    features: dict[str, Any] = Field(..., min_length=1, description="Input features and facts.")
    policy: str = Field(default="confidence_weighted", description="Decision policy name.")
    confidence_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    persist: bool = Field(default=True, description="Whether to persist decision explanation to SQLite.")


class HybridAnalyzeResponse(BaseModel):
    prediction_id: Optional[int]
    model_name: str
    neural_prediction: str
    neural_confidence: float
    symbolic_prediction: str
    hybrid_decision: str
    agreement_status: str
    matched_rules: list[dict[str, Any]]
    supporting_facts: list[str]
    contradictory_facts: list[str]
    explanation: str
    total_latency_ms: float


class ExperimentCreateRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    experiment_type: str = Field(default="hybrid_benchmark", min_length=2, max_length=60)
    dataset_name: str = Field(default="sample_data.csv")
    model_name: str = Field(default="neurogen_tabular_mlp")
    decision_policy: str = Field(default="confidence_weighted")
    neural_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    hybrid_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    symbolic_rule_count: int = Field(default=0, ge=0)
    notes: str = Field(default="", max_length=1000)


def _load_target_model(model_name: Optional[str]) -> tuple[str, dict[str, Any]]:
    db = get_db()
    neural = NeuralEngine()
    if model_name:
        rec = db.get_model(model_name)
        if not rec:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Model '{model_name}' not found.")
        return rec["name"], neural.load_model(rec["artifact_path"])

    models = db.list_models()
    if not models:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No trained models are registered yet. Train a model in the Neural Engine first.",
        )
    latest = models[0]
    return latest["name"], neural.load_model(latest["artifact_path"])


@router.get("/health")
async def health_check() -> dict[str, Any]:
    """Public health check reporting database and engine readiness."""
    db = get_db()
    summary = db.get_dashboard_summary()
    return {
        "status": "healthy",
        "service": "neuro.gen",
        "database_connected": True,
        "summary": summary,
    }


@router.post("/neural/predict", response_model=NeuralPredictResponse)
async def neural_predict(
    payload: NeuralPredictRequest,
    _auth: dict[str, Any] = Depends(require_api_key),
) -> NeuralPredictResponse:
    resolved_name, bundle = _load_target_model(payload.model_name)
    neural = NeuralEngine()
    res = neural.predict_single(bundle, payload.features)
    return NeuralPredictResponse(
        model_name=resolved_name,
        predicted_label=res.predicted_label,
        confidence=res.confidence,
        probabilities=res.probabilities,
        inference_time_ms=res.inference_time_ms,
    )


@router.post("/symbolic/infer", response_model=SymbolicInferResponse)
async def symbolic_infer(
    payload: SymbolicInferRequest,
    _auth: dict[str, Any] = Depends(require_api_key),
) -> SymbolicInferResponse:
    db = get_db()
    rule_mgr = RuleManager(db)
    sym = SymbolicEngine(target_key=payload.target_key)
    rules = rule_mgr.load_rules(enabled_only=True)
    res = sym.infer(facts=payload.facts, rules=rules, target_key=payload.target_key)
    return SymbolicInferResponse(
        primary_conclusion_key=res.primary_conclusion_key,
        primary_conclusion_value=res.primary_conclusion_value,
        matched_rules=res.matched_rules,
        supporting_facts=res.supporting_facts,
        conflicts=res.conflicts,
        reasoning_trace=res.reasoning_trace,
        explanation=res.explanation,
    )


@router.post("/hybrid/analyze", response_model=HybridAnalyzeResponse)
async def hybrid_analyze(
    payload: HybridAnalyzeRequest,
    _auth: dict[str, Any] = Depends(require_api_key),
) -> HybridAnalyzeResponse:
    resolved_name, bundle = _load_target_model(payload.model_name)
    hybrid = HybridEngine()
    try:
        res = hybrid.analyze_record(
            input_data=payload.features,
            model_bundle=bundle,
            policy=payload.policy,
            confidence_threshold=payload.confidence_threshold,
            persist=payload.persist,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return HybridAnalyzeResponse(
        prediction_id=res.prediction_id,
        model_name=resolved_name,
        neural_prediction=res.neural_result.predicted_label,
        neural_confidence=res.neural_result.confidence,
        symbolic_prediction=res.symbolic_result.primary_conclusion_value,
        hybrid_decision=res.policy_result.final_decision,
        agreement_status=res.policy_result.agreement_status,
        matched_rules=res.symbolic_result.matched_rules,
        supporting_facts=res.symbolic_result.supporting_facts,
        contradictory_facts=res.policy_result.contradictory_facts,
        explanation=res.explanation_text,
        total_latency_ms=res.total_latency_ms,
    )


@router.get("/experiments")
async def list_experiments(
    limit: int = 50,
    _auth: dict[str, Any] = Depends(require_api_key),
) -> dict[str, Any]:
    db = get_db()
    rows = db.list_experiments(limit=max(1, min(limit, 200)))
    for row in rows:
        row["metrics"] = json.loads(row.pop("metrics_json", "{}") or "{}")
    return {"count": len(rows), "experiments": rows}


@router.post("/experiments", status_code=status.HTTP_201_CREATED)
async def create_experiment(
    payload: ExperimentCreateRequest,
    _auth: dict[str, Any] = Depends(require_api_key),
) -> dict[str, Any]:
    db = get_db()
    exp_id = db.create_experiment(
        name=payload.name,
        experiment_type=payload.experiment_type,
        dataset_name=payload.dataset_name,
        model_name=payload.model_name,
        decision_policy=payload.decision_policy,
        neural_accuracy=payload.neural_accuracy,
        hybrid_accuracy=payload.hybrid_accuracy,
        symbolic_rule_count=payload.symbolic_rule_count,
        notes=payload.notes,
    )
    return {"id": exp_id, "status": "created", "name": payload.name}
