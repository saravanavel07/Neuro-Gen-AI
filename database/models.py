"""Typed data models corresponding to neuro.gen SQLite tables."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class UserRecord:
    id: Optional[int]
    username: str
    email: str
    role: str = "researcher"
    created_at: str = ""


@dataclass
class DatasetRecord:
    id: Optional[int]
    name: str
    file_path: str
    row_count: int
    column_count: int
    columns_json: str
    missing_values_count: int
    duplicate_rows_count: int
    target_column: str = ""
    description: str = ""
    created_at: str = ""


@dataclass
class ModelRecord:
    id: Optional[int]
    name: str
    algorithm: str
    dataset_name: str
    target_column: str
    feature_columns_json: str
    artifact_path: str
    accuracy: float
    precision_score: float
    recall_score: float
    f1_score: float
    roc_auc: Optional[float]
    training_time_sec: float
    inference_time_ms: float
    loss_history_json: str
    confusion_matrix_json: str
    class_labels_json: str
    created_at: str = ""


@dataclass
class SymbolicRuleRecord:
    id: Optional[int]
    name: str
    rule_text: str
    conditions_json: str
    logical_operator: str
    conclusion_key: str
    conclusion_value: str
    priority: int = 50
    enabled: bool = True
    description: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass
class KGEntityRecord:
    id: Optional[int]
    name: str
    entity_type: str
    properties_json: str = "{}"
    description: str = ""
    created_at: str = ""


@dataclass
class KGRelationshipRecord:
    id: Optional[int]
    source_id: int
    target_id: int
    relation_type: str
    weight: float = 1.0
    properties_json: str = "{}"
    created_at: str = ""


@dataclass
class ExperimentRecord:
    id: Optional[int]
    name: str
    experiment_type: str
    dataset_name: str
    model_name: str
    decision_policy: str
    neural_accuracy: Optional[float]
    hybrid_accuracy: Optional[float]
    symbolic_rule_count: int
    status: str = "completed"
    is_sample: bool = False
    metrics_json: str = "{}"
    notes: str = ""
    created_at: str = ""


@dataclass
class PredictionRecord:
    id: Optional[int]
    experiment_id: Optional[int]
    model_name: str
    input_json: str
    neural_prediction: str
    neural_confidence: float
    symbolic_prediction: str
    hybrid_prediction: str
    decision_policy: str
    inference_time_ms: float
    is_sample: bool = False
    created_at: str = ""


@dataclass
class DecisionExplanationRecord:
    id: Optional[int]
    prediction_id: int
    input_json: str
    neural_prediction: str
    model_confidence: float
    matched_rules_json: str
    supporting_facts_json: str
    contradictory_facts_json: str
    hybrid_decision: str
    explanation_text: str
    reasoning_trace_json: str
    created_at: str = ""


@dataclass
class APIKeyRecord:
    id: Optional[int]
    key_name: str
    key_prefix: str
    key_hash: str
    role: str = "api_client"
    is_active: bool = True
    created_at: str = ""
    last_used_at: Optional[str] = None


def row_to_dict(row: Any) -> dict[str, Any]:
    """Convert a sqlite3.Row to a plain dictionary."""
    return dict(row) if row is not None else {}
