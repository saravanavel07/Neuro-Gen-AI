"""SQLite database manager with schema initialization, validation, and parameterized queries."""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from config.settings import get_settings

logger = logging.getLogger("neurogen.database")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    email TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL DEFAULT 'researcher',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    file_path TEXT NOT NULL,
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    column_count INTEGER NOT NULL CHECK (column_count >= 0),
    columns_json TEXT NOT NULL,
    missing_values_count INTEGER NOT NULL DEFAULT 0,
    duplicate_rows_count INTEGER NOT NULL DEFAULT 0,
    target_column TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    algorithm TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    target_column TEXT NOT NULL,
    feature_columns_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    accuracy REAL NOT NULL,
    precision_score REAL NOT NULL,
    recall_score REAL NOT NULL,
    f1_score REAL NOT NULL,
    roc_auc REAL,
    training_time_sec REAL NOT NULL DEFAULT 0.0,
    inference_time_ms REAL NOT NULL DEFAULT 0.0,
    loss_history_json TEXT NOT NULL DEFAULT '[]',
    confusion_matrix_json TEXT NOT NULL DEFAULT '[]',
    class_labels_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS symbolic_rules (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    rule_text TEXT NOT NULL,
    conditions_json TEXT NOT NULL,
    logical_operator TEXT NOT NULL DEFAULT 'AND' CHECK (logical_operator IN ('AND', 'OR')),
    conclusion_key TEXT NOT NULL,
    conclusion_value TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 50 CHECK (priority >= 1 AND priority <= 100),
    enabled INTEGER NOT NULL DEFAULT 1,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_graph_entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    entity_type TEXT NOT NULL,
    properties_json TEXT NOT NULL DEFAULT '{}',
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_graph_relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL,
    target_id INTEGER NOT NULL,
    relation_type TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    properties_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (source_id) REFERENCES knowledge_graph_entities(id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES knowledge_graph_entities(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    experiment_type TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    decision_policy TEXT NOT NULL DEFAULT 'confidence_weighted',
    neural_accuracy REAL,
    hybrid_accuracy REAL,
    symbolic_rule_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'completed',
    is_sample INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER,
    model_name TEXT NOT NULL,
    input_json TEXT NOT NULL,
    neural_prediction TEXT NOT NULL,
    neural_confidence REAL NOT NULL,
    symbolic_prediction TEXT NOT NULL,
    hybrid_prediction TEXT NOT NULL,
    decision_policy TEXT NOT NULL,
    inference_time_ms REAL NOT NULL DEFAULT 0.0,
    is_sample INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS decision_explanations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL,
    input_json TEXT NOT NULL,
    neural_prediction TEXT NOT NULL,
    model_confidence REAL NOT NULL,
    matched_rules_json TEXT NOT NULL,
    supporting_facts_json TEXT NOT NULL,
    contradictory_facts_json TEXT NOT NULL,
    hybrid_decision TEXT NOT NULL,
    explanation_text TEXT NOT NULL,
    reasoning_trace_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key_name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL DEFAULT 'api_client',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    last_used_at TEXT
);
"""


class DatabaseManager:
    """Thread-safe parameterized SQLite persistence manager for neuro.gen."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.db_path = Path(db_path) if db_path else settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()
        self.seed_initial_data()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)

    def seed_initial_data(self) -> None:
        """Seed baseline rules, ontology nodes, and sample dataset metadata if empty."""
        now = _utc_now()
        with self.connection() as conn:
            user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if user_count == 0:
                conn.execute(
                    "INSERT INTO users (username, email, role, created_at) VALUES (?, ?, ?, ?)",
                    ("lead_researcher", "research@neurogen.local", "admin", now),
                )

            rule_count = conn.execute("SELECT COUNT(*) FROM symbolic_rules").fetchone()[0]
            if rule_count == 0:
                default_rules = [
                    (
                        "High-Value Location & Activity Risk",
                        "IF transaction_amount > 50000 AND location_mismatch = true AND unusual_activity = true THEN risk_level = HIGH",
                        json.dumps([
                            {"field": "transaction_amount", "op": ">", "value": 50000},
                            {"field": "location_mismatch", "op": "==", "value": True},
                            {"field": "unusual_activity", "op": "==", "value": True},
                        ]),
                        "AND",
                        "risk_level",
                        "HIGH",
                        95,
                        1,
                        "Flags high-value transactions exhibiting both geographic mismatch and anomalous behavioral velocity.",
                    ),
                    (
                        "Velocity Burst New Account Escalation",
                        "IF velocity_score > 0.78 AND account_age_days < 60 AND device_trust_score < 0.45 THEN risk_level = HIGH",
                        json.dumps([
                            {"field": "velocity_score", "op": ">", "value": 0.78},
                            {"field": "account_age_days", "op": "<", "value": 60},
                            {"field": "device_trust_score", "op": "<", "value": 0.45},
                        ]),
                        "AND",
                        "risk_level",
                        "HIGH",
                        90,
                        1,
                        "Detects newly created accounts generating rapid transactions from low-trust devices.",
                    ),
                    (
                        "Prior Alerts Elevated Scrutiny",
                        "IF prior_alerts >= 2 OR velocity_score > 0.65 THEN risk_level = MEDIUM",
                        json.dumps([
                            {"field": "prior_alerts", "op": ">=", "value": 2},
                            {"field": "velocity_score", "op": ">", "value": 0.65},
                        ]),
                        "OR",
                        "risk_level",
                        "MEDIUM",
                        70,
                        1,
                        "Elevates accounts with prior compliance alerts or sustained elevated velocity to medium risk.",
                    ),
                    (
                        "Trusted Established Account Guardrail",
                        "IF account_age_days > 365 AND device_trust_score >= 0.80 AND location_mismatch = false AND prior_alerts == 0 THEN risk_level = LOW",
                        json.dumps([
                            {"field": "account_age_days", "op": ">", "value": 365},
                            {"field": "device_trust_score", "op": ">=", "value": 0.80},
                            {"field": "location_mismatch", "op": "==", "value": False},
                            {"field": "prior_alerts", "op": "==", "value": 0},
                        ]),
                        "AND",
                        "risk_level",
                        "LOW",
                        65,
                        1,
                        "Recognizes established, verified accounts with clean historical baselines.",
                    ),
                    (
                        "Low Neural Confidence Escalation",
                        "IF neural_confidence < 0.60 AND transaction_amount > 25000 THEN audit_flag = MANUAL_REVIEW",
                        json.dumps([
                            {"field": "neural_confidence", "op": "<", "value": 0.60},
                            {"field": "transaction_amount", "op": ">", "value": 25000},
                        ]),
                        "AND",
                        "audit_flag",
                        "MANUAL_REVIEW",
                        85,
                        1,
                        "Demonstrates neuro-symbolic coupling by inspecting neural softmax uncertainty on material transfers.",
                    ),
                ]
                conn.executemany(
                    """
                    INSERT INTO symbolic_rules
                    (name, rule_text, conditions_json, logical_operator, conclusion_key, conclusion_value, priority, enabled, description, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(*r, now, now) for r in default_rules],
                )

            kg_count = conn.execute("SELECT COUNT(*) FROM knowledge_graph_entities").fetchone()[0]
            if kg_count == 0:
                entities = [
                    ("TransactionEvent", "Entity", '{"domain": "telemetry"}', "Core behavioral transaction record"),
                    ("transaction_amount", "Fact", '{"unit": "USD", "type": "float"}', "Monetary magnitude of event"),
                    ("location_mismatch", "Fact", '{"type": "boolean"}', "IP/geolocation divergence flag"),
                    ("unusual_activity", "Fact", '{"type": "boolean"}', "Behavioral anomaly signal"),
                    ("velocity_score", "Fact", '{"range": [0, 1]}', "Normalized temporal burst frequency"),
                    ("device_trust_score", "Fact", '{"range": [0, 1]}', "Hardware & session attestation score"),
                    ("NeuralClassifier", "Model", '{"architecture": "TabularMLP"}', "Learned latent feature representation"),
                    ("SymbolicReasoner", "RuleEngine", '{"mode": "forward_chaining"}', "Deterministic IF-THEN logic engine"),
                    ("Rule_HighRisk_Geo", "Rule", '{"priority": 95}', "High-value + location mismatch + unusual activity"),
                    ("Rule_LowTrust_Velocity", "Rule", '{"priority": 90}', "New account + high velocity + low trust"),
                    ("HybridDecision", "Inference", '{"output": "risk_level"}', "Conflict-resolved neuro-symbolic verdict"),
                    ("RiskLevel_HIGH", "Outcome", '{"severity": 3}', "Escalated high-risk classification"),
                    ("RiskLevel_MEDIUM", "Outcome", '{"severity": 2}', "Moderated medium-risk classification"),
                    ("RiskLevel_LOW", "Outcome", '{"severity": 1}', "Cleared low-risk classification"),
                ]
                conn.executemany(
                    """
                    INSERT INTO knowledge_graph_entities
                    (name, entity_type, properties_json, description, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    [(*e, now) for e in entities],
                )
                name_to_id = {
                    row["name"]: row["id"]
                    for row in conn.execute("SELECT id, name FROM knowledge_graph_entities").fetchall()
                }
                rels = [
                    ("TransactionEvent", "transaction_amount", "HAS_SIGNAL", 1.0),
                    ("TransactionEvent", "location_mismatch", "HAS_SIGNAL", 1.0),
                    ("TransactionEvent", "unusual_activity", "HAS_SIGNAL", 1.0),
                    ("TransactionEvent", "velocity_score", "HAS_SIGNAL", 0.9),
                    ("TransactionEvent", "device_trust_score", "HAS_SIGNAL", 0.9),
                    ("TransactionEvent", "NeuralClassifier", "FEEDS_INTO", 1.0),
                    ("transaction_amount", "Rule_HighRisk_Geo", "TRIGGERS", 0.95),
                    ("location_mismatch", "Rule_HighRisk_Geo", "TRIGGERS", 0.95),
                    ("unusual_activity", "Rule_HighRisk_Geo", "TRIGGERS", 0.95),
                    ("velocity_score", "Rule_LowTrust_Velocity", "TRIGGERS", 0.90),
                    ("device_trust_score", "Rule_LowTrust_Velocity", "TRIGGERS", 0.90),
                    ("Rule_HighRisk_Geo", "SymbolicReasoner", "EVALUATED_BY", 1.0),
                    ("Rule_LowTrust_Velocity", "SymbolicReasoner", "EVALUATED_BY", 1.0),
                    ("NeuralClassifier", "HybridDecision", "CONTRIBUTES_TO", 0.85),
                    ("SymbolicReasoner", "HybridDecision", "CONSTRAINS", 1.0),
                    ("HybridDecision", "RiskLevel_HIGH", "INFERS", 1.0),
                    ("HybridDecision", "RiskLevel_MEDIUM", "INFERS", 0.7),
                    ("HybridDecision", "RiskLevel_LOW", "INFERS", 0.6),
                ]
                conn.executemany(
                    """
                    INSERT INTO knowledge_graph_relationships
                    (source_id, target_id, relation_type, weight, properties_json, created_at)
                    VALUES (?, ?, ?, ?, '{}', ?)
                    """,
                    [(name_to_id[s], name_to_id[t], rel, w, now) for s, t, rel, w in rels],
                )

            # Register sample_data.csv metadata if file exists and not yet registered
            settings = get_settings()
            sample_csv = settings.datasets_dir / "sample_data.csv"
            ds_count = conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
            if ds_count == 0 and sample_csv.exists():
                import csv

                with sample_csv.open("r", encoding="utf-8") as fh:
                    reader = csv.reader(fh)
                    header = next(reader, [])
                    rows_data = list(reader)
                missing_cnt = sum(1 for r in rows_data for cell in r if cell == "")
                seen = set()
                dup_cnt = 0
                for r in rows_data:
                    t = tuple(r)
                    if t in seen:
                        dup_cnt += 1
                    seen.add(t)
                conn.execute(
                    """
                    INSERT INTO datasets
                    (name, file_path, row_count, column_count, columns_json, missing_values_count, duplicate_rows_count, target_column, description, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "sample_data.csv",
                        str(sample_csv),
                        len(rows_data),
                        len(header),
                        json.dumps(header),
                        missing_cnt,
                        dup_cnt,
                        "risk_level",
                        "Built-in neuro-symbolic behavioral risk benchmark dataset (240 records).",
                        now,
                    ),
                )

    # ---- Datasets CRUD ----
    def register_dataset(
        self,
        name: str,
        file_path: str,
        row_count: int,
        column_count: int,
        columns: list[str],
        missing_values_count: int,
        duplicate_rows_count: int,
        target_column: str = "",
        description: str = "",
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO datasets
                (name, file_path, row_count, column_count, columns_json, missing_values_count, duplicate_rows_count, target_column, description, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    file_path=excluded.file_path,
                    row_count=excluded.row_count,
                    column_count=excluded.column_count,
                    columns_json=excluded.columns_json,
                    missing_values_count=excluded.missing_values_count,
                    duplicate_rows_count=excluded.duplicate_rows_count,
                    target_column=excluded.target_column,
                    description=excluded.description
                """,
                (
                    name,
                    file_path,
                    row_count,
                    column_count,
                    json.dumps(columns),
                    missing_values_count,
                    duplicate_rows_count,
                    target_column,
                    description,
                    now,
                ),
            )
            row = conn.execute("SELECT id FROM datasets WHERE name = ?", (name,)).fetchone()
            return int(row["id"])

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_dataset(self, name: str) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM datasets WHERE name = ?", (name,)).fetchone()
            return dict(row) if row else None

    def delete_dataset(self, dataset_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))

    # ---- Models CRUD ----
    def save_model_record(
        self,
        name: str,
        algorithm: str,
        dataset_name: str,
        target_column: str,
        feature_columns: list[str],
        artifact_path: str,
        accuracy: float,
        precision_score: float,
        recall_score: float,
        f1_score: float,
        roc_auc: Optional[float],
        training_time_sec: float,
        inference_time_ms: float,
        loss_history: list[dict[str, Any]],
        confusion_matrix: list[list[int]],
        class_labels: list[str],
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO models
                (name, algorithm, dataset_name, target_column, feature_columns_json, artifact_path,
                 accuracy, precision_score, recall_score, f1_score, roc_auc,
                 training_time_sec, inference_time_ms, loss_history_json, confusion_matrix_json, class_labels_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    algorithm=excluded.algorithm,
                    dataset_name=excluded.dataset_name,
                    target_column=excluded.target_column,
                    feature_columns_json=excluded.feature_columns_json,
                    artifact_path=excluded.artifact_path,
                    accuracy=excluded.accuracy,
                    precision_score=excluded.precision_score,
                    recall_score=excluded.recall_score,
                    f1_score=excluded.f1_score,
                    roc_auc=excluded.roc_auc,
                    training_time_sec=excluded.training_time_sec,
                    inference_time_ms=excluded.inference_time_ms,
                    loss_history_json=excluded.loss_history_json,
                    confusion_matrix_json=excluded.confusion_matrix_json,
                    class_labels_json=excluded.class_labels_json,
                    created_at=excluded.created_at
                """,
                (
                    name,
                    algorithm,
                    dataset_name,
                    target_column,
                    json.dumps(feature_columns),
                    artifact_path,
                    float(accuracy),
                    float(precision_score),
                    float(recall_score),
                    float(f1_score),
                    float(roc_auc) if roc_auc is not None else None,
                    float(training_time_sec),
                    float(inference_time_ms),
                    json.dumps(loss_history),
                    json.dumps(confusion_matrix),
                    json.dumps(class_labels),
                    now,
                ),
            )
            row = conn.execute("SELECT id FROM models WHERE name = ?", (name,)).fetchone()
            return int(row["id"])

    def list_models(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_model(self, name: str) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone()
            return dict(row) if row else None

    # ---- Symbolic Rules CRUD ----
    def list_rules(self, enabled_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM symbolic_rules"
        if enabled_only:
            query += " WHERE enabled = 1"
        query += " ORDER BY priority DESC, id ASC"
        with self.connection() as conn:
            rows = conn.execute(query).fetchall()
            return [dict(r) for r in rows]

    def create_rule(
        self,
        name: str,
        rule_text: str,
        conditions: list[dict[str, Any]],
        logical_operator: str,
        conclusion_key: str,
        conclusion_value: str,
        priority: int = 50,
        enabled: bool = True,
        description: str = "",
    ) -> int:
        now = _utc_now()
        op = logical_operator.upper()
        if op not in {"AND", "OR"}:
            raise ValueError("logical_operator must be 'AND' or 'OR'.")
        prio = max(1, min(100, int(priority)))
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO symbolic_rules
                (name, rule_text, conditions_json, logical_operator, conclusion_key, conclusion_value,
                 priority, enabled, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    rule_text.strip(),
                    json.dumps(conditions),
                    op,
                    conclusion_key.strip(),
                    str(conclusion_value).strip(),
                    prio,
                    1 if enabled else 0,
                    description.strip(),
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def update_rule(
        self,
        rule_id: int,
        name: str,
        rule_text: str,
        conditions: list[dict[str, Any]],
        logical_operator: str,
        conclusion_key: str,
        conclusion_value: str,
        priority: int,
        enabled: bool,
        description: str = "",
    ) -> None:
        now = _utc_now()
        op = logical_operator.upper()
        if op not in {"AND", "OR"}:
            raise ValueError("logical_operator must be 'AND' or 'OR'.")
        prio = max(1, min(100, int(priority)))
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE symbolic_rules
                SET name=?, rule_text=?, conditions_json=?, logical_operator=?,
                    conclusion_key=?, conclusion_value=?, priority=?, enabled=?,
                    description=?, updated_at=?
                WHERE id=?
                """,
                (
                    name.strip(),
                    rule_text.strip(),
                    json.dumps(conditions),
                    op,
                    conclusion_key.strip(),
                    str(conclusion_value).strip(),
                    prio,
                    1 if enabled else 0,
                    description.strip(),
                    now,
                    rule_id,
                ),
            )

    def delete_rule(self, rule_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM symbolic_rules WHERE id = ?", (rule_id,))

    # ---- Knowledge Graph CRUD ----
    def list_kg_entities(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_graph_entities ORDER BY entity_type, name"
            ).fetchall()
            return [dict(r) for r in rows]

    def create_kg_entity(
        self, name: str, entity_type: str, properties: dict[str, Any] | None = None, description: str = ""
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO knowledge_graph_entities (name, entity_type, properties_json, description, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name.strip(), entity_type.strip(), json.dumps(properties or {}), description.strip(), now),
            )
            return int(cur.lastrowid)

    def update_kg_entity(
        self, entity_id: int, name: str, entity_type: str, properties: dict[str, Any] | None = None, description: str = ""
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE knowledge_graph_entities
                SET name=?, entity_type=?, properties_json=?, description=?
                WHERE id=?
                """,
                (name.strip(), entity_type.strip(), json.dumps(properties or {}), description.strip(), entity_id),
            )

    def delete_kg_entity(self, entity_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM knowledge_graph_entities WHERE id = ?", (entity_id,))

    def list_kg_relationships(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT r.*, s.name AS source_name, s.entity_type AS source_type,
                       t.name AS target_name, t.entity_type AS target_type
                FROM knowledge_graph_relationships r
                JOIN knowledge_graph_entities s ON r.source_id = s.id
                JOIN knowledge_graph_entities t ON r.target_id = t.id
                ORDER BY r.id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def create_kg_relationship(
        self, source_id: int, target_id: int, relation_type: str, weight: float = 1.0
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO knowledge_graph_relationships (source_id, target_id, relation_type, weight, properties_json, created_at)
                VALUES (?, ?, ?, ?, '{}', ?)
                """,
                (int(source_id), int(target_id), relation_type.strip(), float(weight), now),
            )
            return int(cur.lastrowid)

    def delete_kg_relationship(self, rel_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM knowledge_graph_relationships WHERE id = ?", (rel_id,))

    # ---- Experiments, Predictions & Explanations ----
    def create_experiment(
        self,
        name: str,
        experiment_type: str,
        dataset_name: str,
        model_name: str,
        decision_policy: str = "confidence_weighted",
        neural_accuracy: Optional[float] = None,
        hybrid_accuracy: Optional[float] = None,
        symbolic_rule_count: int = 0,
        status: str = "completed",
        is_sample: bool = False,
        metrics: Optional[dict[str, Any]] = None,
        notes: str = "",
    ) -> int:
        now = _utc_now()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO experiments
                (name, experiment_type, dataset_name, model_name, decision_policy,
                 neural_accuracy, hybrid_accuracy, symbolic_rule_count, status, is_sample,
                 metrics_json, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    experiment_type.strip(),
                    dataset_name.strip(),
                    model_name.strip(),
                    decision_policy.strip(),
                    float(neural_accuracy) if neural_accuracy is not None else None,
                    float(hybrid_accuracy) if hybrid_accuracy is not None else None,
                    int(symbolic_rule_count),
                    status.strip(),
                    1 if is_sample else 0,
                    json.dumps(metrics or {}),
                    notes.strip(),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_experiments(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def record_prediction_and_explanation(
        self,
        experiment_id: Optional[int],
        model_name: str,
        input_data: dict[str, Any],
        neural_prediction: str,
        neural_confidence: float,
        symbolic_prediction: str,
        hybrid_prediction: str,
        decision_policy: str,
        inference_time_ms: float,
        matched_rules: list[dict[str, Any]],
        supporting_facts: list[str],
        contradictory_facts: list[str],
        explanation_text: str,
        reasoning_trace: list[dict[str, Any]],
        is_sample: bool = False,
    ) -> int:
        now = _utc_now()
        input_json = json.dumps(input_data)
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions
                (experiment_id, model_name, input_json, neural_prediction, neural_confidence,
                 symbolic_prediction, hybrid_prediction, decision_policy, inference_time_ms, is_sample, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    model_name,
                    input_json,
                    str(neural_prediction),
                    float(neural_confidence),
                    str(symbolic_prediction),
                    str(hybrid_prediction),
                    decision_policy,
                    float(inference_time_ms),
                    1 if is_sample else 0,
                    now,
                ),
            )
            pred_id = int(cur.lastrowid)
            conn.execute(
                """
                INSERT INTO decision_explanations
                (prediction_id, input_json, neural_prediction, model_confidence,
                 matched_rules_json, supporting_facts_json, contradictory_facts_json,
                 hybrid_decision, explanation_text, reasoning_trace_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pred_id,
                    input_json,
                    str(neural_prediction),
                    float(neural_confidence),
                    json.dumps(matched_rules),
                    json.dumps(supporting_facts),
                    json.dumps(contradictory_facts),
                    str(hybrid_prediction),
                    explanation_text,
                    json.dumps(reasoning_trace),
                    now,
                ),
            )
            return pred_id

    def list_predictions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY created_at DESC, id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def list_decision_explanations(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT de.*, p.decision_policy, p.symbolic_prediction, p.model_name, p.inference_time_ms
                FROM decision_explanations de
                JOIN predictions p ON de.prediction_id = p.id
                ORDER BY de.created_at DESC, de.id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- API Keys ----
    def create_api_key_record(self, key_name: str, key_prefix: str, key_hash: str, role: str = "api_client") -> int:
        now = _utc_now()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO api_keys (key_name, key_prefix, key_hash, role, is_active, created_at)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (key_name.strip(), key_prefix, key_hash, role, now),
            )
            return int(cur.lastrowid)

    def list_api_keys(self) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT id, key_name, key_prefix, role, is_active, created_at, last_used_at FROM api_keys ORDER BY created_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_active_api_key_by_hash(self, key_hash: str) -> Optional[dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ? AND is_active = 1", (key_hash,)
            ).fetchone()
            return dict(row) if row else None

    def touch_api_key_usage(self, key_id: int) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE id = ?", (_utc_now(), key_id)
            )

    def revoke_api_key(self, key_id: int) -> None:
        with self.connection() as conn:
            conn.execute("UPDATE api_keys SET is_active = 0 WHERE id = ?", (key_id,))

    # ---- Dashboard Aggregations ----
    def get_dashboard_summary(self) -> dict[str, Any]:
        with self.connection() as conn:
            total_experiments = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
            total_models = conn.execute("SELECT COUNT(*) FROM models").fetchone()[0]
            total_datasets = conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
            total_rules = conn.execute("SELECT COUNT(*) FROM symbolic_rules WHERE enabled = 1").fetchone()[0]
            total_predictions = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            avg_acc_row = conn.execute("SELECT AVG(accuracy) FROM models").fetchone()[0]
            best_acc_row = conn.execute("SELECT MAX(accuracy) FROM models").fetchone()[0]
            return {
                "total_experiments": int(total_experiments),
                "active_models": int(total_models),
                "available_datasets": int(total_datasets),
                "active_rules": int(total_rules),
                "hybrid_decisions": int(total_predictions),
                "avg_neural_accuracy": float(avg_acc_row) if avg_acc_row is not None else None,
                "best_neural_accuracy": float(best_acc_row) if best_acc_row is not None else None,
            }


_DB_INSTANCE: Optional[DatabaseManager] = None


def get_db() -> DatabaseManager:
    """Return a singleton DatabaseManager for the configured SQLite database."""
    global _DB_INSTANCE
    settings = get_settings()
    if _DB_INSTANCE is None or _DB_INSTANCE.db_path != settings.db_path:
        _DB_INSTANCE = DatabaseManager(settings.db_path)
    return _DB_INSTANCE
