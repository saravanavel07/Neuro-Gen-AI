"""Integration tests for the Hybrid Intelligence Engine, Decision Policies, and API Authentication."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from api.authentication import generate_api_key, verify_raw_api_key
from config.settings import BASE_DIR
from core.decision_engine import DecisionEngine
from core.hybrid_engine import HybridEngine
from core.neural_engine import NeuralEngine
from core.rule_manager import RuleManager
from core.symbolic_engine import SymbolicEngine
from database.db import DatabaseManager


class TestHybridEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(Path(self.tmp_dir.name) / "test_hybrid.db")
        self.neural = NeuralEngine(models_dir=Path(self.tmp_dir.name) / "models")
        self.hybrid = HybridEngine(
            neural_engine=self.neural,
            symbolic_engine=SymbolicEngine(),
            decision_engine=DecisionEngine(),
            rule_manager=RuleManager(self.db),
            db=self.db,
        )
        self.df = pd.read_csv(BASE_DIR / "datasets" / "sample_data.csv")
        self.features = [c for c in self.df.columns if c not in {"transaction_id", "risk_level"}]

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_end_to_end_hybrid_analysis_and_audit_persistence(self) -> None:
        train_res = self.neural.train(
            df=self.df,
            target_column="risk_level",
            feature_columns=self.features,
            algorithm="PyTorch TabularMLP",
            model_name="hybrid_test_mlp",
            epochs=10,
        )

        payload = {
            "transaction_amount": 68000.0,
            "location_mismatch": "true",
            "unusual_activity": "true",
            "velocity_score": 0.85,
            "account_age_days": 18,
            "device_trust_score": 0.25,
            "channel": "wire_desk",
            "merchant_category": "crypto_exchange",
            "prior_alerts": 3,
        }
        analysis = self.hybrid.analyze_record(
            input_data=payload,
            model_bundle=train_res.bundle,
            policy="symbolic_override",
            persist=True,
        )
        self.assertEqual(analysis.symbolic_result.primary_conclusion_value, "HIGH")
        self.assertEqual(analysis.policy_result.final_decision, "HIGH")
        self.assertIsNotNone(analysis.prediction_id)

        explanations = self.db.list_decision_explanations(limit=10)
        self.assertEqual(len(explanations), 1)
        self.assertEqual(explanations[0]["hybrid_decision"], "HIGH")

    def test_api_key_generation_and_verification(self) -> None:
        created = generate_api_key("pytest-key", db=self.db)
        raw_key = created["api_key"]
        self.assertTrue(raw_key.startswith("ng_live_"))

        verified = verify_raw_api_key(raw_key, db=self.db)
        self.assertIsNotNone(verified)
        self.assertEqual(verified["key_name"], "pytest-key")

        self.db.revoke_api_key(created["id"])
        self.assertIsNone(verify_raw_api_key(raw_key, db=self.db))


if __name__ == "__main__":
    unittest.main()
