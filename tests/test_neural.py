"""Unit and integration tests for the Neural Engine (PyTorch & Scikit-learn)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from config.settings import BASE_DIR
from core.neural_engine import NeuralEngine


class TestNeuralEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.engine = NeuralEngine(models_dir=Path(self.tmp_dir.name))
        self.df = pd.read_csv(BASE_DIR / "datasets" / "sample_data.csv")
        self.features = [c for c in self.df.columns if c not in {"transaction_id", "risk_level"}]

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_pytorch_tabular_mlp_train_save_load_predict(self) -> None:
        res = self.engine.train(
            df=self.df,
            target_column="risk_level",
            feature_columns=self.features,
            algorithm="PyTorch TabularMLP",
            model_name="test_mlp",
            epochs=12,
        )
        self.assertGreater(res.accuracy, 0.55)
        self.assertEqual(len(res.loss_history), 12)
        self.assertTrue(Path(res.artifact_path).exists())

        loaded = self.engine.load_model("test_mlp")
        pred = self.engine.predict_single(
            loaded,
            {
                "transaction_amount": 75000.0,
                "location_mismatch": "true",
                "unusual_activity": "true",
                "velocity_score": 0.91,
                "account_age_days": 15,
                "device_trust_score": 0.21,
                "channel": "wire_desk",
                "merchant_category": "crypto_exchange",
                "prior_alerts": 4,
            },
        )
        self.assertIn(pred.predicted_label, res.class_labels)
        self.assertAlmostEqual(sum(pred.probabilities.values()), 1.0, places=2)

    def test_random_forest_classifier(self) -> None:
        res = self.engine.train(
            df=self.df,
            target_column="risk_level",
            feature_columns=self.features,
            algorithm="RandomForestClassifier",
            model_name="test_rf",
        )
        self.assertGreater(res.f1, 0.6)
        self.assertEqual(len(res.confusion_matrix), len(res.class_labels))


if __name__ == "__main__":
    unittest.main()
