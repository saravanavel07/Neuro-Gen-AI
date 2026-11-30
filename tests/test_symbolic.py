"""Unit tests for the Symbolic Reasoning Engine, RuleManager, and SQLite rule persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.rule_manager import RuleManager
from core.symbolic_engine import SymbolicCondition, SymbolicEngine, SymbolicRule, parse_rule_text
from database.db import DatabaseManager


class TestSymbolicEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(Path(self.tmp_dir.name) / "test_sym.db")
        self.engine = SymbolicEngine(target_key="risk_level")
        self.rule_mgr = RuleManager(self.db)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_parse_rule_text_and_execution(self) -> None:
        rule_str = (
            "IF transaction_amount > 50000 AND location_mismatch = true "
            "AND unusual_activity = true THEN risk_level = HIGH"
        )
        conds, op, c_key, c_val = parse_rule_text(rule_str)
        self.assertEqual(op, "AND")
        self.assertEqual(c_key, "risk_level")
        self.assertEqual(c_val, "HIGH")
        self.assertEqual(len(conds), 3)

        rules = self.rule_mgr.load_rules(enabled_only=True)
        res = self.engine.infer(
            facts={
                "transaction_amount": 65000,
                "location_mismatch": True,
                "unusual_activity": True,
                "velocity_score": 0.4,
                "account_age_days": 200,
                "device_trust_score": 0.7,
                "prior_alerts": 0,
            },
            rules=rules,
        )
        self.assertEqual(res.primary_conclusion_value, "HIGH")
        self.assertGreaterEqual(len(res.matched_rules), 1)
        self.assertTrue(len(res.reasoning_trace) >= 1)

    def test_forward_chaining_multi_step_and_conflict_detection(self) -> None:
        r1 = SymbolicRule(
            id=101,
            name="Trigger Alert Flag",
            conditions=[SymbolicCondition("velocity_score", ">", 0.8)],
            logical_operator="AND",
            conclusion_key="elevated_flag",
            conclusion_value=True,
            priority=90,
        )
        r2 = SymbolicRule(
            id=102,
            name="Chained High Risk",
            conditions=[SymbolicCondition("elevated_flag", "==", True)],
            logical_operator="AND",
            conclusion_key="risk_level",
            conclusion_value="HIGH",
            priority=85,
        )
        r3 = SymbolicRule(
            id=103,
            name="Conflicting Low Risk",
            conditions=[SymbolicCondition("account_age_days", ">", 100)],
            logical_operator="AND",
            conclusion_key="risk_level",
            conclusion_value="LOW",
            priority=40,
        )
        res = self.engine.infer(
            facts={"velocity_score": 0.92, "account_age_days": 400},
            rules=[r1, r2, r3],
        )
        self.assertEqual(res.primary_conclusion_value, "HIGH")
        self.assertEqual(len(res.conflicts), 1)
        self.assertIn("HIGH", res.conflicts[0]["conflicting_values"])
        self.assertIn("LOW", res.conflicts[0]["conflicting_values"])

    def test_rule_crud_persistence(self) -> None:
        rid = self.rule_mgr.create_from_text(
            name="Unit Test Rule",
            rule_text="IF prior_alerts >= 3 OR velocity_score > 0.95 THEN risk_level = HIGH",
            priority=88,
        )
        loaded = self.rule_mgr.load_rules()
        self.assertTrue(any(r.id == rid and r.logical_operator == "OR" for r in loaded))
        self.rule_mgr.delete_rule(rid)
        loaded_after = self.rule_mgr.load_rules()
        self.assertFalse(any(r.id == rid for r in loaded_after))


if __name__ == "__main__":
    unittest.main()
