"""Symbolic rule management bridging SQLite storage and SymbolicEngine."""

from __future__ import annotations

import json
from typing import Any

from core.symbolic_engine import SymbolicCondition, SymbolicRule, parse_rule_text
from database.db import DatabaseManager, get_db


class RuleManager:
    """Manages persistent IF-THEN rules with validation and conversion."""

    def __init__(self, db: DatabaseManager | None = None) -> None:
        self.db = db or get_db()

    def load_rules(self, enabled_only: bool = False) -> list[SymbolicRule]:
        rows = self.db.list_rules(enabled_only=enabled_only)
        rules: list[SymbolicRule] = []
        for row in rows:
            raw_conds = json.loads(row["conditions_json"])
            conditions = [
                SymbolicCondition(
                    field=c["field"],
                    op=c["op"],
                    value=c["value"],
                )
                for c in raw_conds
            ]
            rules.append(
                SymbolicRule(
                    id=int(row["id"]),
                    name=row["name"],
                    conditions=conditions,
                    logical_operator=row["logical_operator"],
                    conclusion_key=row["conclusion_key"],
                    conclusion_value=row["conclusion_value"],
                    priority=int(row["priority"]),
                    enabled=bool(row["enabled"]),
                    rule_text=row["rule_text"],
                    description=row.get("description", ""),
                )
            )
        return rules

    def create_from_text(
        self,
        name: str,
        rule_text: str,
        priority: int = 50,
        enabled: bool = True,
        description: str = "",
    ) -> int:
        conditions, logical_op, conclusion_key, conclusion_value = parse_rule_text(rule_text)
        return self.db.create_rule(
            name=name,
            rule_text=rule_text,
            conditions=conditions,
            logical_operator=logical_op,
            conclusion_key=conclusion_key,
            conclusion_value=conclusion_value,
            priority=priority,
            enabled=enabled,
            description=description,
        )

    def create_structured(
        self,
        name: str,
        conditions: list[dict[str, Any]],
        logical_operator: str,
        conclusion_key: str,
        conclusion_value: str,
        priority: int = 50,
        enabled: bool = True,
        description: str = "",
    ) -> int:
        if not conditions:
            raise ValueError("At least one condition is required.")
        cond_str = f" {logical_operator.upper()} ".join(
            f"{c['field']} {c['op']} {c['value']}" for c in conditions
        )
        rule_text = f"IF {cond_str} THEN {conclusion_key} = {conclusion_value}"
        return self.db.create_rule(
            name=name,
            rule_text=rule_text,
            conditions=conditions,
            logical_operator=logical_operator,
            conclusion_key=conclusion_key,
            conclusion_value=conclusion_value,
            priority=priority,
            enabled=enabled,
            description=description,
        )

    def update_from_text(
        self,
        rule_id: int,
        name: str,
        rule_text: str,
        priority: int,
        enabled: bool,
        description: str = "",
    ) -> None:
        conditions, logical_op, conclusion_key, conclusion_value = parse_rule_text(rule_text)
        self.db.update_rule(
            rule_id=rule_id,
            name=name,
            rule_text=rule_text,
            conditions=conditions,
            logical_operator=logical_op,
            conclusion_key=conclusion_key,
            conclusion_value=conclusion_value,
            priority=priority,
            enabled=enabled,
            description=description,
        )

    def delete_rule(self, rule_id: int) -> None:
        self.db.delete_rule(rule_id)
