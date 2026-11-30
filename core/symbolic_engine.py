"""Genuine forward-chaining symbolic reasoning engine with optional SymPy verification."""

from __future__ import annotations

import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

try:
    import sympy as sp
    from sympy.logic.boolalg import And as SympyAnd
    from sympy.logic.boolalg import Or as SympyOr

    HAS_SYMPY = True
except ImportError:  # pragma: no cover - optional when sympy not installed
    HAS_SYMPY = False


OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "=": operator.eq,
    "!=": operator.ne,
}

_CONDITION_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(>=|<=|!=|==|=|>|<|\bin\b|\bcontains\b)\s*(.+?)\s*$",
    re.IGNORECASE,
)


def parse_scalar_value(raw: Any) -> Any:
    """Safely convert string representations into bool, int, float, or cleaned str."""
    if isinstance(raw, (bool, int, float)):
        return raw
    if raw is None:
        return None
    text = str(raw).strip()
    if len(text) >= 2 and ((text[0] == text[-1] == '"') or (text[0] == text[-1] == "'")):
        return text[1:-1]
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        if "." not in text and "e" not in lowered:
            return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def coerce_comparable(left: Any, right: Any) -> tuple[Any, Any]:
    """Align numeric/boolean/string types safely before comparison."""
    left_parsed = parse_scalar_value(left)
    right_parsed = parse_scalar_value(right)
    if isinstance(left_parsed, bool) or isinstance(right_parsed, bool):
        if isinstance(left_parsed, bool) and isinstance(right_parsed, str):
            right_parsed = parse_scalar_value(right_parsed)
        if isinstance(right_parsed, bool) and isinstance(left_parsed, str):
            left_parsed = parse_scalar_value(left_parsed)
        return bool(left_parsed), bool(right_parsed)
    if isinstance(left_parsed, (int, float)) and isinstance(right_parsed, (int, float)):
        return float(left_parsed), float(right_parsed)
    return str(left_parsed).lower(), str(right_parsed).lower()


@dataclass
class SymbolicCondition:
    field: str
    op: str
    value: Any

    def evaluate(self, facts: dict[str, Any]) -> tuple[bool, str]:
        """Evaluate a single atomic condition against working memory facts."""
        if self.field not in facts or facts[self.field] is None or facts[self.field] == "":
            return False, f"{self.field} is missing from working memory"

        actual = facts[self.field]
        op_norm = self.op.lower().strip()

        if op_norm == "contains":
            matched = str(self.value).lower() in str(actual).lower()
            detail = f"{self.field} ({actual!r}) contains {self.value!r} -> {matched}"
            return matched, detail

        if op_norm == "in":
            candidates = (
                [parse_scalar_value(v) for v in self.value]
                if isinstance(self.value, (list, tuple, set))
                else [parse_scalar_value(v.strip()) for v in str(self.value).strip("[]()").split(",")]
            )
            actual_val = parse_scalar_value(actual)
            matched = actual_val in candidates
            detail = f"{self.field} ({actual_val!r}) in {candidates!r} -> {matched}"
            return matched, detail

        if op_norm not in OPERATORS:
            raise ValueError(f"Unsupported operator: {self.op}")

        lhs, rhs = coerce_comparable(actual, self.value)
        matched = bool(OPERATORS[op_norm](lhs, rhs))
        detail = f"{self.field} ({actual!r}) {self.op} {self.value!r} -> {matched}"
        return matched, detail


@dataclass
class SymbolicRule:
    id: int
    name: str
    conditions: list[SymbolicCondition]
    logical_operator: str  # "AND" or "OR"
    conclusion_key: str
    conclusion_value: Any
    priority: int = 50
    enabled: bool = True
    rule_text: str = ""
    description: str = ""

    def to_sympy_expression(self) -> str:
        """Build a canonical symbolic boolean expression string using SymPy when available."""
        if not self.conditions:
            return "True"
        if not HAS_SYMPY:
            joiner = f" {self.logical_operator} "
            return joiner.join(f"({c.field} {c.op} {c.value!r})" for c in self.conditions)
        symbols = [sp.Symbol(f"c{i}_{c.field}") for i, c in enumerate(self.conditions)]
        expr = SympyAnd(*symbols) if self.logical_operator.upper() == "AND" else SympyOr(*symbols)
        return f"({expr}) -> ({self.conclusion_key} == {self.conclusion_value!r})"


@dataclass
class SymbolicInferenceResult:
    initial_facts: dict[str, Any]
    final_facts: dict[str, Any]
    matched_rules: list[dict[str, Any]] = field(default_factory=list)
    unmatched_rules: list[dict[str, Any]] = field(default_factory=list)
    derived_facts: dict[str, Any] = field(default_factory=dict)
    supporting_facts: list[str] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    reasoning_trace: list[dict[str, Any]] = field(default_factory=list)
    primary_conclusion_key: str = "risk_level"
    primary_conclusion_value: str = "INDETERMINATE"
    explanation: str = ""


def parse_rule_text(rule_text: str) -> tuple[list[dict[str, Any]], str, str, str]:
    """
    Parse human-readable IF-THEN rule text safely without eval().

    Example:
        IF transaction_amount > 50000 AND location_mismatch = true THEN risk_level = HIGH
    """
    cleaned = " ".join(rule_text.strip().split())
    match = re.match(r"^IF\s+(.+?)\s+THEN\s+(.+)$", cleaned, re.IGNORECASE)
    if not match:
        raise ValueError("Rule must follow 'IF <conditions> THEN <key> = <value>' format.")

    cond_block, then_block = match.group(1), match.group(2)

    has_and = bool(re.search(r"\s+AND\s+", cond_block, re.IGNORECASE))
    has_or = bool(re.search(r"\s+OR\s+", cond_block, re.IGNORECASE))
    if has_and and has_or:
        raise ValueError("Use either AND or OR per rule block for deterministic evaluation.")

    logical_op = "OR" if has_or else "AND"
    splitter = r"\s+OR\s+" if logical_op == "OR" else r"\s+AND\s+"
    raw_clauses = re.split(splitter, cond_block, flags=re.IGNORECASE)

    conditions: list[dict[str, Any]] = []
    for clause in raw_clauses:
        cm = _CONDITION_RE.match(clause)
        if not cm:
            raise ValueError(f"Could not parse condition clause: '{clause}'")
        field_name, op_str, raw_val = cm.group(1), cm.group(2), cm.group(3)
        op_norm = "==" if op_str == "=" else op_str.lower()
        conditions.append(
            {
                "field": field_name,
                "op": op_norm,
                "value": parse_scalar_value(raw_val),
            }
        )

    then_match = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:==|=)\s*(.+?)\s*$", then_block)
    if not then_match:
        raise ValueError("THEN clause must follow '<target_key> = <value>' format.")

    conclusion_key = then_match.group(1)
    conclusion_value = str(parse_scalar_value(then_match.group(2)))
    return conditions, logical_op, conclusion_key, conclusion_value


class SymbolicEngine:
    """Forward-chaining symbolic inference engine with conflict detection and reasoning traces."""

    def __init__(self, target_key: str = "risk_level", max_iterations: int = 8) -> None:
        self.target_key = target_key
        self.max_iterations = max_iterations

    @staticmethod
    def validate_facts(facts: dict[str, Any]) -> dict[str, Any]:
        """Validate and normalize fact values into typed Python primitives."""
        if not isinstance(facts, dict):
            raise ValueError("Facts must be provided as a key-value dictionary.")
        normalized: dict[str, Any] = {}
        for key, value in facts.items():
            clean_key = str(key).strip()
            if not clean_key:
                continue
            normalized[clean_key] = parse_scalar_value(value)
        return normalized

    def infer(
        self,
        facts: dict[str, Any],
        rules: list[SymbolicRule],
        target_key: str | None = None,
    ) -> SymbolicInferenceResult:
        """Execute prioritized forward-chaining inference over the supplied facts and rules."""
        goal_key = target_key or self.target_key
        initial_facts = self.validate_facts(facts)
        working_memory = dict(initial_facts)

        active_rules = sorted(
            [r for r in rules if r.enabled],
            key=lambda r: (-r.priority, r.id),
        )

        fired_rule_ids: set[int] = set()
        matched_rules: list[dict[str, Any]] = []
        unmatched_summary: dict[int, dict[str, Any]] = {}
        derived_facts: dict[str, Any] = {}
        supporting_facts_set: list[str] = []
        reasoning_trace: list[dict[str, Any]] = []
        conclusions_by_key: dict[str, list[dict[str, Any]]] = {}

        for iteration in range(1, self.max_iterations + 1):
            progressed = False
            for rule in active_rules:
                if rule.id in fired_rule_ids:
                    continue

                clause_results: list[dict[str, Any]] = []
                bool_outcomes: list[bool] = []
                for cond in rule.conditions:
                    ok, detail = cond.evaluate(working_memory)
                    clause_results.append(
                        {
                            "field": cond.field,
                            "op": cond.op,
                            "expected": cond.value,
                            "actual": working_memory.get(cond.field),
                            "matched": ok,
                            "detail": detail,
                        }
                    )
                    bool_outcomes.append(ok)

                if not bool_outcomes:
                    rule_fired = False
                elif rule.logical_operator.upper() == "OR":
                    rule_fired = any(bool_outcomes)
                else:
                    rule_fired = all(bool_outcomes)

                if rule_fired:
                    fired_rule_ids.add(rule.id)
                    progressed = True
                    concl_val = parse_scalar_value(rule.conclusion_value)

                    # Record supporting facts from matched clauses
                    for cr in clause_results:
                        if cr["matched"]:
                            fact_str = f"{cr['field']} = {cr['actual']!r}"
                            if fact_str not in supporting_facts_set:
                                supporting_facts_set.append(fact_str)

                    entry = {
                        "rule_id": rule.id,
                        "rule_name": rule.name,
                        "priority": rule.priority,
                        "logical_operator": rule.logical_operator,
                        "conclusion_key": rule.conclusion_key,
                        "conclusion_value": str(concl_val),
                        "sympy_form": rule.to_sympy_expression(),
                        "clauses": clause_results,
                        "iteration": iteration,
                    }
                    matched_rules.append(entry)
                    conclusions_by_key.setdefault(rule.conclusion_key, []).append(entry)

                    # Assert fact into working memory if not already set with higher priority
                    if rule.conclusion_key not in derived_facts:
                        derived_facts[rule.conclusion_key] = concl_val
                        working_memory[rule.conclusion_key] = concl_val

                    reasoning_trace.append(
                        {
                            "step": len(reasoning_trace) + 1,
                            "iteration": iteration,
                            "rule": rule.name,
                            "priority": rule.priority,
                            "status": "FIRED",
                            "assertion": f"{rule.conclusion_key} = {concl_val}",
                            "details": [c["detail"] for c in clause_results if c["matched"]],
                        }
                    )
                else:
                    unmatched_summary[rule.id] = {
                        "rule_id": rule.id,
                        "rule_name": rule.name,
                        "priority": rule.priority,
                        "clauses": clause_results,
                    }

            if not progressed:
                break

        # Conflict detection across fired rules targeting the same conclusion key
        conflicts: list[dict[str, Any]] = []
        for c_key, entries in conclusions_by_key.items():
            distinct_values = {str(e["conclusion_value"]).upper() for e in entries}
            if len(distinct_values) > 1:
                conflicts.append(
                    {
                        "conclusion_key": c_key,
                        "conflicting_values": sorted(distinct_values),
                        "rules": [
                            {
                                "rule_name": e["rule_name"],
                                "priority": e["priority"],
                                "value": e["conclusion_value"],
                            }
                            for e in entries
                        ],
                        "resolution": f"Highest priority rule '{entries[0]['rule_name']}' (priority {entries[0]['priority']}) wins -> {entries[0]['conclusion_value']}",
                    }
                )

        # Primary symbolic conclusion for the requested goal_key
        if goal_key in conclusions_by_key and conclusions_by_key[goal_key]:
            primary_val = str(conclusions_by_key[goal_key][0]["conclusion_value"])
        elif goal_key in derived_facts:
            primary_val = str(derived_facts[goal_key])
        else:
            primary_val = "INDETERMINATE"

        if matched_rules:
            top_names = ", ".join(r["rule_name"] for r in matched_rules[:3])
            explanation = (
                f"Symbolic engine executed {len(active_rules)} active rule(s); "
                f"{len(matched_rules)} rule(s) fired ({top_names}). "
                f"Primary symbolic conclusion: {goal_key} = {primary_val}."
            )
            if conflicts:
                explanation += f" Detected {len(conflicts)} rule conflict(s) resolved via rule priority."
        else:
            explanation = (
                f"Symbolic engine evaluated {len(active_rules)} active rule(s); "
                f"no rules matched the input facts, leaving {goal_key} = INDETERMINATE."
            )

        unmatched_list = [
            info for rid, info in unmatched_summary.items() if rid not in fired_rule_ids
        ]

        return SymbolicInferenceResult(
            initial_facts=initial_facts,
            final_facts=working_memory,
            matched_rules=matched_rules,
            unmatched_rules=unmatched_list,
            derived_facts=derived_facts,
            supporting_facts=supporting_facts_set,
            conflicts=conflicts,
            reasoning_trace=reasoning_trace,
            primary_conclusion_key=goal_key,
            primary_conclusion_value=primary_val,
            explanation=explanation,
        )
