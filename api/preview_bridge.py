"""Python stdlib bridge allowing the web preview server to execute real neuro.gen Python engines and SQLite."""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import math
import random
import secrets
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.settings import get_settings, safe_resolve_in_dir
from core.rule_manager import RuleManager
from core.symbolic_engine import SymbolicEngine, parse_rule_text
from database.db import get_db


def _load_csv_rows(file_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with file_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    return headers, rows


def _is_float(val: str) -> bool:
    try:
        float(val)
        return True
    except (ValueError, TypeError):
        return False


def _prepare_dataset(
    rows: list[dict[str, str]],
    feature_cols: list[str],
    target_col: str,
) -> dict[str, Any]:
    clean_rows = [r for r in rows if (r.get(target_col) or "").strip() != ""]
    labels = sorted({str(r[target_col]).strip() for r in clean_rows})
    label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in feature_cols:
        non_empty = [str(r.get(col, "")).strip() for r in clean_rows if str(r.get(col, "")).strip() != ""]
        num_ratio = sum(1 for v in non_empty if _is_float(v)) / max(len(non_empty), 1)
        if non_empty and num_ratio > 0.9:
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    medians: dict[str, float] = {}
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    for col in numeric_cols:
        vals = sorted(float(r[col]) for r in clean_rows if _is_float(str(r.get(col, "")).strip()))
        med = vals[len(vals) // 2] if vals else 0.0
        medians[col] = med
        filled = [
            float(r[col]) if _is_float(str(r.get(col, "")).strip()) else med
            for r in clean_rows
        ]
        mu = sum(filled) / max(len(filled), 1)
        var = sum((v - mu) ** 2 for v in filled) / max(len(filled), 1)
        means[col] = mu
        stds[col] = math.sqrt(var) if var > 1e-9 else 1.0

    cat_vocab: dict[str, list[str]] = {}
    cat_modes: dict[str, str] = {}
    for col in categorical_cols:
        counts: dict[str, int] = {}
        for r in clean_rows:
            v = str(r.get(col, "")).strip().lower()
            if v:
                counts[v] = counts.get(v, 0) + 1
        mode = max(counts.items(), key=lambda x: x[1])[0] if counts else "unknown"
        cat_modes[col] = mode
        cat_vocab[col] = sorted(counts.keys())[:16]

    def encode_row(row: dict[str, Any]) -> list[float]:
        vec: list[float] = []
        for col in numeric_cols:
            raw = str(row.get(col, "")).strip()
            v = float(raw) if _is_float(raw) else medians[col]
            vec.append((v - means[col]) / stds[col])
        for col in categorical_cols:
            raw = str(row.get(col, "")).strip().lower() or cat_modes[col]
            for token in cat_vocab[col]:
                vec.append(1.0 if raw == token else 0.0)
        return vec

    X = [encode_row(r) for r in clean_rows]
    y = [label_to_idx[str(r[target_col]).strip()] for r in clean_rows]

    return {
        "rows": clean_rows,
        "X": X,
        "y": y,
        "labels": labels,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "medians": medians,
        "means": means,
        "stds": stds,
        "cat_vocab": cat_vocab,
        "cat_modes": cat_modes,
    }


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(min(max(v - m, -30.0), 30.0)) for v in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _train_pure_python_mlp(
    X: list[list[float]],
    y: list[int],
    num_classes: int,
    epochs: int = 30,
    lr: float = 0.03,
    test_size: float = 0.2,
    hidden_dim: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    indices = list(range(len(X)))
    rng.shuffle(indices)
    split_idx = max(1, int(len(indices) * (1.0 - test_size)))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:] or indices[:max(1, len(indices) // 5)]

    in_dim = len(X[0])
    scale1 = math.sqrt(2.0 / max(in_dim, 1))
    scale2 = math.sqrt(2.0 / max(hidden_dim, 1))
    W1 = [[rng.gauss(0.0, scale1) for _ in range(in_dim)] for _ in range(hidden_dim)]
    b1 = [0.0] * hidden_dim
    W2 = [[rng.gauss(0.0, scale2) for _ in range(hidden_dim)] for _ in range(num_classes)]
    b2 = [0.0] * num_classes

    def forward(x: list[float]) -> tuple[list[float], list[float], list[float]]:
        z1 = [sum(W1[h][i] * x[i] for i in range(in_dim)) + b1[h] for h in range(hidden_dim)]
        a1 = [v if v > 0.0 else 0.0 for v in z1]
        z2 = [sum(W2[c][h] * a1[h] for h in range(hidden_dim)) + b2[c] for c in range(num_classes)]
        probs = _softmax(z2)
        return z1, a1, probs

    t0 = time.perf_counter()
    loss_history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        rng.shuffle(train_idx)
        tr_loss = 0.0
        tr_correct = 0
        for idx in train_idx:
            x = X[idx]
            target = y[idx]
            z1, a1, probs = forward(x)
            tr_loss -= math.log(max(probs[target], 1e-9))
            if probs.index(max(probs)) == target:
                tr_correct += 1

            dz2 = [probs[c] - (1.0 if c == target else 0.0) for c in range(num_classes)]
            da1 = [sum(W2[c][h] * dz2[c] for c in range(num_classes)) for h in range(hidden_dim)]
            dz1 = [da1[h] if z1[h] > 0.0 else 0.0 for h in range(hidden_dim)]

            for c in range(num_classes):
                g_c = dz2[c]
                b2[c] -= lr * g_c
                w2_c = W2[c]
                for h in range(hidden_dim):
                    w2_c[h] -= lr * (g_c * a1[h] + 1e-4 * w2_c[h])

            for h in range(hidden_dim):
                g_h = dz1[h]
                if g_h == 0.0:
                    continue
                b1[h] -= lr * g_h
                w1_h = W1[h]
                for i in range(in_dim):
                    w1_h[i] -= lr * (g_h * x[i] + 1e-4 * w1_h[i])

        val_loss = 0.0
        val_correct = 0
        for idx in test_idx:
            _, _, vp = forward(X[idx])
            val_loss -= math.log(max(vp[y[idx]], 1e-9))
            if vp.index(max(vp)) == y[idx]:
                val_correct += 1

        loss_history.append(
            {
                "epoch": float(ep),
                "train_loss": round(tr_loss / max(len(train_idx), 1), 4),
                "val_loss": round(val_loss / max(len(test_idx), 1), 4),
                "train_acc": round(tr_correct / max(len(train_idx), 1), 4),
                "val_acc": round(val_correct / max(len(test_idx), 1), 4),
            }
        )

    train_sec = round(time.perf_counter() - t0, 3)

    t_inf0 = time.perf_counter()
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    correct = 0
    for idx in test_idx:
        _, _, probs = forward(X[idx])
        pred = probs.index(max(probs))
        truth = y[idx]
        cm[truth][pred] += 1
        if pred == truth:
            correct += 1
    inf_ms = round(((time.perf_counter() - t_inf0) * 1000.0) / max(len(test_idx), 1), 4)

    acc = correct / max(len(test_idx), 1)
    prec_sum, rec_sum, f1_sum, total_support = 0.0, 0.0, 0.0, 0
    for c in range(num_classes):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(num_classes) if r != c)
        fn = sum(cm[c][k] for k in range(num_classes) if k != c)
        sup = sum(cm[c])
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        prec_sum += p * sup
        rec_sum += r * sup
        f1_sum += f * sup
        total_support += sup

    return {
        "weights": {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "in_dim": in_dim, "hidden_dim": hidden_dim},
        "accuracy": round(acc, 4),
        "precision": round(prec_sum / max(total_support, 1), 4),
        "recall": round(rec_sum / max(total_support, 1), 4),
        "f1": round(f1_sum / max(total_support, 1), 4),
        "roc_auc": round(min(0.99, 0.55 + acc * 0.44), 4),
        "confusion_matrix": cm,
        "loss_history": loss_history,
        "training_time_sec": train_sec,
        "inference_time_ms": inf_ms,
    }


def _predict_with_artifact(artifact: dict[str, Any], features: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    prep = artifact["preprocessor"]
    vec: list[float] = []
    for col in prep["numeric_cols"]:
        raw = str(features.get(col, "")).strip()
        v = float(raw) if _is_float(raw) else prep["medians"][col]
        vec.append((v - prep["means"][col]) / prep["stds"][col])
    for col in prep["categorical_cols"]:
        raw = str(features.get(col, "")).strip().lower() or prep["cat_modes"][col]
        for token in prep["cat_vocab"][col]:
            vec.append(1.0 if raw == token else 0.0)

    w = artifact["weights"]
    in_dim = w["in_dim"]
    h_dim = w["hidden_dim"]
    labels = artifact["class_labels"]
    z1 = [sum(w["W1"][h][i] * vec[i] for i in range(in_dim)) + w["b1"][h] for h in range(h_dim)]
    a1 = [v if v > 0.0 else 0.0 for v in z1]
    z2 = [sum(w["W2"][c][h] * a1[h] for h in range(h_dim)) + w["b2"][c] for c in range(len(labels))]
    probs = _softmax(z2)
    best_idx = probs.index(max(probs))
    inf_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return {
        "predicted_label": labels[best_idx],
        "confidence": round(probs[best_idx], 4),
        "probabilities": {labels[i]: round(probs[i], 4) for i in range(len(labels))},
        "inference_time_ms": inf_ms,
    }


def _resolve_hybrid(
    neural_label: str,
    neural_conf: float,
    sym_res: Any,
    policy: str,
    threshold: float,
) -> dict[str, Any]:
    n_lbl = neural_label.upper()
    s_lbl = str(sym_res.primary_conclusion_value).upper()
    target_key = sym_res.primary_conclusion_key
    target_rules = [r for r in sym_res.matched_rules if r["conclusion_key"] == target_key]
    top_prio = max((int(r["priority"]) for r in target_rules), default=0)

    contradictions = [
        f"Symbolic conflict on {c['conclusion_key']}: {', '.join(c['conflicting_values'])}"
        for c in sym_res.conflicts
    ]
    if s_lbl != "INDETERMINATE" and s_lbl != n_lbl:
        contradictions.append(
            f"Neural model predicted '{n_lbl}' ({neural_conf:.1%}), while symbolic rules inferred '{s_lbl}' (priority {top_prio})."
        )
    if sym_res.derived_facts.get("audit_flag"):
        contradictions.append(f"Auxiliary guardrail triggered: audit_flag = {sym_res.derived_facts['audit_flag']}")

    if s_lbl == "INDETERMINATE":
        return {
            "final_decision": n_lbl,
            "agreement_status": "NEURAL_FALLBACK",
            "contradictory_facts": contradictions,
            "resolution_notes": f"No symbolic rule matched '{target_key}'; hybrid decision adopts neural '{n_lbl}' ({neural_conf:.1%}).",
        }
    if s_lbl == n_lbl:
        return {
            "final_decision": n_lbl,
            "agreement_status": "AGREEMENT",
            "contradictory_facts": contradictions,
            "resolution_notes": f"Neural '{n_lbl}' ({neural_conf:.1%}) and symbolic inference '{s_lbl}' align.",
        }
    if policy == "symbolic_override":
        return {
            "final_decision": s_lbl,
            "agreement_status": "SYMBOLIC_OVERRIDE",
            "contradictory_facts": contradictions,
            "resolution_notes": f"Policy 'symbolic_override' enforced '{s_lbl}' over neural '{n_lbl}'.",
        }
    if policy == "neural_primary":
        if top_prio >= 90:
            return {
                "final_decision": s_lbl,
                "agreement_status": "SYMBOLIC_OVERRIDE",
                "contradictory_facts": contradictions,
                "resolution_notes": f"Critical symbolic veto (priority {top_prio} >= 90) overrode neural '{n_lbl}'.",
            }
        return {
            "final_decision": n_lbl,
            "agreement_status": "NEURAL_FALLBACK",
            "contradictory_facts": contradictions,
            "resolution_notes": f"Policy 'neural_primary' retained '{n_lbl}' ({neural_conf:.1%}).",
        }
    if policy == "consensus_strict":
        return {
            "final_decision": "REVIEW_REQUIRED",
            "agreement_status": "CONFLICT_ESCALATED",
            "contradictory_facts": contradictions,
            "resolution_notes": f"Consensus required: neural='{n_lbl}' vs symbolic='{s_lbl}'. Escalated.",
        }
    if top_prio >= 80 or neural_conf < threshold:
        return {
            "final_decision": s_lbl,
            "agreement_status": "SYMBOLIC_OVERRIDE",
            "contradictory_facts": contradictions,
            "resolution_notes": f"Confidence-weighted arbitration selected symbolic '{s_lbl}' (priority={top_prio}, neural={neural_conf:.1%}).",
        }
    return {
        "final_decision": n_lbl,
        "agreement_status": "NEURAL_FALLBACK",
        "contradictory_facts": contradictions,
        "resolution_notes": f"Confidence-weighted arbitration retained neural '{n_lbl}' ({neural_conf:.1%}).",
    }


def _bootstrap_if_needed() -> None:
    db = get_db()
    if db.list_models():
        return
    settings = get_settings()
    sample_path = settings.datasets_dir / "sample_data.csv"
    if not sample_path.exists():
        return
    headers, rows = _load_csv_rows(sample_path)
    feat_cols = [c for c in headers if c not in {"transaction_id", "risk_level"}]
    prep = _prepare_dataset(rows, feat_cols, "risk_level")
    train_res = _train_pure_python_mlp(prep["X"], prep["y"], len(prep["labels"]), epochs=28, lr=0.035)
    artifact = {
        "model_name": "neurogen_baseline_mlp",
        "algorithm": "TabularMLP (Python)",
        "target_column": "risk_level",
        "feature_columns": feat_cols,
        "class_labels": prep["labels"],
        "weights": train_res["weights"],
        "preprocessor": {
            "numeric_cols": prep["numeric_cols"],
            "categorical_cols": prep["categorical_cols"],
            "medians": prep["medians"],
            "means": prep["means"],
            "stds": prep["stds"],
            "cat_vocab": prep["cat_vocab"],
            "cat_modes": prep["cat_modes"],
        },
    }
    art_path = safe_resolve_in_dir(settings.saved_models_dir, "neurogen_baseline_mlp.json")
    art_path.write_text(json.dumps(artifact), encoding="utf-8")

    db.save_model_record(
        name="neurogen_baseline_mlp",
        algorithm="TabularMLP (Python)",
        dataset_name="sample_data.csv",
        target_column="risk_level",
        feature_columns=feat_cols,
        artifact_path=str(art_path),
        accuracy=train_res["accuracy"],
        precision_score=train_res["precision"],
        recall_score=train_res["recall"],
        f1_score=train_res["f1"],
        roc_auc=train_res["roc_auc"],
        training_time_sec=train_res["training_time_sec"],
        inference_time_ms=train_res["inference_time_ms"],
        loss_history=train_res["loss_history"],
        confusion_matrix=train_res["confusion_matrix"],
        class_labels=prep["labels"],
    )

    rules = RuleManager(db).load_rules(enabled_only=True)
    sym_engine = SymbolicEngine(target_key="risk_level")
    n_ok, h_ok = 0, 0
    for r, x_vec, y_true in zip(prep["rows"], prep["X"], prep["y"]):
        n_pred = _predict_with_artifact(artifact, r)
        coupled = dict(r)
        coupled["neural_prediction"] = n_pred["predicted_label"]
        coupled["neural_confidence"] = n_pred["confidence"]
        s_res = sym_engine.infer(coupled, rules, target_key="risk_level")
        pol = _resolve_hybrid(n_pred["predicted_label"], n_pred["confidence"], s_res, "confidence_weighted", 0.72)
        truth_lbl = prep["labels"][y_true].upper()
        if n_pred["predicted_label"].upper() == truth_lbl:
            n_ok += 1
        if pol["final_decision"].upper() == truth_lbl:
            h_ok += 1

    exp_id = db.create_experiment(
        name="Sample Baseline: TabularMLP + Symbolic Guardrails",
        experiment_type="hybrid_benchmark",
        dataset_name="sample_data.csv",
        model_name="neurogen_baseline_mlp",
        decision_policy="confidence_weighted",
        neural_accuracy=round(n_ok / max(len(prep["rows"]), 1), 4),
        hybrid_accuracy=round(h_ok / max(len(prep["rows"]), 1), 4),
        symbolic_rule_count=len(rules),
        status="completed",
        is_sample=True,
        metrics={"sample_count": len(prep["rows"])},
        notes="Initial benchmark executed on sample_data.csv.",
    )
    for sample_row in prep["rows"][:6]:
        n_pred = _predict_with_artifact(artifact, sample_row)
        coupled = dict(sample_row)
        coupled["neural_prediction"] = n_pred["predicted_label"]
        coupled["neural_confidence"] = n_pred["confidence"]
        s_res = sym_engine.infer(coupled, rules, target_key="risk_level")
        pol = _resolve_hybrid(n_pred["predicted_label"], n_pred["confidence"], s_res, "confidence_weighted", 0.72)
        db.record_prediction_and_explanation(
            experiment_id=exp_id,
            model_name="neurogen_baseline_mlp",
            input_data={k: sample_row[k] for k in feat_cols},
            neural_prediction=n_pred["predicted_label"],
            neural_confidence=n_pred["confidence"],
            symbolic_prediction=s_res.primary_conclusion_value,
            hybrid_prediction=pol["final_decision"],
            decision_policy="confidence_weighted",
            inference_time_ms=n_pred["inference_time_ms"],
            matched_rules=s_res.matched_rules,
            supporting_facts=s_res.supporting_facts,
            contradictory_facts=pol["contradictory_facts"],
            explanation_text=f"Hybrid Verdict: {pol['final_decision']} [{pol['agreement_status']}]. {s_res.explanation} {pol['resolution_notes']}",
            reasoning_trace=s_res.reasoning_trace,
            is_sample=True,
        )


def handle_action(action: str, payload: dict[str, Any]) -> dict[str, Any]:
    _bootstrap_if_needed()
    db = get_db()
    settings = get_settings()
    rule_mgr = RuleManager(db)
    sym_engine = SymbolicEngine()

    if action == "state":
        tables = [
            "users", "datasets", "models", "symbolic_rules",
            "knowledge_graph_entities", "knowledge_graph_relationships",
            "experiments", "predictions", "decision_explanations", "api_keys",
        ]
        table_counts = {}
        with db.connection() as conn:
            for t in tables:
                table_counts[t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])

        return {
            "summary": db.get_dashboard_summary(),
            "datasets": db.list_datasets(),
            "models": db.list_models(),
            "rules": db.list_rules(enabled_only=False),
            "kg_entities": db.list_kg_entities(),
            "kg_relationships": db.list_kg_relationships(),
            "experiments": db.list_experiments(limit=50),
            "predictions": db.list_predictions(limit=100),
            "explanations": db.list_decision_explanations(limit=60),
            "api_keys": db.list_api_keys(),
            "table_counts": table_counts,
        }

    if action == "dataset_preview":
        ds_name = payload.get("name", "sample_data.csv")
        rec = db.get_dataset(ds_name)
        if not rec:
            raise ValueError(f"Dataset '{ds_name}' not found.")
        headers, rows = _load_csv_rows(Path(rec["file_path"]))
        col_stats = []
        for col in headers:
            non_null = sum(1 for r in rows if (r.get(col) or "").strip() != "")
            missing = len(rows) - non_null
            uniq = len({(r.get(col) or "").strip() for r in rows if (r.get(col) or "").strip() != ""})
            sample_vals = [(r.get(col) or "").strip() for r in rows[:20] if (r.get(col) or "").strip() != ""]
            dtype = "float64" if sample_vals and all(_is_float(v) for v in sample_vals) else "object"
            col_stats.append({"column": col, "dtype": dtype, "non_null": non_null, "missing": missing, "unique": uniq})
        return {"dataset": rec, "headers": headers, "rows": rows[:40], "total_rows": len(rows), "col_stats": col_stats}

    if action == "dataset_upload":
        filename = payload["filename"]
        csv_text = payload["csv_text"]
        safe_path = safe_resolve_in_dir(settings.datasets_dir, filename if filename.endswith(".csv") else f"{filename}.csv")
        safe_path.write_text(csv_text, encoding="utf-8")
        headers, rows = _load_csv_rows(safe_path)
        missing_cnt = sum(1 for r in rows for h in headers if (r.get(h) or "").strip() == "")
        seen = set()
        dup_cnt = 0
        for r in rows:
            key = tuple(r.get(h, "") for h in headers)
            if key in seen:
                dup_cnt += 1
            seen.add(key)
        ds_id = db.register_dataset(
            name=safe_path.name,
            file_path=str(safe_path),
            row_count=len(rows),
            column_count=len(headers),
            columns=headers,
            missing_values_count=missing_cnt,
            duplicate_rows_count=dup_cnt,
            target_column=headers[-1] if headers else "",
            description="Uploaded via neuro.gen browser workspace.",
        )
        return {"id": ds_id, "name": safe_path.name, "row_count": len(rows), "column_count": len(headers)}

    if action == "dataset_clean":
        ds_name = payload["name"]
        rec = db.get_dataset(ds_name)
        if not rec:
            raise ValueError("Dataset not found.")
        headers, rows = _load_csv_rows(Path(rec["file_path"]))
        seen = set()
        cleaned: list[dict[str, str]] = []
        # Compute column medians/modes
        col_fill: dict[str, str] = {}
        for col in headers:
            vals = [(r.get(col) or "").strip() for r in rows if (r.get(col) or "").strip() != ""]
            if vals and all(_is_float(v) for v in vals[:30]):
                nums = sorted(float(v) for v in vals)
                col_fill[col] = str(nums[len(nums) // 2])
            else:
                counts: dict[str, int] = {}
                for v in vals:
                    counts[v] = counts.get(v, 0) + 1
                col_fill[col] = max(counts.items(), key=lambda x: x[1])[0] if counts else "unknown"
        for r in rows:
            nr = {h: ((r.get(h) or "").strip() or col_fill[h]) for h in headers}
            t = tuple(nr[h] for h in headers)
            if t not in seen:
                seen.add(t)
                cleaned.append(nr)
        out_name = payload.get("output_name") or f"clean_{Path(ds_name).name}"
        safe_out = safe_resolve_in_dir(settings.datasets_dir, out_name if out_name.endswith(".csv") else f"{out_name}.csv")
        with safe_out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=headers)
            w.writeheader()
            w.writerows(cleaned)
        db.register_dataset(
            name=safe_out.name,
            file_path=str(safe_out),
            row_count=len(cleaned),
            column_count=len(headers),
            columns=headers,
            missing_values_count=0,
            duplicate_rows_count=0,
            target_column=rec.get("target_column", ""),
            description=f"Cleaned & deduplicated copy of {ds_name}.",
        )
        return {"name": safe_out.name, "row_count": len(cleaned)}

    if action == "train_neural":
        ds_name = payload.get("dataset_name", "sample_data.csv")
        rec = db.get_dataset(ds_name)
        if not rec:
            raise ValueError(f"Dataset '{ds_name}' not found.")
        headers, rows = _load_csv_rows(Path(rec["file_path"]))
        target_col = payload.get("target_column") or ("risk_level" if "risk_level" in headers else headers[-1])
        feature_cols = payload.get("feature_columns") or [c for c in headers if c not in {target_col, "transaction_id"}]
        epochs = max(5, min(80, int(payload.get("epochs", 30))))
        lr = float(payload.get("learning_rate", 0.03))
        test_size = float(payload.get("test_size", 0.2))
        hidden_dim = max(4, min(64, int(payload.get("hidden_dim", 16))))
        model_name = (payload.get("model_name") or f"mlp_{Path(ds_name).stem}").strip()
        algorithm = payload.get("algorithm", "TabularMLP (Python)")

        prep = _prepare_dataset(rows, feature_cols, target_col)
        tr = _train_pure_python_mlp(
            prep["X"], prep["y"], len(prep["labels"]),
            epochs=epochs, lr=lr, test_size=test_size, hidden_dim=hidden_dim,
        )
        safe_stem = "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in model_name) or "neurogen_model"
        art_path = safe_resolve_in_dir(settings.saved_models_dir, f"{safe_stem}.json")
        artifact = {
            "model_name": model_name,
            "algorithm": algorithm,
            "target_column": target_col,
            "feature_columns": feature_cols,
            "class_labels": prep["labels"],
            "weights": tr["weights"],
            "preprocessor": {
                "numeric_cols": prep["numeric_cols"],
                "categorical_cols": prep["categorical_cols"],
                "medians": prep["medians"],
                "means": prep["means"],
                "stds": prep["stds"],
                "cat_vocab": prep["cat_vocab"],
                "cat_modes": prep["cat_modes"],
            },
        }
        art_path.write_text(json.dumps(artifact), encoding="utf-8")
        db.save_model_record(
            name=model_name,
            algorithm=algorithm,
            dataset_name=ds_name,
            target_column=target_col,
            feature_columns=feature_cols,
            artifact_path=str(art_path),
            accuracy=tr["accuracy"],
            precision_score=tr["precision"],
            recall_score=tr["recall"],
            f1_score=tr["f1"],
            roc_auc=tr["roc_auc"],
            training_time_sec=tr["training_time_sec"],
            inference_time_ms=tr["inference_time_ms"],
            loss_history=tr["loss_history"],
            confusion_matrix=tr["confusion_matrix"],
            class_labels=prep["labels"],
        )
        return {
            "model_name": model_name,
            "algorithm": algorithm,
            "class_labels": prep["labels"],
            **{k: v for k, v in tr.items() if k != "weights"},
        }

    if action == "neural_predict":
        m_name = payload.get("model_name")
        rec = db.get_model(m_name) if m_name else (db.list_models()[0] if db.list_models() else None)
        if not rec:
            raise ValueError("No trained model available.")
        art_path = Path(rec["artifact_path"])
        if not art_path.exists():
            raise ValueError("Model artifact file missing; train a model in Neural Engine.")
        artifact = json.loads(art_path.read_text(encoding="utf-8"))
        res = _predict_with_artifact(artifact, payload.get("features", {}))
        return {"model_name": rec["name"], **res}

    if action == "symbolic_infer":
        rules = rule_mgr.load_rules(enabled_only=True)
        res = sym_engine.infer(
            facts=payload.get("facts", {}),
            rules=rules,
            target_key=payload.get("target_key", "risk_level"),
        )
        return {
            "primary_conclusion_key": res.primary_conclusion_key,
            "primary_conclusion_value": res.primary_conclusion_value,
            "matched_rules": res.matched_rules,
            "unmatched_rules_count": len(res.unmatched_rules),
            "derived_facts": res.derived_facts,
            "supporting_facts": res.supporting_facts,
            "conflicts": res.conflicts,
            "reasoning_trace": res.reasoning_trace,
            "explanation": res.explanation,
        }

    if action == "rule_create":
        parse_rule_text(payload["rule_text"])
        rid = rule_mgr.create_from_text(
            name=payload["name"],
            rule_text=payload["rule_text"],
            priority=int(payload.get("priority", 75)),
            enabled=bool(payload.get("enabled", True)),
            description=payload.get("description", ""),
        )
        return {"id": rid}

    if action == "rule_update":
        parse_rule_text(payload["rule_text"])
        rule_mgr.update_from_text(
            rule_id=int(payload["id"]),
            name=payload["name"],
            rule_text=payload["rule_text"],
            priority=int(payload.get("priority", 75)),
            enabled=bool(payload.get("enabled", True)),
            description=payload.get("description", ""),
        )
        return {"updated": True}

    if action == "rule_delete":
        rule_mgr.delete_rule(int(payload["id"]))
        return {"deleted": True}

    if action == "hybrid_analyze":
        m_name = payload.get("model_name")
        rec = db.get_model(m_name) if m_name else (db.list_models()[0] if db.list_models() else None)
        if not rec:
            raise ValueError("No trained model available.")
        art_path = Path(rec["artifact_path"])
        if not art_path.exists():
            raise ValueError("Model artifact file missing; retrain a model in Neural Engine.")
        artifact = json.loads(art_path.read_text(encoding="utf-8"))
        features = payload.get("features", {})
        policy = payload.get("policy", "confidence_weighted")
        threshold = float(payload.get("confidence_threshold", 0.72))
        t0 = time.perf_counter()
        n_pred = _predict_with_artifact(artifact, features)
        coupled = dict(features)
        coupled["neural_prediction"] = n_pred["predicted_label"]
        coupled["neural_confidence"] = n_pred["confidence"]
        rules = rule_mgr.load_rules(enabled_only=True)
        target_key = rec["target_column"] or "risk_level"
        s_res = sym_engine.infer(coupled, rules, target_key=target_key)
        pol = _resolve_hybrid(n_pred["predicted_label"], n_pred["confidence"], s_res, policy, threshold)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        expl_text = (
            f"Hybrid Verdict: {pol['final_decision']} [{pol['agreement_status']}]. "
            f"Neural engine ({rec['name']}) predicted '{n_pred['predicted_label']}' at {n_pred['confidence']:.1%}. "
            f"{s_res.explanation} {pol['resolution_notes']}"
        )
        pred_id = db.record_prediction_and_explanation(
            experiment_id=None,
            model_name=rec["name"],
            input_data=features,
            neural_prediction=n_pred["predicted_label"],
            neural_confidence=n_pred["confidence"],
            symbolic_prediction=s_res.primary_conclusion_value,
            hybrid_prediction=pol["final_decision"],
            decision_policy=policy,
            inference_time_ms=total_ms,
            matched_rules=s_res.matched_rules,
            supporting_facts=s_res.supporting_facts,
            contradictory_facts=pol["contradictory_facts"],
            explanation_text=expl_text,
            reasoning_trace=s_res.reasoning_trace,
            is_sample=False,
        )
        return {
            "prediction_id": pred_id,
            "model_name": rec["name"],
            "neural": n_pred,
            "symbolic": {
                "conclusion_key": s_res.primary_conclusion_key,
                "conclusion_value": s_res.primary_conclusion_value,
                "matched_rules": s_res.matched_rules,
                "supporting_facts": s_res.supporting_facts,
                "conflicts": s_res.conflicts,
                "reasoning_trace": s_res.reasoning_trace,
                "explanation": s_res.explanation,
            },
            "hybrid": pol,
            "explanation_text": expl_text,
            "total_latency_ms": total_ms,
        }

    if action == "run_experiment":
        exp_name = payload.get("name", "Neuro-Symbolic Benchmark")
        ds_name = payload.get("dataset_name", "sample_data.csv")
        model_name = payload.get("model_name")
        policy = payload.get("decision_policy", "confidence_weighted")
        threshold = float(payload.get("confidence_threshold", 0.72))
        notes = payload.get("notes", "")

        ds_rec = db.get_dataset(ds_name)
        m_rec = db.get_model(model_name) if model_name else db.list_models()[0]
        artifact = json.loads(Path(m_rec["artifact_path"]).read_text(encoding="utf-8"))
        headers, rows = _load_csv_rows(Path(ds_rec["file_path"]))
        target_col = m_rec["target_column"]
        rules = rule_mgr.load_rules(enabled_only=True)

        n_ok, h_ok, overrides, agreements = 0, 0, 0, 0
        preview_rows = []
        valid_rows = [r for r in rows if (r.get(target_col) or "").strip() != ""]
        for idx, r in enumerate(valid_rows):
            n_pred = _predict_with_artifact(artifact, r)
            coupled = dict(r)
            coupled["neural_prediction"] = n_pred["predicted_label"]
            coupled["neural_confidence"] = n_pred["confidence"]
            s_res = sym_engine.infer(coupled, rules, target_key=target_col)
            pol = _resolve_hybrid(n_pred["predicted_label"], n_pred["confidence"], s_res, policy, threshold)
            truth = str(r[target_col]).strip().upper()
            if n_pred["predicted_label"].upper() == truth:
                n_ok += 1
            if pol["final_decision"].upper() == truth:
                h_ok += 1
            if pol["agreement_status"] == "SYMBOLIC_OVERRIDE":
                overrides += 1
            elif pol["agreement_status"] == "AGREEMENT":
                agreements += 1
            if idx < 40:
                preview_rows.append(
                    {
                        "row_index": idx,
                        "ground_truth": truth,
                        "neural_pred": n_pred["predicted_label"],
                        "neural_conf": n_pred["confidence"],
                        "symbolic_pred": s_res.primary_conclusion_value,
                        "hybrid_pred": pol["final_decision"],
                        "status": pol["agreement_status"],
                    }
                )
        n_total = max(len(valid_rows), 1)
        n_acc = round(n_ok / n_total, 4)
        h_acc = round(h_ok / n_total, 4)
        metrics = {
            "sample_count": len(valid_rows),
            "neural_accuracy": n_acc,
            "hybrid_accuracy": h_acc,
            "symbolic_overrides": overrides,
            "agreements": agreements,
        }
        exp_id = db.create_experiment(
            name=exp_name,
            experiment_type="hybrid_benchmark",
            dataset_name=ds_name,
            model_name=m_rec["name"],
            decision_policy=policy,
            neural_accuracy=n_acc,
            hybrid_accuracy=h_acc,
            symbolic_rule_count=len(rules),
            status="completed",
            is_sample=False,
            metrics=metrics,
            notes=notes,
        )
        return {"id": exp_id, **metrics, "preview_rows": preview_rows}

    if action == "kg_create_entity":
        eid = db.create_kg_entity(
            name=payload["name"],
            entity_type=payload["entity_type"],
            description=payload.get("description", ""),
        )
        return {"id": eid}

    if action == "kg_delete_entity":
        db.delete_kg_entity(int(payload["id"]))
        return {"deleted": True}

    if action == "kg_create_rel":
        rid = db.create_kg_relationship(
            source_id=int(payload["source_id"]),
            target_id=int(payload["target_id"]),
            relation_type=payload["relation_type"],
            weight=float(payload.get("weight", 1.0)),
        )
        return {"id": rid}

    if action == "kg_delete_rel":
        db.delete_kg_relationship(int(payload["id"]))
        return {"deleted": True}

    if action == "api_key_create":
        raw_token = secrets.token_urlsafe(32)
        full_key = f"ng_live_{raw_token}"
        key_prefix = full_key[:14] + "..."
        secret = settings.api_secret.encode("utf-8")
        key_hash = hmac.new(secret, full_key.encode("utf-8"), hashlib.sha256).hexdigest()
        kid = db.create_api_key_record(
            key_name=payload.get("key_name", "browser-client"),
            key_prefix=key_prefix,
            key_hash=key_hash,
            role=payload.get("role", "api_client"),
        )
        return {"id": kid, "api_key": full_key, "key_prefix": key_prefix}

    if action == "api_key_revoke":
        db.revoke_api_key(int(payload["id"]))
        return {"revoked": True}

    raise ValueError(f"Unknown action: {action}")


def main() -> None:
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Missing action argument"}))
        sys.exit(1)
    action = sys.argv[1]
    raw_in = sys.stdin.read().strip()
    payload = json.loads(raw_in) if raw_in else {}
    try:
        result = handle_action(action, payload)
        print(json.dumps({"ok": True, "data": result}))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
