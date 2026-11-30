"""Real PyTorch & Scikit-learn tabular neural classification engine."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from config.settings import get_settings, safe_resolve_in_dir

logger = logging.getLogger("neurogen.neural")


class TabularMLP(nn.Module):
    """Multi-layer perceptron for tabular classification with residual-friendly normalization."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.15) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.GELU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = h
        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


@dataclass
class TrainingResult:
    model_name: str
    algorithm: str
    target_column: str
    feature_columns: list[str]
    class_labels: list[str]
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float]
    confusion_matrix: list[list[int]]
    loss_history: list[dict[str, float]]
    training_time_sec: float
    inference_time_ms: float
    artifact_path: str
    bundle: dict[str, Any]


@dataclass
class NeuralPredictionResult:
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    inference_time_ms: float


class NeuralEngine:
    """Trains, evaluates, saves, loads, and runs inference with PyTorch & Scikit-learn models."""

    SUPPORTED_ALGORITHMS = [
        "PyTorch TabularMLP",
        "Scikit-Learn MLPClassifier",
        "RandomForestClassifier",
        "GradientBoostingClassifier",
        "LogisticRegression",
    ]

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        settings = get_settings()
        self.models_dir = Path(models_dir) if models_dir else settings.saved_models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cpu")

    @staticmethod
    def build_preprocessor(df_features: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
        """Create preprocessing pipeline separating numeric and categorical/boolean columns."""
        work_df = df_features.copy()
        numeric_cols: list[str] = []
        categorical_cols: list[str] = []

        for col in work_df.columns:
            if pd.api.types.is_bool_dtype(work_df[col]):
                categorical_cols.append(col)
            elif pd.api.types.is_numeric_dtype(work_df[col]):
                numeric_cols.append(col)
            else:
                # Attempt numeric coercion only if nearly all non-null values are numeric
                non_null = work_df[col].dropna()
                coerced = pd.to_numeric(non_null, errors="coerce")
                if len(non_null) > 0 and coerced.notna().mean() > 0.92:
                    numeric_cols.append(col)
                else:
                    categorical_cols.append(col)

        transformers: list[tuple[str, Pipeline, list[str]]] = []
        if numeric_cols:
            num_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("num", num_pipe, numeric_cols))

        if categorical_cols:
            cat_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            )
            transformers.append(("cat", cat_pipe, categorical_cols))

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        return preprocessor, numeric_cols, categorical_cols

    @staticmethod
    def _normalize_input_df(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> pd.DataFrame:
        out = df.copy()
        for col in numeric_cols:
            if col not in out.columns:
                out[col] = np.nan
            out[col] = pd.to_numeric(out[col], errors="coerce")
        for col in categorical_cols:
            if col not in out.columns:
                out[col] = "missing"
            out[col] = out[col].astype(str).str.lower()
        return out[numeric_cols + categorical_cols]

    def train(
        self,
        df: pd.DataFrame,
        target_column: str,
        feature_columns: list[str],
        algorithm: str = "PyTorch TabularMLP",
        model_name: str = "neurogen_model",
        test_size: float = 0.2,
        epochs: int = 35,
        learning_rate: float = 0.003,
        batch_size: int = 32,
        hidden_layers: tuple[int, ...] = (64, 32),
        random_state: int = 42,
        progress_callback: Optional[Callable[[int, int, float, float], None]] = None,
    ) -> TrainingResult:
        """Train a neural or tabular classifier and compute full evaluation metrics."""
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")
        if not feature_columns:
            raise ValueError("At least one feature column must be selected.")

        clean_df = df.dropna(subset=[target_column]).copy()
        if len(clean_df) < 12:
            raise ValueError("Dataset must contain at least 12 non-null target rows for training.")

        X_raw = clean_df[feature_columns].copy()
        y_raw = clean_df[target_column].astype(str).str.strip()

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_raw)
        class_labels = [str(c) for c in label_encoder.classes_]
        if len(class_labels) < 2:
            raise ValueError("Target column must contain at least 2 distinct classes.")

        preprocessor, numeric_cols, categorical_cols = self.build_preprocessor(X_raw)
        X_norm = self._normalize_input_df(X_raw, numeric_cols, categorical_cols)

        class_counts = np.bincount(y_encoded)
        use_stratify = y_encoded if np.all(class_counts >= 2) else None
        X_train_df, X_test_df, y_train, y_test = train_test_split(
            X_norm,
            y_encoded,
            test_size=float(test_size),
            random_state=random_state,
            stratify=use_stratify,
        )

        X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
        X_test = preprocessor.transform(X_test_df).astype(np.float32)

        t0 = time.perf_counter()
        loss_history: list[dict[str, float]] = []
        torch_state: Optional[dict[str, Any]] = None
        sklearn_model: Optional[Any] = None

        if algorithm == "PyTorch TabularMLP":
            torch.manual_seed(random_state)
            np.random.seed(random_state)
            input_dim = X_train.shape[1]
            num_classes = len(class_labels)
            net = TabularMLP(input_dim=input_dim, num_classes=num_classes, hidden_dims=hidden_layers).to(self.device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=1e-4)
            criterion = nn.CrossEntropyLoss()

            train_ds = TensorDataset(
                torch.from_numpy(X_train),
                torch.from_numpy(y_train.astype(np.int64)),
            )
            loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)

            X_test_t = torch.from_numpy(X_test).to(self.device)
            y_test_t = torch.from_numpy(y_test.astype(np.int64)).to(self.device)

            for epoch in range(1, epochs + 1):
                net.train()
                epoch_loss = 0.0
                correct = 0
                total = 0
                for bx, by in loader:
                    bx, by = bx.to(self.device), by.to(self.device)
                    optimizer.zero_grad()
                    logits = net(bx)
                    loss = criterion(logits, by)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += float(loss.item()) * bx.size(0)
                    preds = logits.argmax(dim=1)
                    correct += int((preds == by).sum().item())
                    total += bx.size(0)

                train_loss = epoch_loss / max(total, 1)
                train_acc = correct / max(total, 1)

                net.eval()
                with torch.no_grad():
                    val_logits = net(X_test_t)
                    val_loss = float(criterion(val_logits, y_test_t).item())
                    val_acc = float((val_logits.argmax(dim=1) == y_test_t).float().mean().item())

                loss_history.append(
                    {
                        "epoch": float(epoch),
                        "train_loss": round(train_loss, 5),
                        "val_loss": round(val_loss, 5),
                        "train_acc": round(train_acc, 4),
                        "val_acc": round(val_acc, 4),
                    }
                )
                if progress_callback:
                    progress_callback(epoch, epochs, train_loss, val_acc)

            net.eval()
            t_inf_start = time.perf_counter()
            with torch.no_grad():
                logits = net(X_test_t)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                y_pred = probs.argmax(axis=1)
            t_inf_ms = ((time.perf_counter() - t_inf_start) * 1000.0) / max(len(X_test), 1)
            torch_state = {
                "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "input_dim": input_dim,
                "num_classes": num_classes,
                "hidden_dims": list(hidden_layers),
            }
        else:
            if algorithm == "Scikit-Learn MLPClassifier":
                sklearn_model = MLPClassifier(
                    hidden_layer_sizes=hidden_layers,
                    max_iter=max(epochs * 6, 150),
                    learning_rate_init=learning_rate,
                    random_state=random_state,
                    early_stopping=len(X_train) >= 40,
                )
            elif algorithm == "RandomForestClassifier":
                sklearn_model = RandomForestClassifier(
                    n_estimators=140,
                    max_depth=10,
                    random_state=random_state,
                )
            elif algorithm == "GradientBoostingClassifier":
                sklearn_model = GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.08,
                    random_state=random_state,
                )
            elif algorithm == "LogisticRegression":
                sklearn_model = LogisticRegression(max_iter=600, random_state=random_state)
            else:
                raise ValueError(f"Unsupported algorithm: {algorithm}")

            sklearn_model.fit(X_train, y_train)
            if hasattr(sklearn_model, "loss_curve_") and sklearn_model.loss_curve_:
                for idx, lv in enumerate(sklearn_model.loss_curve_, start=1):
                    loss_history.append(
                        {"epoch": float(idx), "train_loss": float(lv), "val_loss": float(lv), "train_acc": 0.0, "val_acc": 0.0}
                    )

            t_inf_start = time.perf_counter()
            probs = sklearn_model.predict_proba(X_test)
            y_pred = probs.argmax(axis=1)
            t_inf_ms = ((time.perf_counter() - t_inf_start) * 1000.0) / max(len(X_test), 1)

        training_time = time.perf_counter() - t0

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=list(range(len(class_labels)))).tolist()

        roc_auc: Optional[float] = None
        try:
            if len(class_labels) == 2:
                roc_auc = float(roc_auc_score(y_test, probs[:, 1]))
            elif len(np.unique(y_test)) == len(class_labels):
                roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="weighted"))
        except Exception:
            roc_auc = None

        bundle = {
            "model_name": model_name,
            "algorithm": algorithm,
            "target_column": target_column,
            "feature_columns": feature_columns,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "class_labels": class_labels,
            "label_encoder": label_encoder,
            "preprocessor": preprocessor,
            "torch_state": torch_state,
            "sklearn_model": sklearn_model,
        }

        artifact_path = self.save_model(model_name, bundle)

        return TrainingResult(
            model_name=model_name,
            algorithm=algorithm,
            target_column=target_column,
            feature_columns=feature_columns,
            class_labels=class_labels,
            accuracy=round(acc, 4),
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            roc_auc=round(roc_auc, 4) if roc_auc is not None else None,
            confusion_matrix=cm,
            loss_history=loss_history,
            training_time_sec=round(training_time, 3),
            inference_time_ms=round(t_inf_ms, 4),
            artifact_path=str(artifact_path),
            bundle=bundle,
        )

    def save_model(self, model_name: str, bundle: dict[str, Any]) -> Path:
        """Persist trained model bundle safely inside saved_models/."""
        safe_stem = "".join(c if c.isalnum() or c in {"-", "_"} else "_" for c in model_name).strip("_")
        if not safe_stem:
            safe_stem = "neurogen_model"
        target_path = safe_resolve_in_dir(self.models_dir, f"{safe_stem}.joblib")
        joblib.dump(bundle, target_path)
        logger.info("Saved neural artifact to %s", target_path)
        return target_path

    def load_model(self, artifact_path_or_name: str) -> dict[str, Any]:
        """Load a persisted model bundle from saved_models/."""
        candidate = Path(artifact_path_or_name)
        filename = candidate.name if candidate.suffix == ".joblib" else f"{candidate.name}.joblib"
        resolved = safe_resolve_in_dir(self.models_dir, filename)
        if not resolved.exists():
            raise FileNotFoundError(f"Model artifact not found: {resolved.name}")
        return joblib.load(resolved)

    def predict_single(self, bundle: dict[str, Any], features: dict[str, Any]) -> NeuralPredictionResult:
        """Run single-record prediction and return class probabilities and latency."""
        df_in = pd.DataFrame([features])
        return self.predict_batch(bundle, df_in)[0]

    def predict_batch(self, bundle: dict[str, Any], df: pd.DataFrame) -> list[NeuralPredictionResult]:
        """Run batch prediction over a DataFrame."""
        norm_df = self._normalize_input_df(
            df, bundle["numeric_cols"], bundle["categorical_cols"]
        )
        X_proc = bundle["preprocessor"].transform(norm_df).astype(np.float32)

        t0 = time.perf_counter()
        if bundle.get("torch_state") is not None:
            ts = bundle["torch_state"]
            net = TabularMLP(
                input_dim=ts["input_dim"],
                num_classes=ts["num_classes"],
                hidden_dims=tuple(ts["hidden_dims"]),
            ).to(self.device)
            net.load_state_dict(ts["state_dict"])
            net.eval()
            with torch.no_grad():
                logits = net(torch.from_numpy(X_proc).to(self.device))
                probs = torch.softmax(logits, dim=1).cpu().numpy()
        else:
            probs = bundle["sklearn_model"].predict_proba(X_proc)

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_sample_ms = total_ms / max(len(df), 1)
        class_labels: list[str] = bundle["class_labels"]

        results: list[NeuralPredictionResult] = []
        for row_probs in probs:
            best_idx = int(np.argmax(row_probs))
            prob_map = {
                class_labels[i]: round(float(row_probs[i]), 4)
                for i in range(len(class_labels))
            }
            results.append(
                NeuralPredictionResult(
                    predicted_label=class_labels[best_idx],
                    confidence=round(float(row_probs[best_idx]), 4),
                    probabilities=prob_map,
                    inference_time_ms=round(per_sample_ms, 4),
                )
            )
        return results
