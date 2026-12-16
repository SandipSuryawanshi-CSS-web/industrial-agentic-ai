"""Train, evaluate and gate the anomaly model."""

import os
from pathlib import Path
from typing import Any

import numpy as np

from src.ml.anomaly import MODEL_PATH, AnomalyModel, get_model
from src.plant import FEATURES, limit_breaches
from src.telemetry.simulator import FAULTS, generate

MIN_RECALL = 0.95
MAX_FALSE_ALARM_RATE = 0.02


def evaluate(model: AnomalyModel, n: int = 2000, seed: int = 100) -> dict[str, Any]:
    """Evaluate on data that was not used for fitting or for setting the threshold."""

    def model_flags(x: np.ndarray) -> np.ndarray:
        return model.distances(x) > model.threshold

    def limit_flags(x: np.ndarray) -> np.ndarray:
        return np.array([bool(limit_breaches(dict(zip(FEATURES, row, strict=True)))) for row in x])

    normal = generate("normal", n, seed)
    faults = {name: generate(name, n, seed + i) for i, name in enumerate(FAULTS, start=1)}
    recall = {name: float(model_flags(x).mean()) for name, x in faults.items()}
    return {
        "false_alarm_rate": round(float(model_flags(normal).mean()), 4),
        "recall": {k: round(v, 4) for k, v in recall.items()},
        "limits_only_recall": {k: round(float(limit_flags(x).mean()), 4) for k, x in faults.items()},
        "min_recall": round(min(recall.values()), 4),
    }


def passes_gate(metrics: dict[str, Any]) -> bool:
    return metrics["min_recall"] >= MIN_RECALL and metrics["false_alarm_rate"] <= MAX_FALSE_ALARM_RATE


def train(path: Path = MODEL_PATH, n: int = 5000, seed: int = 42) -> tuple[AnomalyModel, dict[str, Any]]:
    """Train a model and save it only if it passes the quality gate."""
    model = AnomalyModel.fit(generate("normal", n, seed), generate("normal", n, seed + 1))
    metrics = evaluate(model)
    if not passes_gate(metrics):
        raise RuntimeError(f"model failed the quality gate and was not saved: {metrics}")
    model.save(path)
    get_model.cache_clear()
    if os.getenv("MLFLOW_TRACKING_URI"):
        _log_to_mlflow(path, metrics, n, seed)
    return model, metrics


def _log_to_mlflow(path: Path, metrics: dict[str, Any], n: int, seed: int) -> None:
    import mlflow

    mlflow.set_experiment("industrial-anomaly")
    with mlflow.start_run():
        mlflow.log_params({"model": "mahalanobis", "n_train": n, "seed": seed})
        mlflow.log_metrics({"false_alarm_rate": metrics["false_alarm_rate"], "min_recall": metrics["min_recall"]})
        mlflow.log_metrics({f"recall_{k}": v for k, v in metrics["recall"].items()})
        mlflow.log_artifact(str(path))
