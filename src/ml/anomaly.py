"""Multivariate anomaly detector based on squared Mahalanobis distance.

It learns how the tags normally move together, so it can flag a combination that is
wrong even when each tag is inside its own limits. NumPy only, and stored as plain JSON.
"""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from src.plant import FEATURES, validate

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "anomaly_model.json"


@dataclass(frozen=True)
class AnomalyModel:
    features: list[str]
    mean: list[float]
    covariance: list[list[float]]
    threshold: float

    @classmethod
    def fit(cls, train: np.ndarray, calibration: np.ndarray, quantile: float = 0.995) -> AnomalyModel:
        """Fit on one normal sample and set the threshold on a separate one."""
        model = cls(list(FEATURES), train.mean(axis=0).tolist(), np.cov(train, rowvar=False).tolist(), 0.0)
        threshold = float(np.quantile(model.distances(calibration), quantile))
        return cls(model.features, model.mean, model.covariance, threshold)

    def distances(self, x: np.ndarray) -> np.ndarray:
        delta = np.atleast_2d(x) - np.array(self.mean)
        return np.einsum("ij,ij->i", delta, np.linalg.solve(np.array(self.covariance), delta.T).T)

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> AnomalyModel:
        model = cls(**json.loads(path.read_text(encoding="utf-8")))
        if model.features != FEATURES:
            raise ValueError(f"model features {model.features} do not match plant tags {FEATURES}; retrain it")
        return model


@lru_cache(maxsize=1)
def get_model() -> AnomalyModel:
    return AnomalyModel.load()


def score_telemetry(telemetry: Mapping[str, float]) -> dict[str, Any]:
    """Score one complete reading. Raises ValueError rather than guessing missing values."""
    problems = validate(telemetry)
    if problems:
        raise ValueError("; ".join(problems))
    model = get_model()
    x = np.array([telemetry[name] for name in FEATURES])
    distance = float(model.distances(x)[0])
    z = (x - np.array(model.mean)) / np.sqrt(np.diag(model.covariance))
    return {
        "is_anomaly": distance > model.threshold,
        "distance": round(distance, 3),
        "threshold": round(model.threshold, 3),
        "z_scores": {name: round(float(v), 2) for name, v in zip(FEATURES, z, strict=True)},
    }
