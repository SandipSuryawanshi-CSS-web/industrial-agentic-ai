"""Synthetic dryer/CIP telemetry: correlated normal operation plus injected faults."""
from typing import Dict, List, Tuple

import numpy as np

from src.plant import FEATURES

MEAN = np.array([80.0, 24.0, 2.5])
STD = np.array([2.0, 1.5, 0.2])
# More flow cools the outlet and raises pressure.
CORRELATION = np.array([[1.0, -0.8, -0.5], [-0.8, 1.0, 0.6], [-0.5, 0.6, 1.0]])
COVARIANCE = CORRELATION * np.outer(STD, STD)

# Offset added to [outlet_temp, flow_rate, pressure] for each fault.
FAULTS: Dict[str, np.ndarray] = {
    "steam_valve_stuck": np.array([17.0, 0.0, 0.0]),
    "strainer_blocked": np.array([2.0, -9.0, 0.6]),
    "overpressure": np.array([0.0, 0.0, 2.2]),
    # Each tag stays inside its own limits; only the relationship between them is wrong.
    "flow_meter_drift": np.array([4.0, 4.0, 0.0]),
}
SCENARIOS: Tuple[str, ...] = ("normal", *FAULTS)


def generate(scenario: str, n: int, seed: int) -> np.ndarray:
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}")
    data = np.random.default_rng(seed).multivariate_normal(MEAN, COVARIANCE, size=n)
    return data + FAULTS.get(scenario, np.zeros(len(FEATURES)))


def readings(scenario: str, n: int, seed: int) -> List[Dict[str, float]]:
    return [dict(zip(FEATURES, (round(float(v), 3) for v in row))) for row in generate(scenario, n, seed)]
