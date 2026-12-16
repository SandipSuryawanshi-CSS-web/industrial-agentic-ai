"""Feature drift, measured in baseline standard deviations."""

from collections.abc import Sequence
from typing import Any

import numpy as np


def compute_feature_drift(
    baseline: Sequence[float], current: Sequence[float], threshold: float = 1.0
) -> dict[str, Any]:
    """Flag drift when the mean moves by more than `threshold` baseline standard deviations.

    A percentage of the mean hides real problems: 80 C to 96 C is only 20%, but passes the trip limit.
    """
    base, curr = np.asarray(baseline, dtype=float), np.asarray(current, dtype=float)
    if base.size < 2 or curr.size < 1:
        raise ValueError("need at least 2 baseline values and 1 current value")
    if not (np.isfinite(base).all() and np.isfinite(curr).all()):
        raise ValueError("values must be finite numbers")
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    # The floor stops a perfectly flat baseline from turning tiny noise into drift.
    std = max(float(base.std(ddof=1)), 0.001 * abs(float(base.mean())), 1e-9)
    shift = float(curr.mean() - base.mean()) / std
    return {
        "baseline_mean": round(float(base.mean()), 4),
        "current_mean": round(float(curr.mean()), 4),
        "shift_in_std": round(shift, 4),
        "drift_detected": abs(shift) > threshold,
    }
