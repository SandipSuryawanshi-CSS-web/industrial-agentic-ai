import numpy as np
import pytest

from src.ml.anomaly import AnomalyModel, score_telemetry
from src.ml.train import evaluate, passes_gate, train
from src.mlops.drift import compute_feature_drift
from src.plant import limit_breaches

OK = {"outlet_temp": 80.0, "flow_rate": 24.0, "pressure": 2.5}


def test_committed_model_passes_the_gate():
    assert passes_gate(evaluate(AnomalyModel.load()))


def test_training_reproduces_the_committed_model(tmp_path):
    model, _ = train(tmp_path / "model.json")
    committed = AnomalyModel.load()
    assert np.allclose(model.mean, committed.mean)
    assert np.allclose(model.covariance, committed.covariance)
    assert model.threshold == pytest.approx(committed.threshold)


def test_model_finds_what_limits_miss():
    reading = {"outlet_temp": 84.5, "flow_rate": 28.5, "pressure": 2.5}
    assert limit_breaches(reading) == []
    assert score_telemetry(reading)["is_anomaly"] is True
    assert score_telemetry(OK)["is_anomaly"] is False


@pytest.mark.parametrize("bad", [{}, {"temp": 150.0}, {**OK, "pressure": float("nan")}, {**OK, "extra": 1.0}])
def test_score_refuses_to_guess(bad):
    with pytest.raises(ValueError):
        score_telemetry(bad)


@pytest.mark.parametrize(
    "tag,value,level",
    [
        ("outlet_temp", 88.0, None),
        ("outlet_temp", 88.1, "HIGH"),
        ("outlet_temp", 95.0, "HIGH"),
        ("outlet_temp", 95.1, "TRIP"),
        ("outlet_temp", 71.9, "LOW"),
        ("flow_rate", 18.0, None),
        ("flow_rate", 17.9, "LOW"),
        ("pressure", 4.2, None),
        ("pressure", 4.21, "TRIP"),
    ],
)
def test_limit_boundaries(tag, value, level):
    assert [b["level"] for b in limit_breaches({tag: value})] == ([level] if level else [])


def test_drift():
    assert compute_feature_drift([80, 81, 79], [95, 96, 97])["drift_detected"] is True
    assert compute_feature_drift([80, 81, 79], [80.2, 80.4, 79.9])["drift_detected"] is False
    assert compute_feature_drift([80, 80, 80], [80.0])["drift_detected"] is False
    for baseline, current in ([], [1]), ([1, 2], []), ([1, float("nan")], [1]):
        with pytest.raises(ValueError):
            compute_feature_drift(baseline, current)
