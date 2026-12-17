import pytest
from fastapi.testclient import TestClient

from src.agents.orchestrator import Orchestrator
from src.api.main import app

OK = {"outlet_temp": 80.0, "flow_rate": 24.0, "pressure": 2.5}
FRESH = {"outlet_temp": 1.0, "flow_rate": 1.0, "pressure": 1.0}  # age in seconds


def test_fresh_normal_reading_is_normal():
    result = Orchestrator().run("check", OK, ages=FRESH)
    assert result["safety_status"] == "NORMAL"


def test_old_normal_reading_is_insufficient_data():
    result = Orchestrator().run("check", OK, ages={**FRESH, "outlet_temp": 45.0})
    assert result["safety_status"] == "INSUFFICIENT_DATA"
    assert result["ml_result"] is None  # never score a mix of old and new values


def test_old_trip_value_still_holds_and_is_marked_not_live():
    result = Orchestrator().run("check", {**OK, "outlet_temp": 96.5}, ages={**FRESH, "outlet_temp": 45.0})
    assert result["safety_status"] == "HOLD_FOR_OPERATOR_APPROVAL"
    assert any("Last known outlet_temp was 96.5 C" in a and "not live" in a for a in result["recommended_actions"])
    assert any("45 s old" in a for a in result["recommended_actions"])


def test_flow_goes_stale_sooner_than_temperature():
    run = Orchestrator().run
    assert run("check", OK, ages={**FRESH, "outlet_temp": 10.0})["safety_status"] == "NORMAL"
    assert run("check", OK, ages={**FRESH, "flow_rate": 10.0})["safety_status"] == "INSUFFICIENT_DATA"


@pytest.mark.parametrize("ages", [{}, {**FRESH, "pressure": -5.0}, {**FRESH, "pressure": float("nan")}])
def test_unknown_or_impossible_age_is_never_normal(ages):
    assert Orchestrator().run("check", OK, ages=ages)["safety_status"] == "INSUFFICIENT_DATA"


def test_api_accepts_ages():
    body = {"query": "check", "telemetry": OK, "age_seconds": {**FRESH, "flow_rate": 60}}
    r = TestClient(app).post("/agent/diagnose", json=body)
    assert r.status_code == 200
    assert r.json()["safety_status"] == "INSUFFICIENT_DATA"
