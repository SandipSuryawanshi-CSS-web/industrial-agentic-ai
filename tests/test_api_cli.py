import json

from fastapi.testclient import TestClient

from src.api.main import app
from src.cli import main

client = TestClient(app)
OK = {"outlet_temp": 80.0, "flow_rate": 24.0, "pressure": 2.5}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_diagnose():
    r = client.post("/agent/diagnose", json={"query": "High outlet_temp", "telemetry": {**OK, "outlet_temp": 97}})
    assert r.status_code == 200
    assert r.json()["safety_status"] == "HOLD_FOR_OPERATOR_APPROVAL"


def test_diagnose_without_telemetry_is_not_normal():
    r = client.post("/agent/diagnose", json={"query": "Is the dryer ok?"})
    assert r.json()["safety_status"] == "INSUFFICIENT_DATA"


def test_bad_requests_are_rejected():
    assert client.post("/predict-anomaly", json={"telemetry": {"temp": 150}}).status_code == 422
    assert client.post("/agent/diagnose", json={"query": ""}).status_code == 422
    nan = '{"query": "x", "telemetry": {"pressure": NaN}}'
    headers = {"content-type": "application/json"}
    assert client.post("/agent/diagnose", content=nan, headers=headers).status_code == 422


def test_cli(capsys):
    assert main(["eval"]) == 0
    capsys.readouterr()
    assert main(["diagnose", "--query", "High outlet_temp", "--temp", "96.5"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["telemetry"] == {"outlet_temp": 96.5}
    assert result["safety_status"] == "HOLD_FOR_OPERATOR_APPROVAL"
    assert main(["score", "--temp", "80"]) == 2
    assert "missing" in capsys.readouterr().err
    assert main(["simulate", "--scenario", "strainer_blocked", "--count", "3"]) == 0
    assert {r["status"] for r in json.loads(capsys.readouterr().out)} == {"HOLD_FOR_OPERATOR_APPROVAL"}
