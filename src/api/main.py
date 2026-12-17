from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, FiniteFloat

from src.agents.orchestrator import Orchestrator
from src.ml.anomaly import get_model, score_telemetry

get_model()  # fail at startup, not on the first request, if the model file is missing or invalid
orchestrator = Orchestrator.from_env()
app = FastAPI(title="Industrial Agentic AI", version="2.0.0")


@app.exception_handler(RequestValidationError)
def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    """The default handler echoes the input, which crashes when the input is NaN."""
    detail = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


class TelemetryRequest(BaseModel):
    telemetry: dict[str, FiniteFloat] = Field(max_length=50)


class DiagnoseRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    telemetry: dict[str, FiniteFloat] = Field(default_factory=dict, max_length=50)
    age_seconds: dict[str, FiniteFloat] | None = Field(default=None, max_length=50)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict-anomaly")
def predict_anomaly(req: TelemetryRequest) -> dict[str, Any]:
    try:
        return score_telemetry(req.telemetry)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.post("/agent/diagnose")
def diagnose(req: DiagnoseRequest) -> dict[str, Any]:
    return dict(orchestrator.run(req.query, req.telemetry, req.age_seconds))
