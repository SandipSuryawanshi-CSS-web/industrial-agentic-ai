from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    query: str
    telemetry: dict[str, float]
    ages: dict[str, float] | None
    not_live: list[str]
    data_problems: list[str]
    breaches: list[dict[str, Any]]
    ml_result: dict[str, Any] | None
    rag_context: list[dict[str, str]]
    safety_status: str
    requires_human_approval: bool
    recommended_actions: list[str]
    summary: str | None
    trace: list[str]
