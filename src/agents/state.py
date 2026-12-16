from typing import Any, Dict, List, Optional, TypedDict


class AgentState(TypedDict, total=False):
    query: str
    telemetry: Dict[str, float]
    data_problems: List[str]
    breaches: List[Dict[str, Any]]
    ml_result: Optional[Dict[str, Any]]
    rag_context: List[Dict[str, str]]
    safety_status: str
    requires_human_approval: bool
    recommended_actions: List[str]
    summary: Optional[str]
    trace: List[str]
