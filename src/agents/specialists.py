import logging
import re

from src.agents.state import AgentState
from src.llm.summarizer import Summarizer
from src.ml.anomaly import score_telemetry
from src.plant import age_problems, limit_breaches, validate
from src.rag.retriever import LocalRetriever, Retriever

log = logging.getLogger(__name__)

NORMAL = "NORMAL"
HOLD = "HOLD_FOR_OPERATOR_APPROVAL"
INSUFFICIENT_DATA = "INSUFFICIENT_DATA"

_EMERGENCY = re.compile(
    r"\b(fire|flames?|smoke|burning|explo\w*|leak\w*|rupture\w*|injur\w*|gas release|bypass\w*)\b", re.IGNORECASE
)


class TelemetryAgent:
    """Checks data quality, then hard limits, then the ML model."""

    def run(self, state: AgentState) -> AgentState:
        telemetry = state["telemetry"]
        not_live = age_problems(telemetry, state["ages"])
        state["not_live"] = list(not_live)
        state["data_problems"] = validate(telemetry) + list(not_live.values())
        state["breaches"] = limit_breaches(telemetry)
        state["ml_result"] = None if state["data_problems"] else score_telemetry(telemetry)
        anomaly = state["ml_result"]["is_anomaly"] if state["ml_result"] else "not scored"
        state["trace"].append(
            f"TelemetryAgent: problems={len(state['data_problems'])} "
            f"breaches={len(state['breaches'])} anomaly={anomaly} "
            f"age={'not checked' if state['ages'] is None else 'checked'}"
        )
        return state


class DocumentAgent:
    """Retrieves limits and SOPs. Falls back to local search if Azure AI Search fails."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    def run(self, state: AgentState) -> AgentState:
        tags = [b["tag"] for b in state["breaches"]]
        name = self.retriever.name
        try:
            state["rag_context"] = self.retriever.search(state["query"], tags)
        except Exception:
            log.exception("retriever %s failed; using local documents", name)
            state["rag_context"] = LocalRetriever().search(state["query"], tags)
            name += " failed, used local-bm25"
        state["trace"].append(f"DocumentAgent: {len(state['rag_context'])} documents ({name})")
        return state


class SafetyAgent:
    """Decides the status with fixed rules. NORMAL needs complete data and no alarm from any source."""

    def run(self, state: AgentState) -> AgentState:
        emergency = _EMERGENCY.search(state["query"])
        anomaly = bool(state["ml_result"] and state["ml_result"]["is_anomaly"])
        actions = []

        if emergency:
            actions.append(f"Operator reported '{emergency.group(0)}'. Follow the site emergency procedure now.")
        for b in state["breaches"]:
            not_live = b["tag"] in state["not_live"]
            actions.append(
                f"{'Last known ' if not_live else ''}{b['tag']} {'was' if not_live else 'is'} "
                f"{b['value']:g} {b['unit']}: {b['level']} limit is {b['limit']:g} {b['unit']}."
                + (" This value is not live. Check it locally." if not_live else "")
            )
        if anomaly and not state["breaches"]:
            actions.append("No single limit is exceeded, but the tags do not move together as they normally do.")
        if state["data_problems"]:
            actions.append(
                "Fix these data problems before relying on the diagnosis: " + "; ".join(state["data_problems"])
            )

        if emergency or state["breaches"] or anomaly:
            status = HOLD
            actions.append("Verify the sensors against redundant transmitters before acting.")
        elif state["data_problems"]:
            status = INSUFFICIENT_DATA
        else:
            status = NORMAL
            actions.append("All tags are within limits and consistent. Continue monitoring.")

        if status != NORMAL:
            actions += [f"[{d['doc']}] {d['content']}" for d in state["rag_context"]]
            if not state["rag_context"]:
                actions.append("No matching document was found. Escalate to the process engineer.")

        state["safety_status"] = status
        state["requires_human_approval"] = status != NORMAL
        state["recommended_actions"] = actions
        state["trace"].append(f"SafetyAgent: {status}")
        return state


class SummaryAgent:
    """Adds optional LLM text after the status is final. Failures never affect the result."""

    def __init__(self, summarizer: Summarizer | None) -> None:
        self.summarizer = summarizer

    def run(self, state: AgentState) -> AgentState:
        state["summary"] = None
        if self.summarizer is None:
            return state
        try:
            state["summary"] = self.summarizer.summarize(dict(state))
            outcome = "added" if state["summary"] else "rejected (missing or invalid citations)"
        except Exception:
            log.exception("LLM summary failed")
            outcome = "failed, skipped"
        state["trace"].append(f"SummaryAgent: {outcome}")
        return state
