from collections.abc import Mapping

from src.agents.specialists import DocumentAgent, SafetyAgent, SummaryAgent, TelemetryAgent
from src.agents.state import AgentState
from src.llm.summarizer import Summarizer
from src.rag.retriever import LocalRetriever, Retriever
from src.settings import Settings


class Orchestrator:
    """Runs the agents in a fixed order: telemetry, documents, safety, then the optional summary."""

    def __init__(self, retriever: Retriever | None = None, summarizer: Summarizer | None = None) -> None:
        self.agents = [
            TelemetryAgent(),
            DocumentAgent(retriever or LocalRetriever()),
            SafetyAgent(),
            SummaryAgent(summarizer),
        ]

    @classmethod
    def from_env(cls) -> Orchestrator:
        settings = Settings.from_env()
        retriever = None
        if settings.use_search:
            from src.rag.azure_search import AzureSearchRetriever

            retriever = AzureSearchRetriever(settings)
        return cls(retriever, Summarizer(settings) if settings.use_llm else None)

    def run(self, query: str, telemetry: Mapping[str, float] | None = None) -> AgentState:
        state: AgentState = {"query": query, "telemetry": dict(telemetry or {}), "trace": []}
        for agent in self.agents:
            state = agent.run(state)
        return state
