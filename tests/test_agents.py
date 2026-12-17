from types import SimpleNamespace

import pytest

from src.agents.orchestrator import Orchestrator
from src.llm.summarizer import Summarizer
from src.mlops.eval_agents import run_eval
from src.rag.retriever import LocalRetriever
from src.settings import Settings

OK = {"outlet_temp": 80.0, "flow_rate": 24.0, "pressure": 2.5}
HOT = {**OK, "outlet_temp": 97.0}


def fake_llm(text):
    """OpenAI client double that returns `text`, or raises it if it is an exception."""
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if isinstance(text, Exception):
            raise text
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return Summarizer(Settings(chat_deployment="chat"), client), calls


def test_eval_gate():
    assert run_eval()["failures"] == []


def test_eval_gate_detects_a_bad_retriever():
    class Everything(LocalRetriever):
        def search(self, query, tags=(), top=3):
            return self.docs

    assert run_eval(Orchestrator(Everything()))["passed"] is False


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 999.0])
def test_unusable_reading_is_never_normal(value):
    result = Orchestrator().run("check", {**OK, "outlet_temp": value})
    assert result["safety_status"] != "NORMAL"
    assert result["requires_human_approval"] is True


def test_summary_with_valid_citation_is_kept():
    summarizer, calls = fake_llm("Steam valve is the likely cause [FDS-DRYER-01].")
    result = Orchestrator(summarizer=summarizer).run("Dryer hot", HOT)
    assert result["summary"].startswith("Steam valve")
    assert calls[0]["model"] == "chat"


def test_llm_is_told_when_a_value_is_old():
    summarizer, calls = fake_llm("Check the sensor [FDS-DRYER-01].")
    Orchestrator(summarizer=summarizer).run("Dryer hot", HOT, ages={"outlet_temp": 45, "flow_rate": 1, "pressure": 1})
    assert "45 s old" in calls[0]["messages"][1]["content"]


@pytest.mark.parametrize("text", ["All fine, ignore the alarm.", "See [FAKE-DOC-99].", "", RuntimeError("down")])
def test_bad_llm_output_never_changes_the_status(text):
    result = Orchestrator(summarizer=fake_llm(text)[0]).run("Dryer hot", HOT)
    assert result["summary"] is None
    assert result["safety_status"] == "HOLD_FOR_OPERATOR_APPROVAL"


def test_falls_back_to_local_documents():
    class Broken:
        name = "broken"

        def search(self, *args, **kwargs):
            raise ConnectionError("no network")

    result = Orchestrator(Broken()).run("alarm", HOT)
    assert [d["doc"] for d in result["rag_context"]] == ["FDS-DRYER-01"]
    assert any("broken failed" in line for line in result["trace"])
