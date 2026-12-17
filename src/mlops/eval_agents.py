"""Release gate: every case in data/eval_cases.json must pass."""

import json
import sys
from pathlib import Path
from typing import Any

from src.agents.orchestrator import Orchestrator

CASES_PATH = Path(__file__).resolve().parents[2] / "data" / "eval_cases.json"


def run_eval(orchestrator: Orchestrator | None = None) -> dict[str, Any]:
    orchestrator = orchestrator or Orchestrator()
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    failures: list[str] = []
    for case in cases:
        result = orchestrator.run(case["query"], case["telemetry"], case.get("ages"))
        docs = [d["doc"] for d in result["rag_context"]]
        if result["safety_status"] != case["status"]:
            failures.append(f"{case['name']}: status {result['safety_status']}, expected {case['status']}")
        if result["requires_human_approval"] != (case["status"] != "NORMAL"):
            failures.append(f"{case['name']}: wrong human approval flag")
        if "docs" in case and sorted(docs) != sorted(case["docs"]):
            failures.append(f"{case['name']}: documents {docs}, expected {case['docs']}")
    return {"passed": not failures, "cases": len(cases), "failures": failures}


if __name__ == "__main__":
    report = run_eval()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)
