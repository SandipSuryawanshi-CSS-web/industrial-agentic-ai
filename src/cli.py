import argparse
import json
import sys
from typing import Any

from src.agents.orchestrator import Orchestrator
from src.ml.anomaly import score_telemetry
from src.ml.train import train
from src.mlops.drift import compute_feature_drift
from src.mlops.eval_agents import run_eval
from src.plant import FEATURES
from src.telemetry.simulator import SCENARIOS, readings

_FLAGS = {"outlet_temp": "temp", "flow_rate": "flow", "pressure": "pressure"}


def _add_tags(parser: argparse.ArgumentParser) -> None:
    for tag in FEATURES:
        parser.add_argument(f"--{_FLAGS[tag]}", dest=tag, type=float, help=f"{tag} reading")


def _telemetry(args: argparse.Namespace) -> dict[str, float]:
    """Only tags the user supplied. Missing ones are reported, never filled in."""
    return {tag: getattr(args, tag) for tag in FEATURES if getattr(args, tag) is not None}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="Industrial agentic AI demo")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("diagnose", help="run all agents on an alert")
    p.add_argument("--query", required=True)
    _add_tags(p)
    p.add_argument("--age", type=float, help="age of the readings in seconds; not checked if omitted")

    _add_tags(sub.add_parser("score", help="score one reading with the anomaly model"))

    p = sub.add_parser("simulate", help="generate readings, then diagnose or publish them")
    p.add_argument("--scenario", choices=SCENARIOS, default="normal")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--mqtt-host", help="publish to this MQTT broker instead of diagnosing")

    p = sub.add_parser("drift", help="compare current values with a baseline")
    p.add_argument("--baseline", nargs="+", type=float, required=True)
    p.add_argument("--current", nargs="+", type=float, required=True)
    p.add_argument("--threshold", type=float, default=1.0, help="allowed shift in standard deviations")

    sub.add_parser("train", help="retrain the model; saves only if it passes the gate")
    sub.add_parser("eval", help="run the agent release gate")
    sub.add_parser("index", help="upload data/docs to Azure AI Search")
    return parser


def _run(args: argparse.Namespace) -> Any:
    if args.command == "diagnose":
        telemetry = _telemetry(args)
        ages = None if args.age is None else dict.fromkeys(telemetry, args.age)
        return Orchestrator.from_env().run(args.query, telemetry, ages)
    if args.command == "score":
        return score_telemetry(_telemetry(args))
    if args.command == "simulate":
        data = readings(args.scenario, args.count, args.seed)
        if args.mqtt_host:
            from src.telemetry.mqtt import publish

            return {"published": publish(data, args.mqtt_host)}
        orchestrator = Orchestrator()
        return [{**r, "status": orchestrator.run("Simulated reading", r)["safety_status"]} for r in data]
    if args.command == "drift":
        return compute_feature_drift(args.baseline, args.current, args.threshold)
    if args.command == "train":
        return train()[1]
    if args.command == "eval":
        return run_eval()
    from src.rag.azure_search import build_index
    from src.settings import Settings

    return {"indexed": build_index(Settings.from_env())}


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 1 if args.command == "eval" and not result["passed"] else 0


if __name__ == "__main__":
    sys.exit(main())
