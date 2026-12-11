"""CLI for Flake Quarantine Bayesian Gate."""
import argparse
import json
from typing import Any, Dict, List, Optional
from .core import BayesianFlakeGate, TestRunObservation

_DEMO_OBS: List[Dict[str, Any]] = [
    {"test_id": "test_auth_token_refresh", "passed_count": 3, "failed_count": 0, "historical_passes": 200, "historical_failures": 1},
    {"test_id": "test_browser_ws_race", "passed_count": 2, "failed_count": 1, "historical_passes": 85, "historical_failures": 15},
    {"test_id": "test_billing_invoice_total", "passed_count": 0, "failed_count": 4, "historical_passes": 150, "historical_failures": 0},
]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Classify CI test failures using Beta-binomial Bayesian gating")
    parser.add_argument("--file", help="Path to JSON file containing a list of TestRunObservation dicts")
    parser.add_argument("--strict-gate", action="store_true", help="Exit 1 if suite gate does not pass")
    args = parser.parse_args(argv)

    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        raw = _DEMO_OBS

    observations = [
        TestRunObservation(
            test_id=str(item["test_id"]),
            passed_count=int(item["passed_count"]),
            failed_count=int(item["failed_count"]),
            historical_passes=int(item.get("historical_passes", 0)),
            historical_failures=int(item.get("historical_failures", 0)),
        )
        for item in raw
    ]
    report = BayesianFlakeGate().evaluate_suite(observations)
    print(json.dumps(report.to_dict(), indent=2))
    if args.strict_gate and not report.gate_passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
