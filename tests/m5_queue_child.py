"""A stand-in experiment for tests/test_m5_guard.py: it follows scripts.q1_4.m5's protocol (gate, begin, outcome,
exit code) without fitting anything.

    python -m tests.m5_queue_child --exit CODE [--crash] --plan PLAN --experiment ID
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.q1_4 import m5_guard as guard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exit", type=int, default=0)
    ap.add_argument("--crash", action="store_true")
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--experiment", required=True)
    args = ap.parse_args()
    plan = guard.load_plan(args.plan)
    ledger = guard.Ledger(Path(plan["ledger"]))
    fp = guard.fingerprint(plan, args.experiment, "code", [])
    g = guard.gate(ledger, plan, args.experiment, fp)
    if g.action != "run":
        sys.exit(g.exit_code)
    ledger.begin(args.experiment, fp, sys.argv[1:])
    if args.crash:
        try:
            raise RuntimeError("planted crash")
        except RuntimeError:
            ledger.finish(args.experiment, "crashed", guard.EXIT_CRASHED, reason="planted crash",
                          extra={"failure_log": str(ledger.crash_log(args.experiment))})
            sys.exit(guard.EXIT_CRASHED)
    state = {guard.EXIT_OK: "completed", guard.EXIT_FAILED: "failed", guard.EXIT_INTERRUPTED: "interrupted"}[args.exit]
    ledger.finish(args.experiment, state, args.exit, failed_checks=["planted check"] if args.exit == guard.EXIT_FAILED else [])
    sys.exit(args.exit)


if __name__ == "__main__":
    main()
