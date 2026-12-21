"""A stand-in experiment for tests/test_m5_guard.py: it follows scripts.q1_4.m5's protocol (gate, begin, outcome,
exit code) without fitting anything.

    python -m tests.m5_queue_child --exit CODE [--crash] [--interrupt-once FLAG] [--device D] [--param P]
        --plan PLAN --experiment ID

Every start appends the experiment id to the file named by $M5_SPAWN_LOG, if set, before the gate is asked.
--interrupt-once: if FLAG exists, delete it and stop as interrupted (exit 4). --device and --param only change the
plan entry, as a configuration change would.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from scripts.q1_4 import m5_guard as guard


def log_spawn(exp_id: str) -> None:
    if os.environ.get("M5_SPAWN_LOG"):
        with open(os.environ["M5_SPAWN_LOG"], "a", encoding="utf-8") as f:
            f.write(exp_id + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exit", type=int, default=0)
    ap.add_argument("--crash", action="store_true")
    ap.add_argument("--interrupt-once", type=Path)
    ap.add_argument("--device")
    ap.add_argument("--param")
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--experiment", required=True)
    args = ap.parse_args()
    log_spawn(args.experiment)
    plan = guard.load_plan(args.plan)
    ledger = guard.Ledger(Path(plan["ledger"]))
    fps = guard.plan_fingerprints(plan)
    g = guard.gate(ledger, plan, args.experiment, fps)
    if g.action != "run":
        sys.exit(g.exit_code)
    ledger.begin(args.experiment, fps[args.experiment], sys.argv[1:])
    if args.crash:
        try:
            raise RuntimeError("planted crash")
        except RuntimeError:
            ledger.finish(args.experiment, "crashed", guard.EXIT_CRASHED, reason="planted crash",
                          extra={"failure_log": str(ledger.crash_log(args.experiment))})
            sys.exit(guard.EXIT_CRASHED)
    code = args.exit
    if args.interrupt_once and args.interrupt_once.exists():
        args.interrupt_once.unlink()
        code = guard.EXIT_INTERRUPTED
    state = {guard.EXIT_OK: "completed", guard.EXIT_FAILED: "failed", guard.EXIT_INTERRUPTED: "interrupted"}[code]
    ledger.finish(args.experiment, state, code, failed_checks=["planted check"] if code == guard.EXIT_FAILED else [])
    sys.exit(code)


if __name__ == "__main__":
    main()
