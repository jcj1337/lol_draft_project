"""A stand-in long experiment for tests/test_m5_guard.py's pause test. It follows scripts.q1_4.m5's protocol (gate,
begin, outcome, exit code) and does --steps short steps, saving the step count to --checkpoint and appending it to
--step-log after each one. When the pause file exists it records "interrupted" and exits 4; a later start resumes
from the checkpoint. --linger keeps the process alive that long after it records its outcome, as a CUDA process
does while it releases the device.

    python -m tests.m5_queue_worker --steps K --checkpoint FILE --step-log FILE --pause-file FILE [--linger SECONDS]
        --plan PLAN --experiment ID
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from scripts.q1_4 import m5_guard as guard
from tests.m5_queue_child import log_spawn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--step-log", type=Path, required=True)
    ap.add_argument("--pause-file", type=Path, required=True)
    ap.add_argument("--linger", type=float, default=0.0)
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
    step = first = int(args.checkpoint.read_text()) if args.checkpoint.exists() else 0
    while step < args.steps:
        if guard.pause_requested(args.pause_file):
            ledger.finish(args.experiment, "interrupted", guard.EXIT_INTERRUPTED, reason="pause requested",
                          extra={"resumed_from": first, "step": step})
            time.sleep(args.linger)
            sys.exit(guard.EXIT_INTERRUPTED)
        time.sleep(0.05)
        step += 1
        tmp = args.checkpoint.with_name(args.checkpoint.name + ".tmp")
        tmp.write_text(str(step))
        os.replace(tmp, args.checkpoint)
        with open(args.step_log, "a", encoding="utf-8") as f:
            f.write(f"{step}\n")
    ledger.finish(args.experiment, "completed", guard.EXIT_OK, extra={"resumed_from": first, "step": step})
    sys.exit(guard.EXIT_OK)


if __name__ == "__main__":
    main()
