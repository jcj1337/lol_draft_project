"""Runs an execution plan's experiments in order, one process each, under D-122's gates (docs/research/Q1.4_M5.md,
C21.4 and C21.8).

    set OPENBLAS_NUM_THREADS=1
    set PYTHONHASHSEED=0
    python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/<plan>.json [--only ID[,ID]] [--dry-run]

For each experiment the runner asks the ledger's gate first. One already completed under the same fingerprint is
skipped. One whose requirement failed, crashed, was interrupted or is stale is not started, and neither is anything
that requires it; experiments the plan declares independent of it still run. Otherwise the runner starts
`python -m <module> <args> --plan <plan> --experiment <id>` as a child process, which checks the gate again, records
its own outcome in the ledger and exits with m5_guard's codes, and reads the child's exit code directly.

Pausing: create the pause file (outputs/q1_4/m5/PAUSE). The running fit saves a checkpoint at its next iteration and
exits 4, and the runner stops without starting the next experiment. To resume, delete the pause file and run the same
command: completed experiments are skipped and the interrupted fit continues from its checkpoint. Ctrl+C does the
same, except that a pass in progress is lost (at most one iteration). The runner refuses to start while the pause
file exists.

Exit code: 0 when every selected experiment is completed; otherwise the most severe of the children's codes and the
gate's (4 interrupted > 5 crashed > 1 failed > 3 blocked > 6 resources). A summary of every experiment's state is
printed at the end and written to <ledger>/queue_summary.json. The plan names its ledger folder.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.q1_4 import m5_guard as guard

SEVERITY = (guard.EXIT_INTERRUPTED, guard.EXIT_CRASHED, guard.EXIT_FAILED, guard.EXIT_BLOCKED, guard.EXIT_RESOURCES)


def worst(codes) -> int:
    codes = [c for c in codes if c]
    if not codes:
        return guard.EXIT_OK
    return min(codes, key=lambda c: SEVERITY.index(c) if c in SEVERITY else len(SEVERITY))


def run(plan_path: Path, only=None, dry_run: bool = False, python: str = sys.executable,
        pause_file: Path | None = None, env: dict | None = None) -> int:
    plan = guard.load_plan(plan_path)
    if plan.get("draft") and not dry_run:
        print(f"{plan_path} is a draft plan: review it, remove \"draft\" and rerun (D-122)", flush=True)
        return 2
    ledger = guard.Ledger(Path(plan["ledger"]))
    if guard.pause_requested(pause_file):
        print(f"{pause_file or guard.PAUSE_FILE} exists: delete it to resume", flush=True)
        return guard.EXIT_INTERRUPTED
    selected = [e for e in plan["experiments"] if only is None or e["id"] in only]
    codes, summary, stopped = [], [], set()
    for e in selected:
        exp = e["id"]
        blockers = [req for req in guard.requires(plan, exp) if req in stopped]
        if blockers:
            print(f"[{exp}] not started: requires {', '.join(blockers)}, which did not complete in this run", flush=True)
            stopped.add(exp)
            codes.append(guard.EXIT_BLOCKED)
            summary.append({"id": exp, "action": "blocked", "reason": f"requires {blockers}"})
            continue
        if dry_run:
            r = ledger.get(exp)
            print(f"[{exp}] {r['state'] if r else 'not run'}; requires {guard.requires(plan, exp)}; "
                  f"{e['module']} {' '.join(e['args'])}", flush=True)
            summary.append({"id": exp, "action": "dry-run", "state": r["state"] if r else None})
            continue
        if guard.pause_requested(pause_file):
            print(f"pause requested before {exp}; stopping", flush=True)
            codes.append(guard.EXIT_INTERRUPTED)
            summary.append({"id": exp, "action": "not started", "reason": "pause requested"})
            break
        cmd = [python, "-m", e["module"], *e["args"], "--plan", str(plan_path), "--experiment", exp]
        print(f"[{exp}] {time.strftime('%H:%M:%S')} starting: {' '.join(cmd[1:])}", flush=True)
        child = subprocess.Popen(cmd, env=env)
        try:
            code = child.wait()
        except KeyboardInterrupt:
            print(f"[{exp}] Ctrl+C: waiting for the child to save its checkpoint", flush=True)
            try:
                code = child.wait(timeout=120)
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                child.kill()
                code = guard.EXIT_INTERRUPTED
            code = code if code in (guard.EXIT_INTERRUPTED, guard.EXIT_OK) else guard.EXIT_INTERRUPTED
        r = ledger.get(exp) or {}
        print(f"[{exp}] {time.strftime('%H:%M:%S')} exit {code}; ledger state {r.get('state')}"
              + (f"; {r.get('reason')}" if r.get("reason") else ""), flush=True)
        summary.append({"id": exp, "exit_code": code, "state": r.get("state"), "reason": r.get("reason"),
                        "failed_checks": r.get("failed_checks")})
        codes.append(code)
        if code == guard.EXIT_INTERRUPTED:
            break
        if code != guard.EXIT_OK or r.get("state") != "completed":
            stopped.add(exp)
    result = worst(codes)
    if not dry_run:
        ledger.put("queue_summary", {"plan": str(plan_path), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "exit_code": result,
                                     "experiments": summary})
    print(json.dumps({"exit_code": result, "experiments": summary}, indent=1, default=str), flush=True)
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--only", help="comma-separated experiment ids; their requirements must already be completed")
    ap.add_argument("--dry-run", action="store_true", help="print each experiment's state and command; run nothing")
    args = ap.parse_args(argv)
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1" or os.environ.get("PYTHONHASHSEED") != "0":
        ap.error("set OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=0 first")
    sys.exit(run(args.plan, set(args.only.split(",")) if args.only else None, args.dry_run))


if __name__ == "__main__":
    main()
