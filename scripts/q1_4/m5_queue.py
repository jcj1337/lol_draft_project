r"""Runs an execution plan's experiments in order, one process each, under D-122's gates, and pauses, resumes and
reports on them (docs/research/Q1.4_M5.md, C21.4, C21.8 and C21.9). In PowerShell, from lol_draft_project:

    $env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"        (needed only to run)
    .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/d.json [--only ID[,ID]]
    .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/d.json --status
    .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/d.json --pause [--wait SECONDS]
    .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/d.json --gpu-check
    .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/d.json --resume

Running. For each experiment in plan order the runner asks m5_guard's gate. One completed under its current
fingerprint is skipped and no process starts. One the gate blocks (a requirement that has not run, failed, crashed,
was interrupted or completed under an outdated configuration, or a live process already running it) is not started,
and neither is anything that requires it in this invocation; experiments declared independent of it still run.
Otherwise the runner starts `python -m <module> <args> --plan <plan> --experiment <id>`, which checks the gate again,
records its outcome in the ledger and exits with m5_guard's codes. A result completed under an outdated configuration
(its plan entry, the code, the data or anything it requires changed) runs again, and so does everything downstream.
The runner prints each experiment's start time, its elapsed time when it ends, the total elapsed time and an ETA: the
estimate_hours of the experiments not yet current, times the ratio of measured to estimated hours of those completed
in this invocation (1 until one completes, clamped to [0.25, 4]). The same goes to <ledger>/queue_summary.json after
every experiment, and as one more line to <ledger>/progress.log. A plan marked "draft" cannot run (exit 2), and nothing starts while the pause file exists (exit 4).
Exit code: 0 when every selected experiment is completed; otherwise the most severe of the children's codes and the
gate's (4 interrupted > 5 crashed > 1 failed > 3 blocked > 6 resources).

--status (alias --dry-run) prints each experiment's state, whether its result is current and why not, the
requirements not satisfied, its --device, start and finish times, elapsed time and estimate, then whether the pause
file exists and the ETA. It starts nothing and writes nothing.

--pause creates the pause file (outputs/q1_4/m5/PAUSE). The running fit saves a checkpoint at its next iteration and
exits 4, and the runner starts nothing more. The command waits, up to --wait seconds (default 600), until the
experiment's process and the runner have exited, and prints the experiment's state. Exit 0 once no queue process is
alive, 1 if one still is.

--gpu-check lists the queue processes still alive and, when nvidia-smi is on PATH, the processes using the GPU,
flagging any that an experiment's ledger record names. Exit 0 when no queue process is alive and none holds the GPU,
else 1. It never imports torch.

--resume deletes the pause file, then runs: completed experiments are skipped and the interrupted one continues from
its checkpoint. Ctrl+C in the runner's window works like the pause file, except that a pass in progress is lost.
--status, --pause and --gpu-check also work on draft plans.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from scripts.q1_4 import m5_guard as guard

SEVERITY = (guard.EXIT_INTERRUPTED, guard.EXIT_CRASHED, guard.EXIT_FAILED, guard.EXIT_BLOCKED, guard.EXIT_RESOURCES)
SUMMARY = "queue_summary"
PROGRESS = "progress.log"
RUNNER = "(runner)"
RATIO_BOUNDS = (0.25, 4.0)
SMI_QUERY = ("--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits")


def worst(codes) -> int:
    codes = [c for c in codes if c]
    if not codes:
        return guard.EXIT_OK
    return min(codes, key=lambda c: SEVERITY.index(c) if c in SEVERITY else len(SEVERITY))


def revised_eta(estimates, measured) -> tuple[float, float, int]:
    """(ratio, hours, unestimated). hours is the sum of `estimates` (the remaining experiments' estimate_hours, None
    where there is none) times ratio: measured over estimated hours of `measured`, the (hours, estimate) pairs of the
    experiments completed in this invocation, 1 until one completes, clamped to RATIO_BOUNDS."""
    planned = sum(est for _, est in measured)
    ratio = min(max(sum(h for h, _ in measured) / planned, RATIO_BOUNDS[0]), RATIO_BOUNDS[1]) if planned > 0 else 1.0
    known = [est for est in estimates if est is not None]
    return ratio, ratio * sum(known), len(estimates) - len(known)


def eta_line(hours: float, count: int, unestimated: int) -> str:
    return (f"ETA {hours:.2f} h for {count} experiment{'' if count == 1 else 's'} not yet current"
            + (f" ({unestimated} without an estimate)" if unestimated else ""))


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def stamp(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


def device(args: list[str]) -> str | None:
    for i, a in enumerate(args):
        if a == "--device" and i + 1 < len(args):
            return args[i + 1]
        if a.startswith("--device="):
            return a.split("=", 1)[1]
    return None


def missing_inputs(plan: dict) -> list[str]:
    return [p for p in plan["code"] + plan["data"] if not (guard.REPO / p).is_file()]


def is_current(ledger: guard.Ledger, fps: dict, exp: str) -> bool:
    r = ledger.get(exp)
    return bool(r) and r["state"] == "completed" and r.get("fingerprint") == fps[exp]


def queue_processes(ledger: guard.Ledger, plan: dict) -> dict[str, int]:
    """The queue's live processes by label: each experiment recorded as running whose process is alive, and the runner
    while its summary says it has not finished."""
    alive = {}
    for e in plan["experiments"]:
        r = ledger.get(e["id"])
        if r and r["state"] == "running" and guard.pid_alive(r.get("pid")):
            alive[e["id"]] = r["pid"]
    s = ledger.get(SUMMARY)
    if s and s.get("finished_at") is None and s.get("runner_pid") != os.getpid() and guard.pid_alive(s.get("runner_pid")):
        alive[RUNNER] = s["runner_pid"]
    return alive


def run(plan_path: Path, only=None, python: str = sys.executable, pause_file: Path | None = None,
        env: dict | None = None, resume: bool = False) -> int:
    plan = guard.load_plan(plan_path)
    if plan.get("draft"):
        print(f"{plan_path} is a draft plan: review it, remove \"draft\" and rerun (D-122)", flush=True)
        return 2
    pause_path = Path(guard.PAUSE_FILE if pause_file is None else pause_file)
    if resume and pause_path.exists():
        pause_path.unlink()
        print(f"deleted {pause_path}", flush=True)
    if pause_path.exists():
        print(f"{pause_path} exists: run with --resume, or delete it", flush=True)
        return guard.EXIT_INTERRUPTED
    for p in missing_inputs(plan):
        print(f"warning: {p}, listed in the plan's code or data, does not exist", flush=True)
    ledger = guard.Ledger(Path(plan["ledger"]))
    fps = guard.plan_fingerprints(plan)
    selected = [e for e in plan["experiments"] if only is None or e["id"] in only]
    t0 = time.time()
    summary = {"plan": str(plan_path), "runner_pid": os.getpid(), "started_at": stamp(t0), "finished_at": None,
               "exit_code": None, "experiments": []}
    codes, stopped, measured = [], set(), []

    def progress() -> None:
        remaining = [e for e in selected if not is_current(ledger, fps, e["id"])]
        ratio, hours, unestimated = revised_eta([e.get("estimate_hours") for e in remaining], measured)
        elapsed = time.time() - t0
        summary.update(updated_at=stamp(time.time()), elapsed_hours=round(elapsed / 3600, 4), eta_ratio=round(ratio, 4),
                       eta_hours=round(hours, 4), remaining=[e["id"] for e in remaining], unestimated=unestimated)
        ledger.put(SUMMARY, summary)
        line = f"total elapsed {hms(elapsed)}; {eta_line(hours, len(remaining), unestimated)}; measured/estimated ratio {ratio:.2f}"
        print(line, flush=True)
        with open(ledger.root / PROGRESS, "a", encoding="utf-8") as f:
            f.write(f"{stamp(time.time())} {line}; next {remaining[0]['id'] if remaining else 'none'}; expected finish "
                    f"{stamp(time.time() + 3600 * hours)}\n")

    progress()
    for e in selected:
        exp = e["id"]
        blockers = [req for req in guard.requires(plan, exp) if req in stopped]
        if blockers:
            reason = f"requires {', '.join(blockers)}, which did not complete in this run"
            print(f"[{exp}] not started: {reason}", flush=True)
            stopped.add(exp)
            codes.append(guard.EXIT_BLOCKED)
            summary["experiments"].append({"id": exp, "action": "blocked", "reason": reason})
            continue
        g = guard.gate(ledger, plan, exp, fps)
        if g.action != "run":
            print(f"[{exp}] {g.action}: {g.reason}", flush=True)
            summary["experiments"].append({"id": exp, "action": g.action, "reason": g.reason})
            if g.action == "blocked":
                stopped.add(exp)
                codes.append(guard.EXIT_BLOCKED)
            continue
        if pause_path.exists():
            print(f"pause requested before {exp}; stopping", flush=True)
            codes.append(guard.EXIT_INTERRUPTED)
            summary["experiments"].append({"id": exp, "action": "not started", "reason": "pause requested"})
            break
        cmd = [python, "-m", e["module"], *e["args"], "--plan", str(plan_path), "--experiment", exp]
        start = time.time()
        print(f"[{exp}] started {stamp(start)}: {g.reason}\n    {' '.join(cmd[1:])}", flush=True)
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
        end = time.time()
        r = ledger.get(exp) or {}
        print(f"[{exp}] ended {stamp(end)} after {hms(end - start)}: exit {code}; ledger state {r.get('state')}"
              + (f"; {r.get('reason')}" if r.get("reason") else ""), flush=True)
        summary["experiments"].append({"id": exp, "action": "ran", "exit_code": code, "state": r.get("state"),
                                       "reason": r.get("reason"), "failed_checks": r.get("failed_checks"),
                                       "started_at": stamp(start), "finished_at": stamp(end),
                                       "elapsed_hours": round((end - start) / 3600, 4)})
        codes.append(code)
        if code == guard.EXIT_OK and r.get("state") == "completed":
            if e.get("estimate_hours") is not None:
                measured.append(((end - start) / 3600, e["estimate_hours"]))
        else:
            stopped.add(exp)
        progress()
        if code == guard.EXIT_INTERRUPTED:
            break
    result = worst(codes)
    summary.update(finished_at=stamp(time.time()), exit_code=result)
    ledger.put(SUMMARY, summary)
    print(json.dumps({"exit_code": result, "experiments": summary["experiments"]}, indent=1, default=str), flush=True)
    return result


def status(plan_path: Path, pause_file: Path | None = None, now=time.time) -> int:
    """Prints every experiment's state against its expected fingerprint, the pause file and the ETA. Writes nothing."""
    plan = guard.load_plan(plan_path)
    ledger = guard.Ledger(Path(plan["ledger"]))
    fps = guard.plan_fingerprints(plan)
    t = now()
    print(f"plan {plan_path}" + (" (draft: it cannot run until its review removes \"draft\")" if plan.get("draft") else ""))
    for p in missing_inputs(plan):
        print(f"missing: {p}, listed in the plan's code or data")
    remaining = []
    for e in plan["experiments"]:
        exp, r = e["id"], ledger.get(e["id"]) or {}
        state = r.get("state")
        alive = state == "running" and guard.pid_alive(r.get("pid"))
        stale = guard.stale_reasons(r.get("fingerprint"), fps[exp]) if r else []
        head = state or "not run"
        if state == "running":
            head += f" in process {r.get('pid')}" if alive else f" (process {r.get('pid')} is gone; the next start marks it interrupted)"
        if r:
            head += f"; outdated: {'; '.join(stale)}" if stale else "; current"
        print(f"[{exp}] {head}")
        for req in guard.requires(plan, exp):
            problem = guard.requirement_problem(ledger, req, fps)
            if problem:
                print(f"    requires {problem}")
        started = datetime.fromisoformat(r["started_at"]).timestamp() if r.get("started_at") else None
        ended = datetime.fromisoformat(r["finished_at"]).timestamp() if r.get("finished_at") else t if alive else None
        elapsed = ended - started if started is not None and ended is not None else None
        est = e.get("estimate_hours")
        print(f"    device {device(e['args']) or '-'}; started {r.get('started_at') or '-'}; finished {r.get('finished_at') or '-'}; "
              f"elapsed {'-' if elapsed is None else hms(elapsed)}; estimate {'-' if est is None else f'{est:.2f} h'}")
        if not (state == "completed" and not stale):
            remaining.append(max(est - elapsed / 3600, 0.0) if alive and est is not None and elapsed is not None else est)
    path = Path(guard.PAUSE_FILE if pause_file is None else pause_file)
    print(f"pause file {path}: {'present' if path.exists() else 'absent'}")
    _, hours, unestimated = revised_eta(remaining, [])
    print(f"{eta_line(hours, len(remaining), unestimated)}, from the plan's estimates")
    return guard.EXIT_OK


def pause(plan_path: Path, pause_file: Path | None = None, wait: float = 600.0, poll: float = 2.0) -> int:
    """Creates the pause file, then waits until every queue process seen alive has exited or `wait` seconds have
    passed. 0 when none is alive afterwards, 1 when one still is."""
    plan = guard.load_plan(plan_path)
    ledger = guard.Ledger(Path(plan["ledger"]))
    path = Path(guard.PAUSE_FILE if pause_file is None else pause_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    print(f"created {path}: the running experiment stops at its next safe point and nothing new starts", flush=True)
    deadline, seen, shown = time.monotonic() + wait, {}, None
    while True:
        seen.update(queue_processes(ledger, plan))
        alive = {k: pid for k, pid in seen.items() if guard.pid_alive(pid)}
        if not alive or time.monotonic() >= deadline:
            break
        if alive != shown:
            print(f"waiting for {', '.join(f'{k} (process {pid})' for k, pid in alive.items())}", flush=True)
            shown = alive
        time.sleep(poll)
    for k, pid in seen.items():
        r = {} if k == RUNNER else ledger.get(k) or {}
        print(f"{k}: process {pid} {'is still alive' if k in alive else 'has exited'}"
              + (f"; ledger state {r.get('state')}" + (f" ({r['reason']})" if r.get("reason") else "") if r else ""), flush=True)
    if alive:
        print(f"still alive after {wait:g} s: {', '.join(alive)}. Rerun --pause to keep waiting.", flush=True)
        return 1
    print("no queue process is alive" + ("" if seen else " (none was running)"), flush=True)
    return 0


def nvidia_smi() -> tuple[list[tuple[int, str, int | None]] | None, str]:
    """The GPU's compute processes as (pid, name, used MB or None), or None and why they could not be read."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None, "nvidia-smi is not on PATH"
    try:
        out = subprocess.run([exe, *SMI_QUERY], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"nvidia-smi failed: {e}"
    if out.returncode != 0:
        return None, f"nvidia-smi exited with {out.returncode}: {out.stderr.strip()[:200]}"
    apps = []
    for line in out.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            apps.append((int(parts[0]), ",".join(parts[1:-1]), int(parts[-1]) if parts[-1].isdigit() else None))
    return apps, "nvidia-smi"


def gpu_check(plan_path: Path, smi=nvidia_smi) -> int:
    """0 when no queue process is alive and no process an experiment's ledger record names holds the GPU, else 1."""
    plan = guard.load_plan(plan_path)
    ledger = guard.Ledger(Path(plan["ledger"]))
    alive = queue_processes(ledger, plan)
    for k, pid in alive.items():
        print(f"alive: {k} (process {pid})")
    owners = {}
    for e in plan["experiments"]:
        r = ledger.get(e["id"])
        if r and r.get("pid"):
            owners[r["pid"]] = f"{e['id']} ({r['state']})"
    apps, source = smi()
    held = []
    if apps is None:
        print(f"GPU processes not checked: {source}")
    else:
        print(f"GPU compute processes from {source}: {len(apps) or 'none'}")
        for pid, name, mb in apps:
            owner = owners.get(pid)
            held += [pid] if owner else []
            print(f"    {pid} {name} {'-' if mb is None else f'{mb} MB'}"
                  + (f"  <- the ledger records this process for {owner}" if owner else ""))
    if alive or held:
        print("NOT released: " + "; ".join([f"{k} is alive" for k in alive] + [f"process {pid} holds the GPU" for pid in held]))
        return 1
    print("released: no queue process is alive" + ("" if apps is None else " and none holds the GPU"))
    return 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--only", help="comma-separated experiment ids; their requirements must already be completed")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--status", "--dry-run", action="store_true", help="print every experiment's state and the ETA; change nothing")
    mode.add_argument("--pause", action="store_true", help="create the pause file and wait until the running experiment has stopped")
    mode.add_argument("--gpu-check", action="store_true", help="confirm that no experiment process is alive or holds the GPU")
    mode.add_argument("--resume", action="store_true", help="delete the pause file, then run")
    ap.add_argument("--wait", type=float, default=600.0, help="with --pause: the most seconds to wait (default 600)")
    args = ap.parse_args(argv)
    if args.status:
        sys.exit(status(args.plan))
    if args.pause:
        sys.exit(pause(args.plan, wait=args.wait))
    if args.gpu_check:
        sys.exit(gpu_check(args.plan))
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1" or os.environ.get("PYTHONHASHSEED") != "0":
        ap.error('set the environment first: $env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"')
    sys.exit(run(args.plan, set(args.only.split(",")) if args.only else None, resume=args.resume))


if __name__ == "__main__":
    main()
