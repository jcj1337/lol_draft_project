"""Exploratory reading of checkpoint D's stored fits after the fits stage stopped short (docs/research/Q1.4_M6.md, checkpoint D
report). A deviation from §D3, fixed in outputs/q1_4/m6/d/decisions.tsv before it ran: it reads M6-P seeds 1 to 20 (checkpoint C's)
and the configurations with five stored seeds, scores them with m6d_eval's code, and never selects or exports.

    set PYTHONHASHSEED=0 & set OPENBLAS_NUM_THREADS=1
    .venv\\Scripts\\python -m scripts.q1_4.m6d_interim --plan scripts/q1_4/plans/m6d_interim.json --experiment d2x_interim

Runs only when plans/m6d.json's ledger shows the fits stage was last run under the current training code and data, so every
stored fit carries the fingerprint the current code gives it. Writes outputs/q1_4/m6/d/interim/evaluate.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

from scripts.p0.build import peak_memory_mb
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_guard, m5_t_eval, m6, m6b, m6d, m6d_eval
from src import dataset

OUT = m6d.OUT / "interim"
READ = {"P": tuple(range(1, 21)), "P32": m6d.seeds("P32"), "W1": m6d.seeds("W1"), "W03": m6d.seeds("W03")}
CODE = (*m6d.EVAL_FILES, "scripts/q1_4/m6d_interim.py")
NOTE = ("exploratory: the fits stage stopped at 16 of 50 new fits (memory watchdog, 13:05); M6-P has seeds 1 to 20 only and P128 one "
        "seed, so P128 is left out. Not D3's evaluation: no selection, no export, no hypothesis verdict counts.")


def stored() -> dict[str, list[str]]:
    names = {k: [m6d.fit_name(k, s) for s in seeds] for k, seeds in READ.items()}
    missing = [n for v in names.values() for n in v if not (m6d.OUT / "fits" / f"{m6b.slug(n)}.json").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} fits are not stored, first {missing[0]}")
    return names


def run() -> dict:
    t0 = time.time()
    data = q14.load(dataset.ROOT, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    names = stored()
    r = m6d_eval.stage_evaluate(m6d.OUT, data, argparse.Namespace(smoke=False), names)
    memory = peak_memory_mb()
    r["hard"] = data.hard + r["hard"] + m5.policy_checks(m5_guard.CPU_POLICY, memory, None)
    r["selection_exploratory"] = r.pop("selection")
    r["exploratory"] = NOTE
    r["fingerprints"] = {n: json.loads((m6d.OUT / "fits" / f"{m6b.slug(n)}.json").read_text(encoding="utf-8"))["fingerprint"]
                         for v in names.values() for n in v}
    r["run"] = {"seconds": round(time.time() - t0, 1), "memory": memory, "commit": m5_t_eval.git_commit(),
                "code": {p: m5_guard.file_sha(m5_guard.REPO / p) for p in CODE}}
    return r


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args(argv)
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory check")
    plan = m5_guard.load_plan(args.plan)
    if missing := sorted(set(CODE) - set(plan["code"])):
        ap.error(f"{args.plan} must list {missing} under \"code\"")
    ledger, fps = m5_guard.Ledger(Path(plan["ledger"])), m5_guard.plan_fingerprints(plan)
    gate = m5_guard.gate(ledger, plan, args.experiment, fps, rerun=args.rerun)
    print(f"gate {args.experiment}: {gate.action}: {gate.reason}", flush=True)
    if gate.action != "run":
        sys.exit(gate.exit_code)
    train = m5_guard.load_plan(m6d.TRAIN_PLAN)
    fits = m5_guard.Ledger(Path(train["ledger"])).get("d1_fits")
    if fits is None or fits["fingerprint"] != m5_guard.plan_fingerprints(train)["d1_fits"]:
        print("the stored fits were not made under the current training code and data", flush=True)
        sys.exit(m5_guard.EXIT_BLOCKED)
    m5_guard.preflight(m5_guard.CPU_POLICY)
    OUT.mkdir(parents=True, exist_ok=True)
    ledger.begin(args.experiment, fps[args.experiment], list(argv if argv is not None else sys.argv[1:]))
    try:
        r = run()
        (OUT / "evaluate.json").write_text(json.dumps(r, indent=1, default=m6.plain), encoding="utf-8")
        failed = [h["check"] for h in r["hard"] if not h["ok"]]
        print(f"wrote {OUT / 'evaluate.json'}; failed checks: {failed or 'none'}")
        code = m5_guard.EXIT_FAILED if failed else m5_guard.EXIT_OK
        ledger.finish(args.experiment, "failed" if failed else "completed", code, failed_checks=failed)
    except Exception as e:
        traceback.print_exc()
        code = m5_guard.EXIT_CRASHED
        ledger.finish(args.experiment, "crashed", code, reason=f"{type(e).__name__}: {e}")
    sys.exit(code)


if __name__ == "__main__":
    main()
