r"""M6 checkpoint C: twenty seeds of neural pairs, the ensemble-size curve, and the selected blend as one set of tables
(docs/research/Q1.4_M6.md, checkpoint C).

    $env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"
    .venv\Scripts\python -m scripts.q1_4.m6c --stage seeds --device cuda --plan scripts/q1_4/plans/m6c.json --experiment c1_seeds
    .venv\Scripts\python -m scripts.q1_4.m6c --stage evaluate --plan scripts/q1_4/plans/m6c_eval.json --experiment c2_evaluate
    .venv\Scripts\python -m scripts.q1_4.m6c --stage export --plan scripts/q1_4/plans/m6c_eval.json --experiment c3_export
    .venv\Scripts\python -m scripts.q1_4.m6c --stage report                       # report.md from the records, reads no data

    seeds     GPU. Checkpoint B's chosen M6-P configuration on every training game with seeds 1 to SEEDS. Seeds 1 to 3 are
              checkpoint B's fits, copied and reused only if the current code gives them the fingerprints B recorded.
    evaluate  CPU. Seed averages of every size in SIZES, alone and blended with the engine, over reproducible random subsets,
              the comparisons and the selection rule of §C3 (m6c_eval).
    export    CPU. The selected candidate as one format-2 artifact in outputs/models, beside the others, and its checks
              (m6c_export). outputs/models/index.json is never written.

The CPU stages run only when the training plan's ledger records the seeds stage as completed under the current code.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from scripts.p0.build import peak_memory_mb
from scripts.q1_3.splits import check
from scripts.q1_4 import gpu_meter, m5, m5_guard, m5_t_eval, m6, m6_eval, m6_torch, m6b, tune
from scripts.q1_4 import logistic as q14
from src import dataset
from src.engine import artifact

OUT = Path("outputs/q1_4/m6/c")
B_FITS = m6b.OUT / "fits"
STAGES = ("seeds", "evaluate", "export")
GPU_STAGES = ("seeds",)
TRAIN_PLAN = Path("scripts/q1_4/plans/m6c.json")
GPU_BUDGET = 1.5 * 3600
CONFIG = m6b.Config("P", 1e-3, 0.3, 4)
SEEDS, REUSED, SMOKE_SEEDS = 20, (1, 2, 3), 3
TRAIN_FILES = ("scripts/q1_4/m6c.py", "scripts/q1_4/gpu_meter.py", *m6b.TRAIN_FILES)
EVAL_FILES = ("scripts/q1_4/m6c.py", "scripts/q1_4/m6c_eval.py", "scripts/q1_4/m6c_export.py", "src/engine/artifact.py", "src/engine/value.py",
              *m6b.EVAL_FILES)


def files(stage: str) -> tuple:
    return TRAIN_FILES if stage in GPU_STAGES else EVAL_FILES


def fit_name(seed: int) -> str:
    return f"final: {CONFIG._replace(seed=seed).name}"


def baseline_offsets(data: q14.Data) -> tuple[dict, str]:
    """M6-P's offsets exactly as checkpoint B's networks stage built them, so B's fingerprints can match."""
    alpha = np.asarray(artifact.load_selected().manifest["baseline"]["log_odds_by_server"])
    offsets = {m6b.BASE: alpha[data.train.platform].astype(np.float32), f"v {m6b.BASE}": alpha[data.validation.platform]}
    return offsets, m6_eval.sha(offsets)


def copy_reused(t: m6b.Trainer) -> list[dict]:
    """Copies checkpoint B's fits of the REUSED seeds into this stage's store after checking that the current code gives each
    the fingerprint B recorded. Raises before any training when one differs, because the seeds would not be one ensemble."""
    rows = []
    for seed in REUSED:
        c, name = CONFIG._replace(seed=seed), fit_name(seed)
        s = c.schedule(t.base)
        expected = m6b.fingerprint(c, s, t.data.rowid, t.sha, "final")
        src = m6b.Store(B_FITS)
        old = json.loads(src.path(name, ".json").read_text(encoding="utf-8"))
        if old["fingerprint"] != expected:
            raise RuntimeError(f"{name}: checkpoint B recorded fingerprint {old['fingerprint'][:12]}, the current code gives {expected[:12]}; "
                               "B's fits would not belong to the same ensemble")
        for suffix in (".json", ".npz", ".f.npy"):
            if not t.store.path(name, suffix).exists():
                shutil.copyfile(src.path(name, suffix), t.store.path(name, suffix))
        rows.append({"name": name, "fingerprint": expected})
    return rows


def stage_seeds(out: Path, data: q14.Data, args, poll, log) -> dict:
    offsets, sha = baseline_offsets(data)
    base = json.loads((m6.OUT / "bench.json").read_text(encoding="utf-8"))["choice"]
    t = m6b.Trainer(out, data, offsets, sha, base, args.smoke, poll, log)
    reused = [] if args.smoke else copy_reused(t)
    names = []
    for seed in range(1, (SMOKE_SEEDS if args.smoke else SEEDS) + 1):
        r = t.fit(CONFIG._replace(seed=seed), "final")
        names.append(r["name"])
    trained = len(t.spent)
    hard = [] if args.smoke else [check("seeds 1 to 3 reused checkpoint B's fits, none retrained", trained, f"{SEEDS - len(REUSED)} fits trained",
                                        ok=trained <= SEEDS - len(REUSED))]
    return {"config": CONFIG._asdict(), "fits": names, "reused_from_b": reused, "trained": trained, "fit_seconds": sum(t.spent),
            "batch_and_precision": base, "hard": hard}


def gpu_stage(out: Path, data: q14.Data, args, watchdog: m5_guard.Watchdog, log) -> dict:
    meter = gpu_meter.Meter(OUT / "gpu_budget", GPU_BUDGET, f"{args.stage}{' (smoke)' if args.smoke else ''}")

    def poll() -> None:
        watchdog.poll()
        meter.check()
    with meter:
        m6_torch.setup("cuda")
        m6_torch.EVAL_BATCH = 4096  # checkpoint B's setting, kept so seeds 4 to 20 are scored as seeds 1 to 3 were (D-171)
        r = stage_seeds(out, data, args, poll, log)
        watchdog.check_now("at the end of the stage")
    return {**r, "gpu_seconds": meter.summary()}


def execute(args, out: Path, policy: m5_guard.Policy) -> dict:
    t0, log, watchdog = time.time(), tune.Log(out / "logs" / f"{args.stage}.log"), m5_guard.Watchdog(policy)
    data = q14.load(dataset.ROOT, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    data = m6b.smoke_data(data) if args.smoke else data
    gpu = args.stage in GPU_STAGES
    if gpu:
        r = gpu_stage(out, data, args, watchdog, log)
    else:
        import importlib
        module = {"evaluate": "m6c_eval", "export": "m6c_export"}[args.stage]
        r = getattr(importlib.import_module(f"scripts.q1_4.{module}"), f"stage_{args.stage}")(out, data, args)
    memory = peak_memory_mb()
    r["hard"] = data.hard + r["hard"] + m5.policy_checks(policy, memory, watchdog if gpu else None)
    r["run"] = {"stage": args.stage, "device": args.device, "smoke": args.smoke, "seconds": round(time.time() - t0, 1), "memory": memory,
                "watchdog": watchdog.summary(), "commit": m5_t_eval.git_commit(), "code": {p: m5_guard.file_sha(m5_guard.REPO / p) for p in files(args.stage)}}
    return r


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=(*STAGES, "report"), required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--experiment")
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args(argv)
    if args.stage == "report":
        from scripts.q1_4 import m6c_report
        m6c_report.write(OUT)
        return
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory check")
    if (args.device == "cuda") != (args.stage in GPU_STAGES):
        ap.error(f"{', '.join(GPU_STAGES)} need --device cuda, and no other stage takes it")
    out, exp = OUT / "smoke" if args.smoke else OUT, args.experiment
    ledger = fps = None
    if args.plan is None and not args.smoke:
        ap.error("a real run belongs to a plan: pass --plan and --experiment (D-122)")
    if args.plan is not None:
        plan = m5_guard.load_plan(args.plan)
        entry = ap.parse_args(m5_guard.entry(plan, exp)["args"])
        if (entry.stage, entry.device, entry.smoke) != (args.stage, args.device, args.smoke):
            ap.error(f"the arguments differ from experiment {exp}'s entry in {args.plan}")
        if missing := sorted(set(files(args.stage)) - set(plan["code"])):
            ap.error(f"{args.plan} must list {missing} under \"code\"")
        ledger, fps = m5_guard.Ledger(Path(plan["ledger"])), m5_guard.plan_fingerprints(plan)
        gate = m5_guard.gate(ledger, plan, exp, fps, rerun=args.rerun)
        print(f"gate {exp}: {gate.action}: {gate.reason}", flush=True)
        if gate.action != "run":
            sys.exit(gate.exit_code)
        if args.stage not in GPU_STAGES:
            train = m5_guard.load_plan(TRAIN_PLAN)
            train_ledger, train_fps = m5_guard.Ledger(Path(train["ledger"])), m5_guard.plan_fingerprints(train)
            for e in train["experiments"]:
                g = m5_guard.gate(train_ledger, train, e["id"], train_fps)
                if g.action != "done":
                    print(f"{exp} reads {e['id']}, which is not completed under the current code: {g.reason}", flush=True)
                    sys.exit(m5_guard.EXIT_BLOCKED)
    policy = m5_guard.GPU_POLICY if args.stage in GPU_STAGES else m5_guard.CPU_POLICY
    m5_guard.preflight(policy)
    out.mkdir(parents=True, exist_ok=True)

    def finish(state: str, code: int, **kw) -> int:
        if ledger is not None:
            ledger.finish(exp, state, code, **kw)
        return code
    if ledger is not None:
        ledger.begin(exp, fps[exp], list(argv if argv is not None else sys.argv[1:]))
    try:
        r = execute(args, out, policy)
        (out / f"{args.stage}.json").write_text(json.dumps(r, indent=1, default=m6.plain), encoding="utf-8")
        failed = [h["check"] for h in r["hard"] if not h["ok"]]
        print(f"wrote {out / f'{args.stage}.json'}; failed checks: {failed or 'none'}")
        code = finish("failed" if failed else "completed", m5_guard.EXIT_FAILED if failed else m5_guard.EXIT_OK, failed_checks=failed)
    except (m5_guard.Interrupt, KeyboardInterrupt) as e:
        print(f"interrupted: {e or 'Ctrl+C'}. The same command resumes from the last checkpoint.")
        code = finish("interrupted", m5_guard.EXIT_INTERRUPTED, reason=str(e) or "Ctrl+C")
    except Exception as e:
        traceback.print_exc()
        code = finish("crashed", m5_guard.EXIT_CRASHED, reason=f"{type(e).__name__}: {e}")
    sys.exit(code)


if __name__ == "__main__":
    main()
