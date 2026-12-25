r"""M6 checkpoint D: ensemble diversity and diminishing returns (docs/research/Q1.4_M6.md, checkpoint D).

    $env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"
    .venv\Scripts\python -m scripts.q1_4.m6d --stage fits --device cuda --plan scripts/q1_4/plans/m6d.json --experiment d1_fits
    .venv\Scripts\python -m scripts.q1_4.m6d --stage evaluate --plan scripts/q1_4/plans/m6d_eval.json --experiment d2_evaluate
    .venv\Scripts\python -m scripts.q1_4.m6d --stage report                       # report.md from the records, reads no data

    fits      GPU. Every member of CONFIGS on every training game, in CONFIGS' order: four diversity configurations of five
              seeds, then M6-P seeds 21 to 50. M6-P seeds 1 to 20 are checkpoint C's fits, copied and reused only if the
              current code gives them the fingerprints C recorded.
    evaluate  CPU. The rules of §D3 (m6d_eval).
    export    CPU. The candidate §D3.6 selects, if any, as one format-2 artifact (m6d_export, written only if one is selected).

The CPU stages run only when the training plan's ledger records the fits stage as completed under the current code.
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

from scripts.p0.build import peak_memory_mb
from scripts.q1_3.splits import check
from scripts.q1_4 import gpu_meter, m5, m5_guard, m5_t_eval, m6, m6_torch, m6b, m6c, tune
from scripts.q1_4 import logistic as q14
from src import dataset

OUT = Path("outputs/q1_4/m6/d")
STAGES = ("fits", "evaluate", "export")
GPU_STAGES = ("fits",)
TRAIN_PLAN = Path("scripts/q1_4/plans/m6d.json")
GPU_BUDGET = 2.25 * 3600
CONFIGS = {
    "P32": (m6c.CONFIG._replace(spec=(("dim", 32), ("ffn", 64))), tuple(range(101, 106))),
    "W1": (m6c.CONFIG._replace(decay=0.1), tuple(range(301, 306))),
    "W03": (m6c.CONFIG._replace(decay=0.03), tuple(range(401, 406))),
    "P128": (m6c.CONFIG._replace(spec=(("dim", 128), ("ffn", 256))), tuple(range(201, 206))),
    "P": (m6c.CONFIG, tuple(range(1, 51))),
}
REUSED, SMOKE_SEEDS = tuple(range(1, 21)), 2
TRAIN_FILES = ("scripts/q1_4/m6d.py", "scripts/q1_4/m6c.py", "scripts/q1_4/gpu_meter.py", *m6b.TRAIN_FILES)
EVAL_FILES = ("scripts/q1_4/m6d.py", "scripts/q1_4/m6d_eval.py", *m6c.EVAL_FILES)
EXPORT_FILES = (*EVAL_FILES, "scripts/q1_4/m6d_export.py")


def files(stage: str) -> tuple:
    return {"fits": TRAIN_FILES, "evaluate": EVAL_FILES, "export": EXPORT_FILES}[stage]


def fit_name(config: str, seed: int) -> str:
    return f"final: {CONFIGS[config][0]._replace(seed=seed).name}"


def seeds(config: str, smoke: bool = False) -> tuple:
    s = CONFIGS[config][1]
    return s[:SMOKE_SEEDS] if smoke else s


def copy_reused(t: m6b.Trainer) -> list[dict]:
    """Copies checkpoint C's fits of M6-P seeds REUSED into this stage's store after checking that the current code gives each
    the fingerprint C recorded. Raises before any training when one differs."""
    rows, src = [], m6b.Store(m6c.OUT / "fits")
    for seed in REUSED:
        c, name = m6c.CONFIG._replace(seed=seed), fit_name("P", seed)
        expected = m6b.fingerprint(c, c.schedule(t.base), t.data.rowid, t.sha, "final")
        old = json.loads(src.path(name, ".json").read_text(encoding="utf-8"))
        if old["fingerprint"] != expected:
            raise RuntimeError(f"{name}: checkpoint C recorded fingerprint {old['fingerprint'][:12]}, the current code gives {expected[:12]}")
        for suffix in (".json", ".npz", ".f.npy"):
            if not t.store.path(name, suffix).exists():
                shutil.copyfile(src.path(name, suffix), t.store.path(name, suffix))
        rows.append({"name": name, "fingerprint": expected})
    return rows


def stage_fits(out: Path, data: q14.Data, args, poll, log) -> dict:
    offsets, sha = m6c.baseline_offsets(data)
    base = json.loads((m6.OUT / "bench.json").read_text(encoding="utf-8"))["choice"]
    t = m6b.Trainer(out, data, offsets, sha, base, args.smoke, poll, log)
    reused = [] if args.smoke else copy_reused(t)
    names, seconds = {}, {}
    for config, (c, _) in CONFIGS.items():
        before = len(t.spent)
        names[config] = [t.fit(c._replace(seed=seed), "final")["name"] for seed in seeds(config, args.smoke)]
        seconds[config] = sum(t.spent[before:])
        log(f"{config}: {len(names[config])} fits, {len(t.spent) - before} trained in {seconds[config]:.0f} s")
    trained, total = len(t.spent), sum(len(seeds(k, args.smoke)) for k in CONFIGS)
    hard = [] if args.smoke else [check("M6-P seeds 1 to 20 reused checkpoint C's fits, none retrained", trained, f"{total - len(REUSED)} fits trained",
                                        ok=trained <= total - len(REUSED))]
    return {"configs": {k: {"config": c._asdict(), "seeds": list(seeds(k, args.smoke))} for k, (c, _) in CONFIGS.items()}, "fits": names,
            "reused_from_c": reused, "trained": trained, "fit_seconds": sum(t.spent), "fit_seconds_by_config": seconds,
            "batch_and_precision": base, "hard": hard}


def gpu_stage(out: Path, data: q14.Data, args, watchdog: m5_guard.Watchdog, log) -> dict:
    meter = gpu_meter.Meter(OUT / "gpu_budget", GPU_BUDGET, f"{args.stage}{' (smoke)' if args.smoke else ''}")

    def poll() -> None:
        watchdog.poll()
        meter.check()
    with meter:
        m6_torch.setup("cuda")
        m6_torch.EVAL_BATCH = 4096  # checkpoints B and C's setting, so every member is scored as seeds 1 to 20 were (D-171)
        r = stage_fits(out, data, args, poll, log)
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
        r = getattr(importlib.import_module(f"scripts.q1_4.m6d_{'eval' if args.stage == 'evaluate' else args.stage}"), f"stage_{args.stage}")(out, data, args)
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
        from scripts.q1_4 import m6d_report
        m6d_report.write(OUT)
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
