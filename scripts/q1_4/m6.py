r"""M6, transformers on complete drafts (docs/research/Q1.4_M6.md). Checkpoint A: offsets, benchmark, pilots, evaluation.

    $env:OPENBLAS_NUM_THREADS = "1"
    .venv\Scripts\python -m scripts.q1_4.m5_queue --plan scripts/q1_4/plans/m6a.json      # every stage, in order
    .venv\Scripts\python -m scripts.q1_4.m6 --stage report                                # report.md from the records, reads no data

    offsets     CPU. The fixed log-odds every fit trains on, the check that the residual's offsets behave on training games as
                they do on unseen ones, and the composition probe.
    bench       GPU. Training throughput by batch and precision, scoring time, memory. Chooses the pilots' batch and precision.
    pilot       GPU. The fits of RUNS on nested subsamples of the training fold, in order, until the GPU budget is spent.
    followup    GPU. Exploratory, designed after the pilots' results (§11): stronger decay and four epochs, with settings chosen on
                training games that no fit reads.
    evaluate    CPU. Every fit against the engine's model on the validation fold, and the rules of §6.
    latency     CPU. Scoring time for one slot's candidates and for all ten slots.

Every stage reads training and validation games only. Stages other than report need --plan and --experiment (m5_guard's gate
and ledger) or --smoke, which uses a few thousand games and writes to a folder of its own. The GPU stages share one Meter
(m6_torch), so their total stays within GPU_BUDGET whatever is rerun.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.p0.build import peak_memory_mb
from scripts.q1_3.benchmark import nll
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_guard, m5_t_eval, m5_torch, m6_eval, m6_torch, tune
from scripts.q1_4.m6_eval import IN_SAMPLE, RESIDUAL, SAMPLE_GAMES, STANDALONE, load_offsets, pick
from scripts.q1_4.m6_torch import Schedule
from src import dataset, transformer
from src.engine import artifact, value
from src.transformer import Spec

OUT = Path("outputs/q1_4/m6")
STAGES = ("offsets", "bench", "pilot", "followup", "evaluate", "latency")
GPU_STAGES = ("bench", "pilot", "followup")
GPU_BUDGET = 1800.0
SMOKE_GAMES = 4_096
BENCH_BATCHES, BENCH_BLOCKS, BENCH_GAMES = (2048, 4096, 8192, 16384), 5, 1 << 16
THROUGHPUT_SHARE, PRECISION_GAIN = 0.8, 1.05
NETWORK_FILES = ("src/transformer.py", "scripts/q1_4/m6_torch.py")
FILES = (*NETWORK_FILES, "scripts/q1_4/m6.py", "scripts/q1_4/m6_eval.py")


class Run(NamedTuple):
    """One pilot. offset names the fixed log-odds it trains on."""
    offset: str
    mixer: str
    games: int
    changes: dict = {}


RUNS = {
    "R 500k": Run(RESIDUAL, "attention", 500_000),
    "R 1M": Run(RESIDUAL, "attention", 1_000_000),
    "R 2M": Run(RESIDUAL, "attention", 2_000_000),
    "S 500k": Run(STANDALONE, "attention", 500_000),
    "S 1M": Run(STANDALONE, "attention", 1_000_000),
    "S 2M": Run(STANDALONE, "attention", 2_000_000),
    "P 1M": Run(RESIDUAL, "pairs", 1_000_000),
    "P 2M": Run(RESIDUAL, "pairs", 2_000_000),
    "R 2M, in-sample offset": Run(IN_SAMPLE, "attention", 2_000_000),
    "R 2M, seed 2": Run(RESIDUAL, "attention", 2_000_000, {"seed": 2}),
    "P 2M, seed 2": Run(RESIDUAL, "pairs", 2_000_000, {"seed": 2}),
    "R 2M, lr / 3": Run(RESIDUAL, "attention", 2_000_000, {"lr": 1e-3 / 3}),
    "R 2M, lr x 3": Run(RESIDUAL, "attention", 2_000_000, {"lr": 3e-3}),
    "S 2M, lr x 3": Run(STANDALONE, "attention", 2_000_000, {"lr": 3e-3}),
    "R 2M, decay x 10": Run(RESIDUAL, "attention", 2_000_000, {"weight_decay": 1.0}),
    "S 2M, decay x 10": Run(STANDALONE, "attention", 2_000_000, {"weight_decay": 1.0}),
    "R 1M, fp32": Run(RESIDUAL, "attention", 1_000_000, {"precision": "fp32"}),
}
BASE = Schedule(lr=1e-3, epochs=8, weight_decay=0.1)
FOLLOWUP = {"S4": (STANDALONE, "attention", 4, True), "SP4": (STANDALONE, "pairs", 4, True), "R4": (RESIDUAL, "attention", 2, False)}
FOLLOWUP_GRID = ((1e-3, 1.0), (3e-3, 1.0), (1e-3, 3.0), (3e-3, 3.0))
FOLLOWUP_EPOCHS, DEVELOPMENT_GAMES = 4, 500_000


def choose(speeds: dict[tuple[int, str], float]) -> dict:
    """The pilots' precision and batch from games per second by (batch, precision). The fastest precision wins if its best is
    PRECISION_GAIN times fp32's best, else fp32. Then the smallest batch with THROUGHPUT_SHARE of that precision's best."""
    best = {p: max(v for (_, q), v in speeds.items() if q == p) for p in {q for _, q in speeds}}
    fastest = max(best, key=best.get)
    precision = fastest if best[fastest] >= PRECISION_GAIN * best["fp32"] else "fp32"
    return {"precision": precision, "batch": min(b for (b, p), v in speeds.items() if p == precision and v >= THROUGHPUT_SHARE * best[precision])}


# The GPU stages.

def stage_bench(out: Path, data: q14.Data, args, poll, log) -> dict:
    """Blocks of training steps, one per configuration in turn, repeated BENCH_BLOCKS times after a warmup block of each. torch's
    cached memory goes back before each block, because Windows charges it to the process (D-150), and two untimed steps fill it again."""
    import torch
    offsets, tr = load_offsets(out), data.train
    rows = pick(data, SMOKE_GAMES if args.smoke else 4 * BENCH_GAMES)
    g = m6_torch.games(tr.champ[rows], tr.patch[rows], offsets.train[RESIDUAL][rows], tr.y[rows], "cuda")
    batches = (256, 1024) if args.smoke else BENCH_BATCHES
    sync = torch.cuda.synchronize
    configs = [(b, p, "attention") for p in m6_torch.PRECISIONS for b in batches] + [(b, "bf16", "pairs") for b in batches[-2:]]
    state = {}
    for key in configs:
        spec, s = Spec(mixer=key[2]), BASE._replace(batch=key[0], precision=key[1])
        params = m6_torch.tensors(transformer.init(spec, 1), "cuda")
        state[key] = (m6_torch.Network(spec, "cuda", key[1]), params, m6_torch.optimizer(params, s, "cuda"), s)
    seconds, peak, reserved = {k: [] for k in configs}, {}, 0.0
    for block in range(BENCH_BLOCKS + 1):
        for key in configs:
            poll()
            net, params, opt, s = state[key]
            steps = max(2, min(BENCH_GAMES, len(rows)) // s.batch)
            order = m6_torch.epoch_order(len(rows), s, block, "cuda")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            for k in range(2):
                m6_torch.train_step(net, params, opt, g, order[k * s.batch:(k + 1) * s.batch], 1e-4)
            sync()
            t0 = time.perf_counter()
            for k in range(steps):
                loss, *_ = m6_torch.train_step(net, params, opt, g, order[k * s.batch:(k + 1) * s.batch], 1e-4)
            sync()
            if block:
                seconds[key].append((time.perf_counter() - t0) / (steps * s.batch))
            if not np.isfinite(loss.item()):
                raise FloatingPointError(f"benchmark {key}: loss {loss.item()}")
            peak[key] = torch.cuda.max_memory_allocated() / 2 ** 20
            reserved = max(reserved, torch.cuda.max_memory_reserved() / 2 ** 20)
    table_rows = []
    for key in configs:
        rates = [1 / t for t in seconds[key]]
        table_rows.append({"batch": key[0], "precision": key[1], "mixer": key[2], "games_per_second": float(np.median(rates)), "low": min(rates), "high": max(rates),
                           "ms_per_step": 1e3 * key[0] / float(np.median(rates)), "peak_allocated_mb": peak[key]})
        log(f"{key}: {table_rows[-1]['games_per_second']:,.0f} games/s, {peak[key]:.0f} MB")
    net, params, *_ = state[configs[0]]
    state.clear()
    torch.cuda.empty_cache()
    scoring = {}
    for n, label in ((173, "one slot's candidates"), (1730, "ten slots' candidates"), (min(m6_torch.EVAL_BATCH, len(rows)), "a validation batch")):
        times = []
        for _ in range(30):
            sync()
            t0 = time.perf_counter()
            with torch.no_grad():
                net(params, g.champ[:n], g.patch[:n], "fp32").cpu()
            times.append(1e3 * (time.perf_counter() - t0))
        scoring[label] = {"drafts": n, "median_ms": float(np.median(times[5:])), "p95_ms": float(np.quantile(times[5:], 0.95))}
    return {"choice": choose({(r["batch"], r["precision"]): r["games_per_second"] for r in table_rows if r["mixer"] == "attention"}), "rows": table_rows,
            "blocks": BENCH_BLOCKS, "scoring": scoring, "reserved_mb": reserved, "hard": []}


def slug(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name)


def network_code() -> dict:
    return {p: m5_guard.file_sha(m5_guard.REPO / p) for p in NETWORK_FILES}


def fingerprint(run: Run, s: Schedule, spec: Spec, rowid: np.ndarray, offsets_sha: str) -> str:
    body = {"run": [run.offset, run.mixer], "schedule": s._asdict(), "spec": spec._asdict(), "games": m5.games_sha(rowid), "offsets": offsets_sha,
            "torch": version("torch"), "code": network_code()}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class Fit(NamedTuple):
    """One entry of RUNS with everything that determines its result. fingerprint covers all of it."""
    name: str
    run: Run
    spec: Spec
    schedule: Schedule
    rows: np.ndarray
    fingerprint: str
    stem: Path

    def stored(self) -> dict | None:
        record = self.stem.with_suffix(".json")
        r = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
        return r if r and r["fingerprint"] == self.fingerprint else None


def planned(out: Path, data: q14.Data, smoke: bool, runs: dict[str, Run]) -> list[Fit]:
    offsets_sha = json.loads((out / "offsets.json").read_text(encoding="utf-8"))["offsets_sha256"]
    choice = json.loads((out / "bench.json").read_text(encoding="utf-8"))["choice"]
    fits = []
    for name, run in runs.items():
        spec, s = Spec(mixer=run.mixer), BASE._replace(**choice)._replace(**run.changes)
        s = s._replace(batch=256, epochs=2) if smoke else s
        rows = pick(data, SMOKE_GAMES if smoke else run.games)
        fits.append(Fit(name, run, spec, s, rows, fingerprint(run, s, spec, data.rowid[rows], offsets_sha), out / "fits" / slug(name)))
    return fits


def train_missing(out: Path, data: q14.Data, args, poll, log, runs: dict[str, Run], evaluations: int = 4) -> str | None:
    """Trains every planned fit that has no current record, in order. Returns why it stopped early, None if it did not: a spent GPU
    budget ends the stage with the fits it has, so they can still be evaluated."""
    offsets, tr, va = load_offsets(out), data.train, data.validation
    (out / "fits").mkdir(parents=True, exist_ok=True)
    scored = {k: m6_torch.games(va.champ, va.patch, offsets.validation["baseline" if k == STANDALONE else "engine"], va.y, "cuda") for k in (RESIDUAL, STANDALONE)}
    for fit in planned(out, data, args.smoke, runs):
        if fit.stored():
            continue
        g = m6_torch.games(tr.champ[fit.rows], tr.patch[fit.rows], offsets.train[fit.run.offset][fit.rows], tr.y[fit.rows], "cuda")
        target = scored[STANDALONE if fit.run.offset == STANDALONE else RESIDUAL]
        try:
            params, history, info = m6_torch.fit(fit.spec, fit.schedule, g, target, "cuda", poll, fit.stem.with_suffix(".partial.pt"), fit.fingerprint, evaluations)
        except m6_torch.BudgetSpent as e:
            log(f"stopped at {fit.name}: {e}")
            return f"{e}, during {fit.name}"
        net, p = m6_torch.Network(fit.spec, "cuda"), m6_torch.tensors(params, "cuda", grad=False)
        np.savez(fit.stem.with_suffix(".npz"), **params)
        np.save(fit.stem.with_suffix(".f.npy"), m6_torch.predict(net, p, target))
        r = {"fingerprint": fit.fingerprint, "slug": fit.stem.name, "run": fit.run._asdict(), "schedule": fit.schedule._asdict(), "train_games": len(fit.rows),
             "history": history, **info}
        fit.stem.with_suffix(".json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        log(f"{fit.name}: validation gain {1e3 * history[-1]['validation_gain']:.3f}e-3, training gain {1e3 * history[-1]['train_gain']:.3f}e-3, {info['seconds']:.0f} s")
    return None


def development(data: q14.Data, smoke: bool) -> np.ndarray:
    """Training games just past the largest subsample in the nested order, which no pilot trains on."""
    largest = SMOKE_GAMES if smoke else SAMPLE_GAMES
    return np.setdiff1d(pick(data, largest + DEVELOPMENT_GAMES), pick(data, largest))


def on_training_drafts(data: q14.Data, fit: Fit, rows: np.ndarray) -> np.ndarray:
    """A stored fit's effect on these training drafts."""
    p, zero = np.load(fit.stem.with_suffix(".npz")), np.zeros(len(rows))
    g = m6_torch.games(data.train.champ[rows], data.train.patch[rows], zero, zero, "cuda")
    return m6_torch.predict(m6_torch.Network(fit.spec, "cuda"), m6_torch.tensors({k: p[k] for k in p.files}, "cuda", grad=False), g)


def save_projection_sample(data: q14.Data, fits: list[Fit]) -> None:
    """The effects that m6_eval.beyond_pairs projects, for fits that do not have them yet."""
    for fit in fits:
        if fit.stored() and not fit.stem.with_suffix(".t.npy").exists():
            np.save(fit.stem.with_suffix(".t.npy"), on_training_drafts(data, fit, pick(data, SAMPLE_GAMES)))


def development_gain(out: Path, data: q14.Data, fit: Fit, rows: np.ndarray) -> float:
    """The fit's log-loss gain over its fixed log-odds on the development games."""
    offset, y = load_offsets(out).train[fit.run.offset][rows].astype(np.float64), data.train.y[rows]
    return float((nll(offset, y) - nll(offset + on_training_drafts(data, fit, rows), y)).mean())


def follow_up(out: Path, data: q14.Data, args, poll, log) -> tuple[dict[str, Run], dict, str | None]:
    """(every run, development gains, why it stopped). For each family of FOLLOWUP: the first settings of FOLLOWUP_GRID on 2M games,
    then, for the best on the development games, the 500,000 and 1M points of its curve."""
    rows, runs, gains = development(data, args.smoke), {}, {}
    for family, (offset, mixer, settings, curve) in FOLLOWUP.items():
        grid = {f"{family} 2M, lr {lr:g}, decay {decay:g}": Run(offset, mixer, 2_000_000, {"lr": lr, "weight_decay": decay, "epochs": FOLLOWUP_EPOCHS})
                for lr, decay in FOLLOWUP_GRID[:settings]}
        runs |= grid
        if stopped := train_missing(out, data, args, poll, log, grid, 1):
            return runs, gains, stopped
        for fit in planned(out, data, args.smoke, grid):
            gains[fit.name] = development_gain(out, data, fit, rows)
        best = max(grid, key=gains.get)
        save_projection_sample(data, [f for f in planned(out, data, args.smoke, grid) if f.name == best])
        log(f"{family}: {best}, development gain {1e3 * gains[best]:.3f}e-3")
        rest = {f"{family} {label}": grid[best]._replace(games=n) for label, n in (("500k", 500_000), ("1M", 1_000_000)) if curve}
        runs |= rest
        if stopped := train_missing(out, data, args, poll, log, rest, 1):
            return runs, gains, stopped
    return runs, gains, None


def stage_latency(out: Path, data: q14.Data, args) -> dict:
    """numpy with OPENBLAS_NUM_THREADS=1, which is how the engine would score without torch."""
    model, rows = value.PairwiseModel(artifact.load_selected()), {}
    K = model._S.shape[-1]
    drafts = data.validation.champ[np.random.default_rng(0).choice(len(data.validation.y), 40, replace=False)].astype(np.intp)

    def timed(fn, repeats: int = 60) -> dict:
        times = []
        for i in range(repeats):
            t0 = time.perf_counter()
            fn(drafts[i % len(drafts)])
            times.append(1e3 * (time.perf_counter() - t0))
        return {"median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, 0.95)), "runs": repeats}

    def candidates(d: np.ndarray, slots) -> np.ndarray:
        c = np.repeat(d[None], K * len(slots), 0)
        for i, s in enumerate(slots):
            c[i * K:(i + 1) * K, s] = np.arange(K)
        return c
    for mixer in transformer.MIXERS:
        spec = Spec(mixer=mixer)
        p = transformer.init(spec, 1)
        for slots, label in (((2,), "one slot"), (tuple(range(10)), "ten slots")):
            rows[f"{mixer}, {label}"] = timed(lambda d: transformer.forward(spec, p, candidates(d, slots), np.zeros(K * len(slots), np.intp)))
    rows["the engine's pairwise model, one slot"] = timed(lambda d: model.candidates(value.Draft(tuple(int(x) for x in d), 0), 2))
    return {"numpy_one_thread": rows, "parameters": {m: transformer.size(transformer.init(Spec(mixer=m), 1)) for m in transformer.MIXERS}, "hard": []}


# Running a stage.

def plain(o):
    """numpy values as JSON can hold them."""
    return o.item() if isinstance(o, np.generic) else o.tolist() if isinstance(o, np.ndarray) else str(o)


def smoke_data(data: q14.Data) -> q14.Data:
    rows, few = pick(data, 1 << 15), np.arange(20_000)
    return data._replace(train=q14.Fold(*(a[rows] for a in data.train)), rowid=data.rowid[rows], validation=q14.Fold(*(a[few] for a in data.validation)),
                         player=data.player[few])


def gpu_stage(out: Path, data: q14.Data, args, watchdog: m5_guard.Watchdog, log) -> dict:
    """The benchmark, the pilots or the follow-up. Work whose stored result is current is not repeated and takes no GPU time. Its
    record keeps, under "computed", the readings and hard checks of the run that did the work."""
    record = out / f"{args.stage}.json"
    before = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
    computed = {"computed": before.get("computed", {**before["run"], "hard": before["hard"]})} if before else {}
    bench = json.loads((out / "bench.json").read_text(encoding="utf-8")) if (out / "bench.json").exists() else None
    if args.stage == "bench" and bench and bench["network_code"] == network_code():
        return {**bench, **computed, "hard": []}
    if args.stage == "followup" and before and not before["stopped"]:
        if all(f.stored() for f in planned(out, data, args.smoke, {n: Run(**x["run"]) for n, x in before["runs"].items()})):
            return {**before, **computed, "hard": []}
    meter, r, stopped = m6_torch.Meter(OUT / "gpu_budget.json", GPU_BUDGET, f"{args.stage}{' (smoke)' if args.smoke else ''}"), None, None

    def poll() -> None:
        watchdog.poll()
        meter.check()
    fresh = args.stage != "pilot" or not all(f.stored() for f in planned(out, data, args.smoke, RUNS))
    if fresh:
        try:
            with meter:
                m6_torch.setup("cuda")
                if args.stage == "bench":
                    r = {**stage_bench(out, data, args, poll, log), "network_code": network_code(), "versions": m5_torch.versions()}
                elif args.stage == "pilot":
                    stopped = train_missing(out, data, args, poll, log, RUNS)
                    save_projection_sample(data, planned(out, data, args.smoke, {n: RUNS[n] for n in ("R 2M", "R 2M, seed 2")}))
                else:
                    runs, gains, stopped = follow_up(out, data, args, poll, log)
                    r = {"development_gains": gains, "runs": runs}
                watchdog.check_now("at the end of the stage")
        except m6_torch.BudgetSpent as e:
            if args.stage != "pilot":
                raise
            stopped = str(e)
    if args.stage != "bench":
        runs = r.pop("runs") if r else RUNS
        r = {**(r or {}), "choice": bench["choice"], "runs": {f.name: x for f in planned(out, data, args.smoke, runs) if (x := f.stored())}, "stopped": stopped, "hard": []}
    return {**r, **({} if fresh else computed), "gpu_seconds": {"total": round(meter.used(), 1), "budget": GPU_BUDGET, "sessions": meter.sessions()}}


def execute(args, out: Path, policy: m5_guard.Policy) -> dict:
    t0, log, watchdog = time.time(), tune.Log(out / "logs" / f"{args.stage}.log"), m5_guard.Watchdog(policy)
    data = q14.load(dataset.ROOT, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    data = smoke_data(data) if args.smoke else data
    gpu = args.stage in GPU_STAGES

    if gpu:
        r = gpu_stage(out, data, args, watchdog, log)
    else:
        r = {"offsets": m6_eval.stage_offsets, "evaluate": m6_eval.stage_evaluate, "latency": stage_latency}[args.stage](out, data, args)
    memory = peak_memory_mb()
    r["hard"] = data.hard + r["hard"] + m5.policy_checks(policy, memory, watchdog if gpu else None)
    r["run"] = {"stage": args.stage, "device": args.device, "smoke": args.smoke, "seconds": round(time.time() - t0, 1), "memory": memory,
                "watchdog": watchdog.summary(), "commit": m5_t_eval.git_commit(), "code": {p: m5_guard.file_sha(m5_guard.REPO / p) for p in FILES}}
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
        from scripts.q1_4 import m6_report
        m6_report.write(OUT)
        return
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory check")
    if (args.device == "cuda") != (args.stage in GPU_STAGES):
        ap.error(f"{', '.join(GPU_STAGES)} need --device cuda, and no other stage takes it: importing torch on the CPU nears the CPU policy's memory limit")
    out, exp = OUT / "smoke" if args.smoke else OUT, args.experiment
    ledger = fps = None
    if args.plan is None and not args.smoke:
        ap.error("a real run belongs to a plan: use scripts.q1_4.m5_queue, or pass --plan and --experiment (D-122)")
    if args.plan is not None:
        plan = m5_guard.load_plan(args.plan)
        if plan.get("draft"):
            ap.error(f"{args.plan} is a draft plan; it runs only after its review")
        entry = ap.parse_args(m5_guard.entry(plan, exp)["args"])
        if (entry.stage, entry.device, entry.smoke) != (args.stage, args.device, args.smoke):
            ap.error(f"the arguments differ from experiment {exp}'s entry in {args.plan}")
        if missing := sorted(set(FILES) - set(plan["code"])):
            ap.error(f"{args.plan} must list {missing} under \"code\"")
        ledger, fps = m5_guard.Ledger(Path(plan["ledger"])), m5_guard.plan_fingerprints(plan)
        gate = m5_guard.gate(ledger, plan, exp, fps, rerun=args.rerun)
        print(f"gate {exp}: {gate.action}: {gate.reason}", flush=True)
        if gate.action != "run":
            sys.exit(gate.exit_code)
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
        (out / f"{args.stage}.json").write_text(json.dumps(r, indent=1, default=plain), encoding="utf-8")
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
