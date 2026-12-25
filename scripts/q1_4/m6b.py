r"""M6 checkpoint B, full-scale training of the three networks (docs/research/Q1.4_M6.md, checkpoint B).

    $env:OPENBLAS_NUM_THREADS = "1"; $env:PYTHONHASHSEED = "0"
    .venv\Scripts\python -m scripts.q1_4.m6b --stage networks --device cuda --plan scripts/q1_4/plans/m6b.json --experiment b2_networks
    .venv\Scripts\python -m scripts.q1_4.m6b --stage report                       # report.md from the records, reads no data

    folds       GPU. Five fold fits of the engine's configuration and the cross-fitted offsets of M6-R (m6b_folds).
    networks    GPU. M6-P and M6-S: settings chosen on DEV_GAMES held-out training games, then SEEDS final fits on every
                training game.
    residual    GPU. M6-R the same way, on the cross-fitted offsets.
    edge        GPU. Exploratory, added after the searches: one step past the grid's edge for a standalone network chosen there,
                with final seeds if it gains more than ADOPT_SE standard errors. The rules of §B4 keep the committed choices.
    latency     CPU. Scoring time and memory on one CPU thread for each final network.
    export      CPU. M6-P's final fits as per-patch pair tables, with the parity check (m6b_export).
    beyond      CPU. The test of §6 for effects beyond pairs on M6-S and M6-R.
    evaluate    CPU. Every final fit and every ensemble on the validation fold, and the rules of §B4 (m6b_eval).

The CPU stages run only when the training plan's ledger records every GPU stage as completed under the current code.

A tuning fit trains on the training games outside the development set and is scored on it, so validation games choose
nothing. A final fit trains on every training game and its last step is the result; its validation curve is a diagnostic.
Every fit is stored with a fingerprint, so a rerun after a stop repeats only the fit in progress, from its checkpoint.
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
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_guard, m5_t_eval, m6, m6_eval, m6_torch, tune
from scripts.q1_4.m6_torch import Schedule
from src import dataset
from src.engine import artifact
from src.transformer import Spec

OUT = Path("outputs/q1_4/m6/b")
STAGES = ("folds", "networks", "residual", "edge", "latency", "export", "beyond", "evaluate")
TRAIN_PLAN = Path("scripts/q1_4/plans/m6b.json")
GPU_STAGES = ("folds", "networks", "residual", "edge")
GPU_BUDGET = 5.0 * 3600
SMOKE_GAMES, DEV_GAMES = 8_192, 500_000
SEEDS = (1, 2, 3)
CURVE_POINTS = 8
OOF, BASE = "out of fold", "baseline"
TRAIN_FILES = ("scripts/q1_4/m6b.py", "scripts/q1_4/m6b_folds.py", *m6.FILES)
EVAL_FILES = ("scripts/q1_4/m6b.py", "scripts/q1_4/m6b_eval.py", "scripts/q1_4/m6b_export.py", *m6.FILES)
ADOPT_SE = 2.0
COMPETITIVE = 1e-4


def files(stage: str) -> tuple:
    return TRAIN_FILES if stage in GPU_STAGES else EVAL_FILES


class Family(NamedTuple):
    """A network family and its search: a grid of (step size, decay) at `epochs`, then `epoch_options` at the best of the
    grid, then the `larger` network at the best so far."""
    offset: str
    mixer: str
    grid: tuple
    epochs: int
    epoch_options: tuple
    larger: dict


GRID = ((1e-3, 0.3), (1e-3, 1.0), (1e-3, 3.0), (3e-3, 0.3), (3e-3, 1.0), (3e-3, 3.0))
FAMILIES = {
    "P": Family(BASE, "pairs", GRID, 4, (2, 8), {"dim": 128, "ffn": 256}),
    "S": Family(BASE, "attention", GRID, 4, (2, 8), {"dim": 128, "layers": 4, "heads": 8, "ffn": 256}),
    "R": Family(OOF, "attention", ((3e-4, 1.0), (3e-4, 3.0), (3e-4, 10.0), (1e-3, 1.0), (1e-3, 3.0), (1e-3, 10.0)), 2, (1, 4), {}),
}
STAGE_FAMILIES = {"networks": ("P", "S"), "residual": ("R",), "edge": ("P", "S")}


class Config(NamedTuple):
    """One network and schedule of a family. changes alter Spec(mixer=...) and Schedule()."""
    family: str
    lr: float
    decay: float
    epochs: int
    spec: tuple = ()
    seed: int = 1

    @property
    def name(self) -> str:
        size = "".join(f", {k} {v}" for k, v in self.spec)
        return f"{self.family}, lr {self.lr:g}, decay {self.decay:g}, {self.epochs} epochs{size}" + (f", seed {self.seed}" if self.seed != 1 else "")

    def network(self) -> Spec:
        return Spec(mixer=FAMILIES[self.family].mixer, **dict(self.spec))

    def schedule(self, base: dict) -> Schedule:
        return Schedule(**{**base, "lr": self.lr, "weight_decay": self.decay, "epochs": self.epochs, "seed": self.seed})


def slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text)


def development(data: q14.Data, smoke: bool) -> np.ndarray:
    """The held-out training games that choose settings: the last DEV_GAMES in the nested subsample order, which every
    subsample of a smaller size leaves out."""
    n = len(data.rowid)
    dev = min(DEV_GAMES, n // 8) if smoke else DEV_GAMES
    return np.setdiff1d(np.arange(n), m6_eval.pick(data, n - dev))


class Store:
    """Fits on disk: <slug>.json (record), .npz (parameters), .d.npy (effect on the development games, tuning fits),
    .f.npy (effect on validation, final fits) and .t.npy (effect on the nested SAMPLE_GAMES subsample, final fits)."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str, suffix: str) -> Path:
        return self.root / f"{slug(name)}{suffix}"

    def record(self, name: str, fingerprint: str) -> dict | None:
        p = self.path(name, ".json")
        r = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
        return r if r and r["fingerprint"] == fingerprint else None


def fingerprint(c: Config, s: Schedule, rowid: np.ndarray, offsets_sha: str, role: str) -> str:
    body = {"config": c._asdict(), "schedule": s._asdict(), "spec": c.network()._asdict(), "games": m5.games_sha(rowid), "offsets": offsets_sha,
            "role": role, "torch": version("torch"), "code": m6.network_code()}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class Trainer:
    """Trains and stores fits of one stage. The training games of the current phase live on the device; a phase is either
    tuning (training games outside the development set, scored on it) or final (every training game, scored on validation)."""

    def __init__(self, out: Path, data: q14.Data, offsets: dict, offsets_sha: str, base: dict, smoke: bool, poll, log):
        self.out, self.data, self.offsets, self.sha, self.base, self.smoke, self.poll, self.log = out, data, offsets, offsets_sha, base, smoke, poll, log
        self.store = Store(out / "fits")
        self.dev = development(data, smoke)
        self.tune_rows = np.setdiff1d(np.arange(len(data.rowid)), self.dev)
        self.phase, self.games, self.scored = None, None, {}
        self.spent = []

    def _load(self, phase: str, offset: str) -> None:
        import torch
        if self.phase == (phase, offset):
            return
        self.games = self.scored = None
        torch.cuda.empty_cache()
        tr, va = self.data.train, self.data.validation
        rows = self.tune_rows if phase == "tune" else np.arange(len(tr.y))
        self.games = m6_torch.games(tr.champ[rows], tr.patch[rows], self.offsets[offset][rows], tr.y[rows], "cuda")
        if phase == "tune":
            d = self.dev
            self.scored = m6_torch.games(tr.champ[d], tr.patch[d], self.offsets[offset][d], tr.y[d], "cuda")
        else:
            self.scored = m6_torch.games(va.champ, va.patch, self.offsets[f"v {'engine' if offset == OOF else BASE}"], va.y, "cuda")
        self.phase = (phase, offset)

    def fit(self, c: Config, phase: str) -> dict:
        """The stored record of c in this phase, trained first if there is none."""
        import torch
        family = FAMILIES[c.family]
        s = c.schedule(self.base)
        if self.smoke:
            s = s._replace(batch=256, epochs=min(s.epochs, 2))
        rows = self.tune_rows if phase == "tune" else np.arange(len(self.data.rowid))
        name = f"{phase}: {c.name}"
        fp = fingerprint(c, s, self.data.rowid[rows], self.sha, phase)
        if r := self.store.record(name, fp):
            return r
        self._load(phase, family.offset)
        evaluations = CURVE_POINTS if phase == "final" else 2
        params, history, info = m6_torch.fit(c.network(), s, self.games, self.scored, "cuda", self.poll, self.store.path(name, ".partial.pt"), fp, evaluations)
        net, p = m6_torch.Network(c.network(), "cuda"), m6_torch.tensors(params, "cuda", grad=False)
        np.savez(self.store.path(name, ".npz"), **params)
        np.save(self.store.path(name, ".d.npy" if phase == "tune" else ".f.npy"), m6_torch.predict(net, p, self.scored))
        if phase == "final" and family.mixer == "attention":
            some = m6_eval.pick(self.data, min(m6_eval.SAMPLE_GAMES, len(self.data.rowid)))
            zero = np.zeros(len(some))
            g = m6_torch.games(self.data.train.champ[some], self.data.train.patch[some], zero, zero, "cuda")
            np.save(self.store.path(name, ".t.npy"), m6_torch.predict(net, p, g))
            del g
        del net, p
        torch.cuda.empty_cache()
        r = {"fingerprint": fp, "name": name, "slug": slug(name), "phase": phase, "config": c._asdict(), "schedule": s._asdict(), "spec": c.network()._asdict(),
             "offset": family.offset, "train_games": len(rows), "scored_games": len(self.scored.y), "history": history, **info}
        self.store.path(name, ".json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        self.spent.append(info["seconds"])
        self.log(f"{name}: held-out gain {1e3 * history[-1]['validation_gain']:.4f}e-3, training gain {1e3 * history[-1]['train_gain']:.4f}e-3, "
                 f"{info['seconds']:.0f} s, {info['parameters']:,} parameters")
        return r


def dev_losses(t: Trainer, r: dict) -> np.ndarray:
    """Per-game log loss on the development games of a stored tuning fit."""
    d = t.dev
    offset = t.offsets[FAMILIES[r["config"]["family"]].offset][d].astype(np.float64)
    f = np.load(t.store.path(r["name"], ".d.npy")).astype(np.float64)
    z, y = offset + f, t.data.train.y[d]
    return np.logaddexp(0, np.where(y == 1, -z, z))


def gain_and_se(t: Trainer, a: dict, b: dict | None = None) -> tuple[float, float]:
    """Mean and standard error, game by game, of b's loss minus a's on the development games (a's gain over b, or over its
    offset when b is None)."""
    la = dev_losses(t, a)
    if b is None:
        d, y = t.offsets[FAMILIES[a["config"]["family"]].offset][t.dev].astype(np.float64), t.data.train.y[t.dev]
        lb = np.logaddexp(0, np.where(y == 1, -d, d))
    else:
        lb = dev_losses(t, b)
    x = lb - la
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def search(t: Trainer, family: str) -> dict:
    """§B3's search on the development games. Returns every step, the chosen configuration and the competitive ones."""
    fam, steps = FAMILIES[family], []

    def run(cs: list[Config], why: str) -> list[tuple[Config, dict, float]]:
        out = []
        for c in cs:
            r = t.fit(c, "tune")
            out.append((c, r, gain_and_se(t, r)[0]))
        steps.append({"step": why, "fits": [{"name": c.name, "dev_gain": g, "seconds": r["seconds"]} for c, r, g in out]})
        return out

    grid = run([Config(family, lr, decay, fam.epochs) for lr, decay in fam.grid], "grid of step size and decay")
    best = max(grid, key=lambda x: x[2])
    epochs = run([best[0]._replace(epochs=e) for e in fam.epoch_options], "training length at the best of the grid")
    best = max([best, *epochs], key=lambda x: x[2])
    chosen, larger = best, None
    if fam.larger:
        (larger,) = run([best[0]._replace(spec=tuple(sorted(fam.larger.items())))], "the larger network at the best settings")
        diff, se = gain_and_se(t, larger[1], best[1])
        steps[-1]["against the base network"] = {"difference": diff, "se": se, "adopted": diff > ADOPT_SE * se}
        if diff > ADOPT_SE * se:
            chosen = larger
    other = None if larger is None else best if chosen is larger else larger
    competitive = [other[0]] if other is not None and other[2] >= chosen[2] - COMPETITIVE else []
    return {"steps": steps, "chosen": chosen[0].name, "chosen_config": chosen[0]._asdict(), "chosen_dev_gain": chosen[2],
            "competitive": [c._asdict() for c in competitive], "_chosen": chosen[0], "_competitive": competitive}


def edge(out: Path, t: Trainer) -> dict:
    """For each standalone family, the committed choice's step size and decay one grid step (a factor of 3) past the grid's edge
    where the choice sits on it, on the development games; the best gets SEEDS final fits if it beats the choice by more than
    ADOPT_SE standard errors."""
    networks, result = json.loads((out / "networks.json").read_text(encoding="utf-8"))["families"], {}
    for family in STAGE_FAMILIES["edge"]:
        fam, chosen = FAMILIES[family], Config(**{**networks[family]["chosen_config"], "spec": tuple(map(tuple, networks[family]["chosen_config"]["spec"]))})
        base = t.fit(chosen, "tune")
        lrs, decays = sorted({lr for lr, _ in fam.grid}), sorted({d for _, d in fam.grid})
        tries = [chosen._replace(lr=chosen.lr / 3)] if chosen.lr == lrs[0] else [chosen._replace(lr=chosen.lr * 3)] if chosen.lr == lrs[-1] else []
        tries += [chosen._replace(decay=chosen.decay / 3)] if chosen.decay == decays[0] else [chosen._replace(decay=chosen.decay * 3)] if chosen.decay == decays[-1] else []
        rows, best = [], None
        for c in tries:
            r = t.fit(c, "tune")
            diff, se = gain_and_se(t, r, base)
            rows.append({"name": c.name, "dev_gain": gain_and_se(t, r)[0], "against the choice": diff, "se": se, "seconds": r["seconds"]})
            if diff > ADOPT_SE * se and (best is None or diff > best[1]):
                best = (c, diff)
        finals = {best[0].name: [t.fit(best[0]._replace(seed=seed), "final")["name"] for seed in SEEDS]} if best else {}
        result[f"{family} edge"] = {"committed_choice": chosen.name, "tries": rows, "chosen": best[0].name if best else None, "finals": finals}
        t.log(f"{family} edge: {rows}; {'adopted ' + best[0].name if best else 'nothing beats the committed choice'}")
    return {"families": result, "exploratory": True, "fit_seconds": sum(t.spent), "hard": []}


def stage_train(out: Path, data: q14.Data, args, poll, log) -> dict:
    """Search, then SEEDS final fits of the chosen and the competitive configurations, family by family."""
    if args.stage in ("networks", "edge"):
        alpha = np.asarray(artifact.load_selected().manifest["baseline"]["log_odds_by_server"])
        offsets = {BASE: alpha[data.train.platform].astype(np.float32), f"v {BASE}": alpha[data.validation.platform]}
        sha = m6_eval.sha(offsets)
    else:
        z = np.load(out / "offsets.npz")
        offsets = {k: z[k] for k in (OOF, BASE, "v engine", "v baseline")}
        sha = json.loads((out / "folds.json").read_text(encoding="utf-8"))["offsets_sha256"]
    base = json.loads((m6.OUT / "bench.json").read_text(encoding="utf-8"))["choice"]
    t = Trainer(out, data, offsets, sha, base, args.smoke, poll, log)
    if args.stage == "edge":
        return edge(out, t)
    found = {family: search(t, family) for family in STAGE_FAMILIES[args.stage]}
    for family, x in found.items():
        log(f"{family}: chose {x['chosen']} (development gain {1e3 * x['chosen_dev_gain']:.4f}e-3)")
    result = {}
    for family, x in found.items():
        finals = {}
        for c in [x.pop("_chosen"), *x.pop("_competitive")]:
            finals[c._replace(seed=1).name] = [t.fit(c._replace(seed=seed), "final")["name"] for seed in SEEDS]
        result[family] = {**x, "finals": finals}
    return {"families": result, "development_games": len(t.dev), "tuning_games": len(t.tune_rows), "batch_and_precision": base,
            "fit_seconds": sum(t.spent), "hard": []}


# Running a stage.

def smoke_data(data: q14.Data) -> q14.Data:
    rows, few = m6_eval.pick(data, SMOKE_GAMES * 4), np.arange(20_000)
    return data._replace(train=q14.Fold(*(a[rows] for a in data.train)), rowid=data.rowid[rows], validation=q14.Fold(*(a[few] for a in data.validation)),
                         player=data.player[few])


def gpu_stage(out: Path, data: q14.Data, args, watchdog: m5_guard.Watchdog, log) -> dict:
    meter = m6_torch.Meter(OUT / "gpu_budget.json", GPU_BUDGET, f"{args.stage}{' (smoke)' if args.smoke else ''}")

    def poll() -> None:
        watchdog.poll()
        meter.check()
    with meter:
        m6_torch.setup("cuda")
        # Scoring 16,384 drafts at a time lifts the larger network's commit to 4,924 MB of the 4,600 allowed; 4,096 keeps it at 3,643
        # (measured at 8M games). Rows are scored independently, so the effects do not depend on it beyond rounding.
        m6_torch.EVAL_BATCH = 4096
        if args.stage == "folds":
            from scripts.q1_4 import m6b_folds
            m5.WATCHDOG = watchdog
            r = m6b_folds.stage_folds(out, data, args, log)
        else:
            r = stage_train(out, data, args, poll, log)
        watchdog.check_now("at the end of the stage")
    return {**r, "gpu_seconds": {"total": round(meter.used(), 1), "budget": GPU_BUDGET, "sessions": meter.sessions()}}


def execute(args, out: Path, policy: m5_guard.Policy) -> dict:
    t0, log, watchdog = time.time(), tune.Log(out / "logs" / f"{args.stage}.log"), m5_guard.Watchdog(policy)
    data = q14.load(dataset.ROOT, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    data = smoke_data(data) if args.smoke else data
    gpu = args.stage in GPU_STAGES
    if gpu:
        r = gpu_stage(out, data, args, watchdog, log)
    else:
        import importlib
        module, fn = {"evaluate": ("m6b_eval", "stage_evaluate"), "export": ("m6b_export", "stage_export"), "latency": ("m6b_eval", "stage_latency"),
                      "beyond": ("m6b_eval", "stage_beyond")}[args.stage]
        r = getattr(importlib.import_module(f"scripts.q1_4.{module}"), fn)(out, data, args)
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
        from scripts.q1_4 import m6b_report
        m6b_report.write(OUT)
        return
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory check")
    if (args.device == "cuda") != (args.stage in GPU_STAGES):
        ap.error(f"{', '.join(GPU_STAGES)} need --device cuda, and no other stage takes it")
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
