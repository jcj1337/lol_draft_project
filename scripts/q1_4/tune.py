"""Checkpoint B and the tuning of stage 1.4's LR models (docs/research/Q1.4.md §5.2 and §5.3).

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.tune --full-run [--threads 6] [--root data/arrays] [--out outputs/q1_4]
    python -m scripts.q1_4.tune --tune     [--threads 6] [--root data/arrays] [--out outputs/q1_4]

--full-run is checkpoint B: LR3 at the empirical-Bayes penalties on the whole train fold, from the
counting solution, by preconditioned L-BFGS to the tight stop of checkpoint A, with validation loss
scored at every iteration (clock stopped). It records where the early-stop rules of OD-18 would have
stopped without stopping, then restarts L-BFGS with an empty memory for 50 iterations (§5.2). The
adoption rule for tuning, fixed before the run: a rule is adopted if at its trigger (F - F*)/N <= 1e-8
and |val - val*| <= 1e-7 nats per game, trying 1e-9 then 1e-10 per game over 10 iterations; with
neither, every tuning fit runs to the tight stop.

--tune runs §5.3 for LR1, LR2, LR2E, LR3, LR3's per-class refinement and the shared-penalty LR3, then
runs each selected model to the tight stop with the restart check. Every fit is saved as it finishes
(outputs/q1_4/fits/, git-ignored) and a rerun reuses every saved fit, so the run can stop and resume
anywhere. Penalties are exponents of 2: kappa = 2**e per class, or one lambda = 2**e for every column.

No test-fold outcome is read (scripts.q1_4.logistic.load).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.p0.build import peak_memory_mb, sha256
from scripts.q1_3 import counting
from scripts.q1_3.benchmark import nll
from scripts.q1_3.splits import check, finish
from scripts.q1_4 import logistic as q14
from src import dataset, logistic
from src.logistic import GROUP_BLOCK, MODELS, Layout, Problem

FILES = ("scripts/q1_4/tune.py", "scripts/q1_4/logistic.py", "src/logistic.py", "scripts/q1_4/pooled.py",
         "scripts/q1_3/counting.py")
WINDOW = 10
RULES = (1e-9, 1e-10)
TARGET_GAP, TARGET_VALIDATION = 1e-8, 1e-7
RESTART_ITERATIONS, RESTART_TOLERANCE = 50, 1e-9
RESTART_OPTIONS = {"maxcor": 10, "ftol": 0.0, "gtol": 0.0, "maxiter": RESTART_ITERATIONS, "maxfun": 4 * RESTART_ITERATIONS}
PREDICTED = {"passes_1m_eb": 188.0, "exponent": -0.47, "data_ratio": 8.0, "realistic_passes": 550}

CLASSES = {"LR1": ("S",), "LR2": ("S", "A"), "LR2E": ("S", "L", "X"), "LR3": ("S", "L", "X", "A"), "LR3shared": ("lam",)}
BLOCK_CLASS = {"lane": "L", "cross_role": "X", "ally": "A"}


class Setup(NamedTuple):
    """Everything a fit needs that does not depend on its penalty."""
    data: q14.Data
    layout: Layout
    counts: counting.Counts
    pen: dict
    column_counts: np.ndarray
    hard: list
    threads: int


def setup(data: q14.Data, reference_tau2, threads: int) -> Setup:
    layout = Layout(*data.shape[:2])
    counts = counting.count(*data.train, data.shape)
    pen, tau_check = q14.penalties(counts, reference_tau2)
    cc = logistic.column_counts(layout, data.train.champ, data.train.patch, threads)
    return Setup(data, layout, counts, pen, cc, [*data.hard, tau_check], threads)


def blocks(model: str) -> tuple[str, ...]:
    return MODELS["LR3" if model == "LR3shared" else model]


def penalty(s: Setup, model: str, exps: dict) -> np.ndarray:
    """lambda per column: 2**exps["lam"] everywhere for LR3shared, else kappa = 2**e times the
    empirical-Bayes penalty of each class (S strengths, L lane, X cross-role, A ally)."""
    if model == "LR3shared":
        return np.full(s.layout.size, 2.0 ** exps["lam"])
    kappa = {c: 2.0 ** exps.get(c, 0) for c in "SLXA"}
    groups = np.array([kappa[BLOCK_CLASS[b]] for b in GROUP_BLOCK]) * np.asarray(s.pen["group_lambda"])
    return logistic.penalty_vector(s.layout, kappa["S"] * s.pen["strength_lambda"], groups)


def problem(s: Setup, model: str, exps: dict) -> Problem:
    tr = s.data.train
    return Problem(s.layout, blocks(model), tr.champ, tr.patch, s.counts.alpha[tr.platform], tr.y, penalty(s, model, exps))


def validation_logits(s: Setup, model: str, theta: np.ndarray) -> np.ndarray:
    va = s.data.validation
    return logistic.logits(s.layout, blocks(model), theta, va.champ, va.patch, s.counts.alpha[va.platform], s.threads)


def validate(s: Setup, model: str, theta: np.ndarray) -> float:
    return float(nll(validation_logits(s, model, theta), s.data.validation.y).mean())


def counting_start(s: Setup, model: str) -> np.ndarray:
    return q14.warm_start(s.layout, blocks(model), s.counts, q14.EB_PRIOR)


def key(model: str, exps: dict, mode: str) -> str:
    return "_".join([model, *(f"{c}{exps[c]:+d}" for c in CLASSES[model]), mode])


def triggered(trace: list, n: int, tol: float) -> bool:
    """OD-18's rule: F fell by less than tol nats per game over the last WINDOW iterations."""
    return len(trace) > WINDOW and (trace[-1 - WINDOW]["f"] - trace[-1]["f"]) / n < tol


def compact(trace: list) -> list:
    return [[p["passes"], round(p["seconds"], 3), p["f"], p["grad_norm"]] for p in trace]


def fit(s: Setup, model: str, exps: dict, theta0: np.ndarray, rule: float | None, start: str) -> tuple[np.ndarray, dict]:
    """One preconditioned L-BFGS fit: to the tight stop when rule is None, else until OD-18's rule
    with threshold rule triggers. Validation is scored once, at the end."""
    pr = problem(s, model, exps)
    rec = q14.Recorder(pr, s.threads)
    stop = None if rule is None else (lambda r: triggered(r.trace, len(pr.y), rule))
    theta, info = q14.lbfgs(rec, theta0, s.column_counts / 4 + pr.penalty, stop=stop)
    r = rec.close(theta)
    last = r["trace"][-1]
    return theta, {"key": key(model, exps, "tight" if rule is None else "early"), "model": model, "exps": exps,
                   "mode": "tight" if rule is None else "early", "rule": rule, "start": start, **info,
                   "passes": r["passes"], "seconds": r["seconds"], "seconds_per_pass": r["seconds_per_pass"],
                   "f": last["f"], "f_per_game": last["f"] / len(pr.y), "grad_norm": last["grad_norm"],
                   "validation": validate(s, model, theta), "trace": compact(r["trace"])}


def restart(s: Setup, model: str, exps: dict, theta: np.ndarray, f: float, val: float) -> tuple[dict, np.ndarray]:
    """§5.2's check: L-BFGS restarted with an empty memory for RESTART_ITERATIONS iterations must move
    the validation loss by less than RESTART_TOLERANCE nats per game."""
    pr = problem(s, model, exps)
    rec = q14.Recorder(pr, s.threads)
    theta2, info = q14.lbfgs(rec, theta, s.column_counts / 4 + pr.penalty, options=RESTART_OPTIONS)
    r = rec.close(theta2)
    val2 = validate(s, model, theta2)
    n = len(pr.y)
    return {**info, "passes": r["passes"], "seconds": r["seconds"], "f_before": f, "f_after": r["trace"][-1]["f"],
            "f_change_per_game": (f - r["trace"][-1]["f"]) / n, "validation_before": val, "validation_after": val2,
            "validation_change": abs(val2 - val), "max_theta_change": float(np.abs(theta2 - theta).max()),
            "ok": abs(val2 - val) < RESTART_TOLERANCE}, theta2


class Store:
    """Fits saved as <key>.npy (theta) and <key>.json (record, with the theta's SHA-256), the JSON
    written last and both renamed into place, so a crash leaves no fit that looks complete."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def record(self, k: str) -> dict | None:
        j, t = self.root / f"{k}.json", self.root / f"{k}.npy"
        if not (j.exists() and t.exists()):
            return None
        r = json.loads(j.read_text(encoding="utf-8"))
        return r if sha256(t) == r.get("theta_sha256") else None

    def theta(self, k: str) -> np.ndarray:
        return np.load(self.root / f"{k}.npy")

    def put(self, r: dict, theta: np.ndarray) -> None:
        t, j = self.root / f"{r['key']}.npy", self.root / f"{r['key']}.json"
        t_tmp, j_tmp = self.root / f"{r['key']}.npy.tmp", self.root / f"{r['key']}.json.tmp"
        with open(t_tmp, "wb") as f:
            np.save(f, theta)
        os.replace(t_tmp, t)
        r["theta_sha256"] = sha256(t)
        j_tmp.write_text(json.dumps(r, default=_plain), encoding="utf-8")
        os.replace(j_tmp, j)


def _plain(o):
    return o.item() if hasattr(o, "item") else str(o)


class Log:
    """Timestamped progress lines, appended to a file and printed."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, what: str) -> None:
        mem = peak_memory_mb().get("peak_private_mb")
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} [peak {mem} MB] {what}"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)


def full_run(s: Setup, store: Store, log: Log) -> dict:
    """Checkpoint B (§5.2)."""
    t0 = time.time()
    model, exps = "LR3", {"S": 0, "L": 0, "X": 0, "A": 0}
    pr = problem(s, model, exps)
    n = len(pr.y)
    start = time.perf_counter()
    warm = counting_start(s, model)
    warm_seconds = time.perf_counter() - start
    rec = q14.Recorder(pr, s.threads, lambda th: validate(s, model, th))
    log(f"checkpoint B: LR3 kappa = 1 on {n:,} games, warm start in {warm_seconds:.1f} s")
    first = {}

    def note(r):
        for tol in RULES:
            if tol not in first and triggered(r.trace, n, tol):
                first[tol] = len(r.trace) - 1
                log(f"  rule {tol:g} would stop at iteration {first[tol]}, {r.total():.0f} passes, {r.seconds:.0f} s")
        if len(r.trace) % 25 == 0:
            p = r.trace[-1]
            log(f"  iteration {len(r.trace) - 1}: {p['passes']:.0f} passes, {p['seconds']:.0f} s, F/N {p['f'] / n:.12f}, "
                f"val {p['validation']:.10f}")
        return False

    theta, info = q14.lbfgs(rec, warm, s.column_counts / 4 + pr.penalty, stop=note)
    run = rec.close(theta)
    trace = run["trace"]
    tight = trace[-1]
    log(f"tight stop: {info['message']}, {run['passes']:.0f} passes, {run['seconds']:.0f} s")
    record = {"key": key(model, exps, "tight"), "model": model, "exps": exps, "mode": "tight", "rule": None,
              "start": "counting", **info, "passes": run["passes"], "seconds": run["seconds"],
              "seconds_per_pass": run["seconds_per_pass"], "f": tight["f"], "f_per_game": tight["f"] / n,
              "grad_norm": tight["grad_norm"], "validation": tight["validation"], "trace": compact(trace)}
    check_, _ = restart(s, model, exps, theta, tight["f"], tight["validation"])
    record["restart"] = check_
    store.put(record, theta)
    log(f"restart check: validation moved {check_['validation_change']:.2e}, F/N fell {check_['f_change_per_game']:.2e}, "
        f"ok {check_['ok']}")

    f_star = min(tight["f"], check_["f_after"])
    val_star = check_["validation_after"]
    rules = {}
    for tol in RULES:
        i = first.get(tol)
        if i is None:
            rules[f"{tol:g}"] = None
            continue
        p = trace[i]
        rules[f"{tol:g}"] = {"iteration": i, "passes": p["passes"], "seconds": p["seconds"], "f_per_game": p["f"] / n,
                             "validation": p["validation"], "gap": (p["f"] - f_star) / n,
                             "validation_gap": abs(p["validation"] - val_star),
                             "pass_saving": 1 - p["passes"] / run["passes"], "time_saving": 1 - p["seconds"] / run["seconds"],
                             "meets_target": (p["f"] - f_star) / n <= TARGET_GAP and abs(p["validation"] - val_star) <= TARGET_VALIDATION}
    adopted = next((tol for tol in RULES if rules[f"{tol:g}"] and rules[f"{tol:g}"]["meets_target"]), None)
    to_target = next(({"iteration": i, "passes": p["passes"], "seconds": p["seconds"]} for i, p in enumerate(trace)
                      if (p["f"] - f_star) / n <= TARGET_GAP and abs(p["validation"] - val_star) <= TARGET_VALIDATION), None)
    predicted = PREDICTED["passes_1m_eb"] * (1 / PREDICTED["data_ratio"]) ** PREDICTED["exponent"]
    r = {"hard": [*s.hard,
                  check("tight stop not ended by the pass cap (scipy status 1)", int(info["status"]), "not 1",
                        ok=int(info["status"]) != 1),
                  check(f"restart check: validation loss moved less than {RESTART_TOLERANCE:g} nats per game",
                        check_["validation_change"], f"below {RESTART_TOLERANCE:g}", ok=check_["ok"])],
         "sources": s.data.sources, "train_games": n, "validation_games": len(s.data.validation.y), "threads": s.threads,
         "columns": s.layout.size, "penalties": s.pen, "warm_start_seconds": warm_seconds,
         "warm_f_per_game": trace[0]["f"] / n, "warm_validation": trace[0]["validation"],
         "fit": {k: v for k, v in record.items() if k not in ("trace", "restart")}, "restart": check_,
         "f_star": f_star, "validation_star": val_star, "rules": rules, "adopted_rule": adopted, "to_target": to_target,
         "target": {"gap": TARGET_GAP, "validation_gap": TARGET_VALIDATION},
         "predicted": {**PREDICTED, "passes_tight": predicted}, "trace": compact(trace),
         "trace_validation": [p["validation"] for p in trace]}
    finish(r, t0, FILES)
    return r


REFINE_THRESHOLD = 1e-5
MARGIN_FLOOR = 1e-6
MAX_EXTENSIONS = 3
RESTART_ROUNDS = 3
GRIDS = {"LR1": (4, 2, 0, -2, -4), "interaction": (4, 2, 0, -2), "LR3shared": (12, 10, 8, 6, 4)}
INTERACTION = {"LR2": ("A",), "LR2E": ("L", "X"), "LR3": ("L", "X", "A")}
ORDER = ("LR1", "LR2", "LR2E", "LR3", "LR3shared")
NESTED = (("LR3", "LR2"), ("LR3", "LR2E"), ("LR2", "LR1"), ("LR2E", "LR1"))
NESTED_TOLERANCE = 1e-10
SUMMARY = ("key", "mode", "start", "message", "status", "iterations", "passes", "seconds", "seconds_per_pass", "f_per_game",
           "grad_norm", "validation", "early_validation", "early_error", "finished_at")


class Missing(Exception):
    """A fit the replay needs is not saved and computing is off."""


def with_(exps: dict, classes, e: int) -> dict:
    out = dict(exps)
    out.update({c: e for c in classes})
    return out


class Tuner:
    """§5.3 as a replay over the fit store. Each step asks for the fits it needs, which are read from the
    store when saved and computed otherwise, so the same calls resume a stopped run and summarize a
    finished one. A decision whose candidates sit within margin() of each other, or of the refinement
    threshold, is taken on tight fits. The margin is fixed from checkpoint B's observed early-stop error,
    so a replay takes the same decisions; later observed errors are recorded and flagged when larger."""

    def __init__(self, s: Setup, store: Store, log: Log, rule: float | None, error: float, compute: bool = True):
        self.s, self.store, self.log, self.rule, self.compute = s, store, log, rule, compute
        self.error = error
        self.done: dict[str, list[dict]] = {}
        self.steps: list[dict] = []
        self.flags: list[str] = []

    def margin(self) -> float:
        return max(MARGIN_FLOOR, 10 * self.error)

    def mode(self) -> str:
        return "tight" if self.rule is None else "early"

    def record(self, model: str, exps: dict) -> dict | None:
        r = self.store.record(key(model, exps, "tight"))
        if r is None and self.rule is not None:
            r = self.store.record(key(model, exps, "early"))
        return r

    def value(self, model: str, exps: dict) -> float:
        return self.record(model, exps)["validation"]

    def is_tight(self, model: str, exps: dict) -> bool:
        return self.store.record(key(model, exps, "tight")) is not None

    def _note(self, model: str, exps: dict) -> None:
        if exps not in self.done.setdefault(model, []):
            self.done[model].append(dict(exps))

    def start(self, model: str, exps: dict) -> tuple[str, np.ndarray]:
        """The nearest configuration fitted so far in this model, by L1 distance in exponents and the
        latest on ties, or the counting solution for the model's first fit."""
        prior = self.done.get(model, [])
        if not prior:
            return "counting", counting_start(self.s, model)
        i = min(range(len(prior)), key=lambda i: (sum(abs(prior[i][c] - exps[c]) for c in CLASSES[model]), -i))
        r = self.record(model, prior[i])
        return r["key"], self.store.theta(r["key"])

    def _run(self, model: str, exps: dict, theta0: np.ndarray, rule: float | None, start: str) -> tuple[dict, np.ndarray]:
        k = key(model, exps, "tight" if rule is None else "early")
        if not self.compute:
            raise Missing(k)
        self.log(f"fit {k} from {start}")
        theta, r = fit(self.s, model, exps, theta0, rule, start)
        r["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        return r, theta

    def ensure(self, model: str, exps: dict) -> dict:
        r = self.record(model, exps)
        if r is None:
            start, theta0 = self.start(model, exps)
            r, theta = self._run(model, exps, theta0, self.rule, start)
            self.store.put(r, theta)
            self.log(f"  {r['key']}: {r['passes']:.0f} passes, {r['seconds']:.0f} s, val {r['validation']:.10f}, {r['message']}")
        if int(r["status"]) == 1 and f"{r['key']}: stopped by the pass cap" not in self.flags:
            self.flags.append(f"{r['key']}: stopped by the pass cap")
        self._note(model, exps)
        return r

    def tighten(self, model: str, exps: dict) -> dict:
        """The configuration run on to the tight stop from its early fit, recording the early fit's
        validation error there."""
        early = self.ensure(model, exps)
        r = self.store.record(key(model, exps, "tight"))
        if r is None:
            r, theta = self._run(model, exps, self.store.theta(early["key"]), None, early["key"])
            r["early_validation"], r["early_error"] = early["validation"], abs(early["validation"] - r["validation"])
            self.store.put(r, theta)
            self.log(f"  {r['key']}: {r['passes']:.0f} more passes, {r['seconds']:.0f} s, val {r['validation']:.10f}, "
                     f"early error {r['early_error']:.2e}")
        return r

    def decide(self, model: str, cands: list[dict], why: str) -> dict:
        """The candidate with the lowest validation loss."""
        while True:
            vals = [self.value(model, e) for e in cands]
            b, m = int(np.argmin(vals)), self.margin()
            close = [e for e, v in zip(cands, vals) if v - vals[b] < m]
            loose = [e for e in close if not self.is_tight(model, e)]
            if len(close) < 2 or not loose:
                break
            for e in loose:
                self.tighten(model, e)
        self.steps.append({"model": model, "step": why, "candidates": [dict(e) for e in cands], "validation": vals,
                           "tight": [self.is_tight(model, e) for e in cands], "margin": m, "chosen": dict(cands[b])})
        self.log(f"decide {why}: {key(model, cands[b], '')[:-1]} (margin {m:.1e})")
        return cands[b]

    def adopt(self, model: str, base: dict, cand: dict, why: str) -> bool:
        """Whether cand lowers the validation loss of base by at least REFINE_THRESHOLD."""
        while True:
            gain, m = self.value(model, base) - self.value(model, cand), self.margin()
            loose = [e for e in (base, cand) if not self.is_tight(model, e)]
            if abs(gain - REFINE_THRESHOLD) >= m or not loose:
                break
            for e in loose:
                self.tighten(model, e)
        ok = gain >= REFINE_THRESHOLD
        self.steps.append({"model": model, "step": why, "base": dict(base), "candidate": dict(cand), "gain": gain,
                           "threshold": REFINE_THRESHOLD, "margin": m, "adopted": ok})
        self.log(f"adopt {why}: {key(model, cand, '')[:-1]} gains {gain:.2e}, adopted {ok}")
        return ok

    def grid(self, model: str, base: dict, classes, points, why: str, refine: bool) -> dict:
        """Fit points in the order given, extend past a winning edge one step at a time (at most
        MAX_EXTENSIONS steps), then, if refine, one factor-2 step toward the better neighbour."""
        def cfg(e):
            return with_(base, classes, e)

        tried = []
        for e in points:
            self.ensure(model, cfg(e))
            tried.append(e)
        for extension in range(MAX_EXTENSIONS + 1):
            be = self.decide(model, [cfg(e) for e in tried], f"{why}: grid")[classes[0]]
            edge = be + 2 if be == max(tried) else be - 2 if be == min(tried) else None
            if edge is None:
                break
            if extension == MAX_EXTENSIONS:
                self.flags.append(f"{why}: best value 2**{be} still at the grid edge after {MAX_EXTENSIONS} extensions")
                break
            self.ensure(model, cfg(edge))
            tried.append(edge)
        if refine:
            near = [e for e in (be + 2, be - 2) if e in tried]
            toward = near[0] if len(near) == 1 else self.decide(model, [cfg(e) for e in near], f"{why}: better neighbour")[classes[0]]
            step = be + (1 if toward > be else -1)
            self.ensure(model, cfg(step))
            tried.append(step)
            be = self.decide(model, [cfg(e) for e in tried], f"{why}: after the factor-2 step")[classes[0]]
        return cfg(be)

    def lr1(self) -> dict:
        return self.grid("LR1", {"S": 0}, ("S",), GRIDS["LR1"], "LR1 kappa_S", refine=True)

    def interaction(self, model: str, e_s: int) -> dict:
        cls = INTERACTION[model]
        best = self.grid(model, {"S": e_s, **{c: 0 for c in cls}}, cls, GRIDS["interaction"], f"{model} kappa_I", refine=True)
        s0 = best["S"]
        return self.grid(model, best, ("S",), (s0, s0 + 2, s0 - 2), f"{model} kappa_S", refine=False)

    def refine_lr3(self, base: dict) -> dict:
        """kappa_L, kappa_X and kappa_A in turn, each times 2 and 1/2 from the current base, the better one
        adopted only if it lowers validation loss by REFINE_THRESHOLD, then extended while it does."""
        for c in ("L", "X", "A"):
            up, down = with_(base, (c,), base[c] + 1), with_(base, (c,), base[c] - 1)
            self.ensure("LR3", up)
            self.ensure("LR3", down)
            cand = self.decide("LR3", [up, down], f"LR3 kappa_{c}: x2 or x1/2")
            direction = cand[c] - base[c]
            for extension in range(MAX_EXTENSIONS + 1):
                if not self.adopt("LR3", base, cand, f"LR3 kappa_{c}"):
                    break
                base = cand
                if extension == MAX_EXTENSIONS:
                    self.flags.append(f"LR3 kappa_{c}: still improving after {MAX_EXTENSIONS} extensions")
                    break
                cand = with_(base, (c,), base[c] + direction)
                self.ensure("LR3", cand)
        return base

    def shared(self) -> dict:
        return self.grid("LR3shared", {"lam": 0}, ("lam",), GRIDS["LR3shared"], "LR3shared lambda", refine=False)

    def final(self, model: str, exps: dict) -> dict:
        """The selected configuration at the tight stop, with the restart check of §5.2. A fit that fails
        the check runs on to the tight stop from the restart's end point and is checked again, at most
        RESTART_ROUNDS rounds in all."""
        r = self.tighten(model, exps)
        if "restart" not in r:
            if not self.compute:
                raise Missing(f"restart check of {r['key']}")
            theta, rounds = self.store.theta(r["key"]), []
            for _ in range(RESTART_ROUNDS):
                self.log(f"restart check of {r['key']}")
                check_, theta2 = restart(self.s, model, exps, theta, r["f"], r["validation"])
                rounds.append(check_)
                self.log(f"  validation moved {check_['validation_change']:.2e}, ok {check_['ok']}")
                if check_["ok"] or len(rounds) == RESTART_ROUNDS:
                    break
                more, theta = fit(self.s, model, exps, theta2, None, f"{r['key']} restart end")[::-1]
                r = {**r, **{k: more[k] for k in ("message", "status", "iterations", "evaluations", "f", "f_per_game",
                                                   "grad_norm", "validation")},
                     "passes": r["passes"] + check_["passes"] + more["passes"],
                     "seconds": r["seconds"] + check_["seconds"] + more["seconds"]}
            r["restart"], r["restart_rounds"] = rounds[-1], rounds
            if "early_validation" in r:
                r["early_error"] = abs(r["early_validation"] - r["validation"])
            if not rounds[-1]["ok"]:
                self.flags.append(f"{r['key']}: restart check failed after {RESTART_ROUNDS} rounds")
            self.store.put(r, theta)
        return r


def tune(s: Setup, store: Store, log: Log, full: dict, models=ORDER) -> dict:
    """§5.3 for the models given (LR1 is always replayed: the others start from its kappa_S), then each
    one's final fit. The result is complete only when models is ORDER."""
    t0 = time.time()
    rule = full["adopted_rule"]
    error = full["rules"][f"{rule:g}"]["validation_gap"] if rule is not None else 0.0
    tu = Tuner(s, store, log, rule, error)
    log(f"tuning {', '.join(models)}; early-stop rule {rule}, observed error {error:.2e}, margin {tu.margin():.1e}")
    selected = {"LR1": tu.lr1()}
    for m in ("LR2", "LR2E", "LR3"):
        if m in models:
            selected[m] = tu.interaction(m, selected["LR1"]["S"])
    if "LR3" in models:
        selected["LR3_before_refinement"] = selected["LR3"]
        selected["LR3"] = tu.refine_lr3(selected["LR3"])
    if "LR3shared" in models:
        selected["LR3shared"] = tu.shared()
    finals = {m: tu.final(m, selected[m]) for m in models}
    val = {m: f["validation"] for m, f in finals.items()}
    hard = list(s.hard)
    for m, f in finals.items():
        hard.append(check(f"{m}: final fit not ended by the pass cap", int(f["status"]), "not 1", ok=int(f["status"]) != 1))
        hard.append(check(f"{m}: restart check moved validation loss less than {RESTART_TOLERANCE:g}",
                          f["restart"]["validation_change"], f"below {RESTART_TOLERANCE:g}", ok=f["restart"]["ok"]))
    nested = nested_checks(selected, finals, val, len(s.data.train.y), hard)
    errors = {}
    for m, done in tu.done.items():
        for e in done:
            t = store.record(key(m, e, "tight"))
            if t is not None and "early_validation" in t:
                errors[t["key"]] = abs(t["early_validation"] - t["validation"])
                if errors[t["key"]] > tu.margin() / 10:
                    tu.flags.append(f"{t['key']}: early-stop validation error {errors[t['key']]:.2e} exceeds a tenth of the "
                                    f"decision margin {tu.margin():.1e}")
    fits = {m: [{"exps": e, **{mode: {k: r.get(k) for k in SUMMARY} if r else None
                                   for mode, r in (("early", store.record(key(m, e, "early"))),
                                                   ("tight", store.record(key(m, e, "tight"))))}}
                for e in tu.done.get(m, [])] for m in tu.done}
    records = [r for runs in fits.values() for f in runs for r in (f["early"], f["tight"]) if r]
    r = {"hard": hard, "sources": s.data.sources, "train_games": len(s.data.train.y),
         "validation_games": len(s.data.validation.y), "threads": s.threads, "penalties": s.pen, "rule": rule,
         "rule_error_checkpoint_b": error, "errors": errors, "margin_floor": MARGIN_FLOOR, "final_margin": tu.margin(),
         "refine_threshold": REFINE_THRESHOLD, "grids": GRIDS, "max_extensions": MAX_EXTENSIONS, "selected": selected,
         "finals": {m: {k: v for k, v in f.items() if k != "trace"} for m, f in finals.items()}, "fits": fits,
         "steps": tu.steps, "flags": tu.flags, "configurations": {m: len(v) for m, v in tu.done.items()}, "nested": nested,
         "compute": {"fits": len(records), "passes": sum(x["passes"] for x in records),
                     "seconds": sum(x["seconds"] for x in records)},
         "complete": tuple(models) == ORDER}
    finish(r, t0, FILES)
    return r


def nested_checks(exps: dict, records: dict, val: dict, n: int, hard: list) -> list[dict]:
    """D-075 and D-084. A larger model's tuned validation loss may exceed a smaller model's, so that difference
    is recorded, not checked. What nesting guarantees is narrower: when the larger model's penalties on the
    smaller model's blocks are the smaller model's, the smaller model's optimum padded with zero blocks is
    feasible for the larger one at no extra penalty, so the larger model's penalized training objective at
    its optimum cannot be higher. That is a hard check for pairs of fits run to the tight stop at matched
    penalties, and only for them."""
    out = []
    for big, small in NESTED:
        if big not in val or small not in val:
            continue
        matched = all(exps[big].get(c) == exps[small].get(c) for c in CLASSES[small])
        tight = records[big].get("mode", "tight") == records[small].get("mode", "tight") == "tight"
        row = {"larger": big, "smaller": small, "validation_difference": val[big] - val[small],
               "matched_penalties": matched, "both_tight": tight}
        if matched and tight:
            diff = (records[big]["f"] - records[small]["f"]) / n
            row["training_objective_difference_per_game"] = diff
            hard.append(check(f"nested training objective: {big} not above {small} at matched penalties, per game", diff,
                              f"at most {NESTED_TOLERANCE:g}", ok=diff <= NESTED_TOLERANCE))
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--full-run", action="store_true")
    mode.add_argument("--tune", action="store_true")
    ap.add_argument("--models", default=",".join(ORDER), help="--tune only: a comma-separated subset of " + ",".join(ORDER))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory hard check")
    t0 = time.time()
    subset = [m for m in ORDER if m in args.models.split(",")]
    log = Log(args.out / "logs" / ("full_run.log" if args.full_run else
                                   "tune.log" if tuple(subset) == ORDER else f"tune_{'_'.join(subset)}.log"))
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    s = setup(data, reference, args.threads)
    log(f"loaded and set up in {time.time() - t0:.0f} s")
    store = Store(args.out / "fits")
    if args.full_run:
        r, name = full_run(s, store, log), "full_run.json"
    else:
        models = tuple(m for m in ORDER if m in args.models.split(","))
        r = tune(s, store, log, json.loads((args.out / "full_run.json").read_text(encoding="utf-8")), models)
        name = "tuning.json" if r["complete"] else f"tuning_{'_'.join(models)}.json"
    r["run"]["seconds_with_load"] = round(time.time() - t0, 1)
    q14.write(r, args.out / name)
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    log(f"wrote {args.out / name}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
