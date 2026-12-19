"""Checkpoint A of stage 1.4 (docs/research/Q1.4.md §5.1, §5.4 and §6): the counting controls on the
validation fold, and the optimizer benchmark for the LR models of src/logistic.py.

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.logistic --controls [--root data/arrays] [--out outputs/q1_4]
    python -m scripts.q1_4.logistic --bench [--games 1000000] [--threads 6] [--root ...] [--out ...]
    python -m scripts.q1_4.report [--out outputs/q1_4]     # the markdown from the JSON; reads no data

No test-fold outcome is read. load() reads every per-game field, blue_win included, through the memory
map at the selected rows outside the test fold, so no test-fold outcome ever enters memory, and a hard
check recomputes the fold of every row read from that row's own rowid.

The penalties are fixed before any run (§2.3): 1 / (16 tau2_g) on pair group g, from count_pairs on the
whole train fold at the frozen Q1.3 prior m = 50, and m / 4 on strengths, times kappa = 1 ("eb") or 1/16
("weak").

Every optimizer minimizes the same F, the sum form of src/logistic.py, and every run is scored by its
exact full-pass value (§4.4). L-BFGS and trust-region Newton step in u = sqrt(D) theta but evaluate F and
its gradient at theta = u / sqrt(D), so the penalty stays on theta whatever D is (pitfall 4). Adam's
minibatch gradient is the mean form (1/B) Z_b^T (p_b - y_b) + (Lambda / N) theta on every coordinate at
every step (pitfalls 1 and 2), with the penalty inside the gradient rather than decoupled (pitfall 3).
Over one epoch these gradients, weighted by B_b / N, add up to grad F / N exactly.

A Recorder times only the optimizer's own work. Trace points, their validation loss and any pass made
only for the trace run with its clock stopped and count as no pass. A validation pass costs about half a
training pass, so once a tight run has finished, later runs score validation only at points within
VALIDATE_GAP of the best F so far, and at their final point. The true F* is at most that best F, so every
point that can meet the selection target is scored. The selection rule compares cold
starts, the one start every optimizer runs, with Adam at its fastest learning rate.

The entry point refuses to run unless OPENBLAS_NUM_THREADS=1. Otherwise the OpenBLAS copies in numpy
and scipy commit about 740 MB of thread buffers at import, which no pass here uses (they use no BLAS)
but which the 1,500 MB peak-memory hard check counts.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import sys
import time
from collections import deque
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import optimize

from scripts.p0.build import peak_memory_mb
from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check, finish, sources
from scripts.q1_4 import pooled
from src import dataset, logistic, selection, splits
from src.evaluation import mean, swap_violation
from src.logistic import GROUP_BLOCK, MODELS, SLOTS, Layout, Problem
from src.splits import SUBSAMPLE_KEYS, TEST, TRAIN, VALIDATION

READ = ("duration", "rowid", "champ", "patch", "platform", "blue_win", "player")
FILES = ("scripts/q1_4/logistic.py", "src/logistic.py", "scripts/q1_4/pooled.py", "scripts/q1_3/counting.py")
SELECTION = Path("outputs/q1_2/selection.json")
REFERENCE = Path("outputs/q1_3/benchmark.json")
ISOLATION = ("blue_win, like every per-game field, is read through the memory map at the selected rows whose fold is "
             "not test, as sorted indices, so no test-fold outcome is loaded. The hard check recomputes the fold of "
             "every row read from its own rowid.")
LR3 = MODELS["LR3"]
PRIORS = (5.0, 10.0, 20.0, 50.0, 200.0, 1000.0)
EB_PRIOR = 50.0
KAPPAS = {"eb": 1.0, "weak": 1 / 16}
FULL_GAMES = 1_000_000
THRESHOLDS = (1e-4, 1e-6, 1e-8, 1e-10)
TARGET_GAP, TARGET_VALIDATION = 1e-8, 1e-7
VALIDATE_GAP = 1e-6
AGREEMENT = 1e-10
TIGHT_PASSES, RAW_PASSES = 3_000, 1_000
ADAM_RATES = (1e-3, 3e-3, 1e-2)
CLOSE = 1.2
TIGHT = frozenset({"lbfgs_pc", "newton_cg"})
STOCHASTIC = frozenset({"adam"})
SWAP_GAMES, SWAP_TOLERANCE = 10_000, 1e-9
S, SP, POOLED, BASELINE = "count_strength", "count_pairs", "pooled", "baseline"
PAIRED = ((SP, S), (POOLED, SP), (POOLED, S))
PASSES = ("loss_grad", "curvature", "hess_vec", "column_counts")
RULE = ("Choose the optimizer that reaches (F - F*)/N <= 1e-8 nats per game and a validation-loss gap of at most 1e-7 "
        "in the least wall-clock time at both penalty settings. Within 20%, prefer a deterministic method (Q1.4 §5.1). "
        "Compared on cold starts, the one start every optimizer runs; Adam at its fastest learning rate.")


class Fold(NamedTuple):
    """One fold's games: champ (n, 10) uint8, patch and platform (n,) uint8, y (n,) float64."""
    champ: np.ndarray
    patch: np.ndarray
    platform: np.ndarray
    y: np.ndarray


class Data(NamedTuple):
    """The train and validation folds. rowid (train) keys the nested subsamples, player (validation,
    (n, 10) ids) clusters the intervals. shape is (patches, champion codes, servers). sources and hard
    are the load's manifests and hard checks."""
    train: Fold
    validation: Fold
    rowid: np.ndarray
    player: np.ndarray
    shape: tuple
    sources: dict
    hard: list


class Scaling(NamedTuple):
    """The process and thread scaling measurement: worker counts, thread counts, synthetic games per
    worker and timed passes per worker."""
    workers: tuple = (1, 2, 4, 6)
    threads: tuple = (1, 2, 4, 6)
    games: int = FULL_GAMES
    reps: int = 3


def load(root: Path, selection_manifest: dict) -> Data:
    """The train and validation folds of Q1's selection, read at their rows only."""
    keep = selection.mask(root)
    manifests, hard = sources(root, READ, selection_manifest, keep)
    manifests["test_outcomes"] = ISOLATION
    sel = np.flatnonzero(keep)
    fold = splits.folds(np.asarray(dataset.load("rowid", root))[keep])
    rows, fold = sel[fold != TEST], fold[fold != TEST]
    del keep, sel

    def read(name: str) -> np.ndarray:
        return np.asarray(dataset.load(name, root)[rows])

    rowid = read("rowid")
    hard.append(check("test-fold games among the rows read for blue_win", int((splits.folds(rowid) == TEST).sum()), 0))
    y = read("blue_win").astype(np.float64)
    champ, patch, platform = read("champ"), read("patch"), read("platform")
    tr, va = fold == TRAIN, fold == VALIDATION
    player = np.asarray(dataset.load("player", root)[rows[va]])
    codes = dataset.codes(root)
    return Data(Fold(champ[tr], patch[tr], platform[tr], y[tr]), Fold(champ[va], patch[va], platform[va], y[va]),
                rowid[tr], player, (len(codes["patch"]), len(codes["champion"]), len(codes["platform"])), manifests, hard)


def penalties(counts: counting.Counts, reference_tau2) -> tuple[dict, dict]:
    """The empirical-Bayes penalties of §2.3 at kappa = 1, and the hard check that their tau2 is the Q1.3
    benchmark's count_pairs tau2."""
    tau2 = counting.tau2(counts, EB_PRIOR)
    ref = np.asarray(reference_tau2, dtype=np.float64)
    diff = float(np.max(np.abs(tau2 - ref) / np.abs(ref)))
    pen = {"prior": EB_PRIOR, "strength_lambda": EB_PRIOR / 4, "tau2": tau2.tolist(), "group_lambda": (1 / (16 * tau2)).tolist()}
    return pen, check("tau2 at m = 50 against the Q1.3 benchmark's, largest relative difference", diff, "below 1e-12",
                      ok=diff < 1e-12)


def penalty_vector(layout: Layout, pen: dict) -> np.ndarray:
    return logistic.penalty_vector(layout, pen["strength_lambda"], np.asarray(pen["group_lambda"]))


def warm_start(layout: Layout, blocks, counts: counting.Counts, prior: float) -> np.ndarray:
    """The counting solution in LR columns: count_strength's strengths and the pooled control's residuals
    (lane tables above the diagonal), 0 in every block the model does not use, as gauge_fix requires."""
    theta = np.zeros(layout.size)
    if "strength" in blocks:
        theta[:layout.strength_size] = counting.strength(counts.strength_n, counts.strength_w, prior).ravel()
    R = pooled.table(counts, prior, pooled.tau2(counts, prior))
    for g, block in enumerate(GROUP_BLOCK):
        if block in blocks:
            theta[layout.group_slice(g)] = (np.triu(R[g], 1) if block == "lane" else R[g]).ravel()
    return theta


def benchmark_problem(data: Data, games: int, penalty: np.ndarray) -> tuple[Problem, np.ndarray, np.ndarray, float]:
    """LR3 on the first `games` games of the nested subsample sequence (§5.1): the Problem, its alpha per
    server (logit of the subsample's own side-and-server rates), the warm start counted on the same games,
    and the seconds the warm start took."""
    tr = data.train
    idx = np.flatnonzero(splits.subsample(data.rowid, np.ones(len(tr.y), bool), games, SUBSAMPLE_KEYS[0]))
    t = time.perf_counter()
    counts = counting.count(*(a[idx] for a in tr), data.shape)
    layout = Layout(*data.shape[:2])
    warm = warm_start(layout, LR3, counts, EB_PRIOR)
    seconds = time.perf_counter() - t
    problem = Problem(layout, LR3, tr.champ[idx], tr.patch[idx], counts.alpha[tr.platform[idx]], tr.y[idx], penalty)
    return problem, counts.alpha, warm, seconds


class Recorder:
    """An optimizer's access to its Problem. It counts every pass by type, accumulates the seconds the
    optimizer spends, and keeps a trace point per iteration. A trace point, its validation loss and a
    pass made only for the trace run with the clock stopped and are not counted. With a reference F,
    validation is scored only at points within VALIDATE_GAP of it per game, and at the final point."""

    def __init__(self, problem: Problem, threads: int = 1, validate=None, reference: float | None = None):
        self.problem, self.threads, self.validate, self.reference = problem, threads, validate, reference
        self.passes = dict.fromkeys(PASSES, 0.0)
        self.trace: list[dict] = []
        self.seconds = 0.0
        self._recent = deque(maxlen=4)
        self._since = time.perf_counter()

    def count(self, kind: str, amount: float = 1.0) -> None:
        self.passes[kind] += amount

    def total(self) -> float:
        return sum(self.passes.values())

    def loss_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        self.count("loss_grad")
        f, g = logistic.loss_grad(self.problem, theta, self.threads)
        self._recent.append((theta.copy(), f, g))
        return f, g

    def curvature(self, theta: np.ndarray) -> np.ndarray:
        self.count("curvature")
        return logistic.curvature(self.problem, theta, self.threads)

    def hess_vec(self, w: np.ndarray, v: np.ndarray) -> np.ndarray:
        self.count("hess_vec")
        return logistic.hess_vec(self.problem, w, v, self.threads)

    def diagonal(self) -> np.ndarray:
        """D = column counts / 4 + penalty, the data's curvature at p = 1/2 plus the prior's (§5.1)."""
        self.count("column_counts")
        pr = self.problem
        return logistic.column_counts(pr.layout, pr.champ, pr.patch, self.threads) / 4 + pr.penalty

    def point(self, theta: np.ndarray, final: bool = False) -> None:
        self.seconds += time.perf_counter() - self._since
        known = next(((f, g) for x, f, g in self._recent if np.array_equal(x, theta)), None)
        f, g = known if known is not None else logistic.loss_grad(self.problem, theta, self.threads)
        near = self.reference is None or (f - self.reference) / len(self.problem.y) <= VALIDATE_GAP
        score = self.validate is not None and (near or final)
        self.trace.append({"passes": self.total(), "seconds": self.seconds, "f": f, "grad_norm": float(np.linalg.norm(g)),
                           "validation": self.validate(theta) if score else None})
        self._since = time.perf_counter()

    def close(self, theta: np.ndarray) -> dict:
        """The run's record, ending with a trace point at theta unless no pass has run since the last one."""
        if self.trace[-1]["passes"] != self.total():
            self.point(theta, final=True)
        elif self.trace[-1]["validation"] is None and self.validate is not None:
            self.trace[-1]["validation"] = self.validate(theta)
        last = self.trace[-1]
        return {"passes": last["passes"], "passes_by_type": dict(self.passes), "seconds": last["seconds"],
                "seconds_per_pass": last["seconds"] / last["passes"] if last["passes"] else None, "trace": self.trace}


def _info(res) -> dict:
    return {"message": str(res.message), "status": int(res.status), "iterations": int(res.nit), "evaluations": int(res.nfev)}


def lbfgs(rec: Recorder, theta0: np.ndarray, scale: np.ndarray | None = None,
          max_passes: int = TIGHT_PASSES, stop=None, options: dict | None = None) -> tuple[np.ndarray, dict]:
    """L-BFGS-B with memory 10 in u = sqrt(scale) theta, or in theta itself without a scale. stop(rec)
    is asked after every trace point and ends the run when it returns True. options replace the tight
    stop's."""
    root = np.ones(len(theta0)) if scale is None else np.sqrt(scale)

    def fun(u):
        f, g = rec.loss_grad(u / root)
        return f, g / root

    def callback(intermediate_result):
        rec.point(intermediate_result.x / root)
        if stop is not None and stop(rec):
            raise StopIteration

    rec.point(theta0)
    res = optimize.minimize(fun, theta0 * root, jac=True, method="L-BFGS-B", callback=callback,
                            options=options or {"maxcor": 10, "ftol": 1e-15, "gtol": 1e-8, "maxfun": max_passes,
                                                "maxiter": max_passes})
    return res.x / root, _info(res)


def newton_cg(rec: Recorder, theta0: np.ndarray, scale: np.ndarray,
              max_passes: int = TIGHT_PASSES) -> tuple[np.ndarray, dict]:
    """scipy's trust-region Newton-CG (trust-ncg) in u = sqrt(scale) theta. Hessian-vector products use the
    curvature of the point they are taken at, recomputed only when the point moves. Stops after the first
    iteration that ends past max_passes."""
    root = np.sqrt(scale)
    at = {}

    def fun(u):
        f, g = rec.loss_grad(u / root)
        return f, g / root

    def hessp(u, v):
        if not np.array_equal(at.get("u"), u):
            at["u"], at["w"] = u.copy(), rec.curvature(u / root)
        return rec.hess_vec(at["w"], v / root) / root

    def callback(intermediate_result):
        rec.point(intermediate_result.x / root)
        if rec.total() >= max_passes:
            raise StopIteration

    rec.point(theta0)
    res = optimize.minimize(fun, theta0 * root, jac=True, hessp=hessp, method="trust-ncg", callback=callback,
                            options={"gtol": 1e-6, "maxiter": 500})
    return res.x / root, _info(res)


def batch_gradient(problem: Problem, theta: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Adam's minibatch gradient in mean form, (1/B) Z_b^T (p_b - y_b) + (Lambda / N) theta, the penalty on
    every coordinate: loss_grad on the batch with the penalty scaled by B / N, divided by B."""
    b, n = len(rows), len(problem.y)
    batch = problem._replace(champ=problem.champ[rows], patch=problem.patch[rows], offset=problem.offset[rows],
                             y=problem.y[rows], penalty=problem.penalty * (b / n))
    return logistic.loss_grad(batch, theta)[1] / b


def adam(rec: Recorder, theta0: np.ndarray, lr: float, epochs: int = 20, batch: int = 8192, decay_epochs: int = 10,
         seed: int = 0) -> tuple[np.ndarray, dict]:
    """Adam (betas 0.9 and 0.999, eps 1e-8, bias correction) at rate lr for epochs - decay_epochs epochs,
    then decaying linearly to 0 over the rest. Epoch e visits the games in the keyed order
    default_rng([seed, e]). A batch counts as B / N passes. One trace point per epoch."""
    problem = rec.problem
    n = len(problem.y)
    per_epoch = -(-n // batch)
    steps, decay_from = epochs * per_epoch, (epochs - decay_epochs) * per_epoch
    theta = np.array(theta0, dtype=np.float64)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    rec.point(theta)
    for epoch in range(epochs):
        order = np.random.default_rng([seed, epoch]).permutation(n)
        for start in range(0, n, batch):
            rows = order[start:start + batch]
            g = batch_gradient(problem, theta, rows)
            rec.count("loss_grad", len(rows) / n)
            step += 1
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * g * g
            rate = lr * min(1.0, (steps - step + 1) / max(steps - decay_from, 1))
            theta -= rate * (m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps)
        rec.point(theta)
    return theta, {"message": f"{epochs} epochs of {per_epoch} batches", "status": 0, "iterations": step, "evaluations": step}


OPTIMIZERS = {
    "lbfgs_pc": lambda rec, theta0: lbfgs(rec, theta0, rec.diagonal(), TIGHT_PASSES),
    "newton_cg": lambda rec, theta0: newton_cg(rec, theta0, rec.diagonal(), TIGHT_PASSES),
    "lbfgs_raw": lambda rec, theta0: lbfgs(rec, theta0, None, RAW_PASSES),
    **{f"adam_{lr:g}": partial(adam, lr=lr) for lr in ADAM_RATES},
}
RUNS = (("lbfgs_pc", "cold"), ("lbfgs_pc", "warm"), ("newton_cg", "cold"), ("newton_cg", "warm"), ("lbfgs_raw", "cold"),
        *((f"adam_{lr:g}", "cold") for lr in ADAM_RATES))


def family(optimizer: str) -> str:
    return "adam" if optimizer.startswith("adam") else optimizer


def score(runs: dict, thetas: dict, n: int) -> dict:
    """F*, val* and every run's distance to them (§5.1). Adds to each run the passes and seconds to each
    gap threshold and to the selection target, and its final gaps."""
    tight = [k for k, r in runs.items() if family(r["optimizer"]) in TIGHT]
    ref = min(tight, key=lambda k: runs[k]["trace"][-1]["f"])
    f_star, val_star = runs[ref]["trace"][-1]["f"], runs[ref]["trace"][-1]["validation"]
    finals = [runs[k]["trace"][-1]["f"] for k in tight]

    def gap(p):
        return (p["f"] - f_star) / n

    def first(trace, ok):
        return next(({"passes": p["passes"], "seconds": p["seconds"]} for p in trace if ok(p)), None)

    for r in runs.values():
        r["to_gap"] = {f"{t:g}": first(r["trace"], lambda p, t=t: gap(p) <= t) for t in THRESHOLDS}
        r["target"] = first(r["trace"], lambda p: gap(p) <= TARGET_GAP and p["validation"] is not None
                            and abs(p["validation"] - val_star) <= TARGET_VALIDATION)
        r["final_gap"] = gap(r["trace"][-1])
        r["final_validation_gap"] = r["trace"][-1]["validation"] - val_star
    return {"f_star": f_star, "validation_star": val_star, "reference_run": ref, "tight_runs": tight,
            "tight_relative_spread": (max(finals) - min(finals)) / abs(f_star),
            "tight_max_theta_difference": float(max(np.abs(thetas[k] - thetas[ref]).max() for k in tight))}


def benchmark_setting(problem: Problem, warm: np.ndarray, threads: int, validate, t0: float) -> dict:
    runs, thetas, best = {}, {}, None
    for optimizer, start in RUNS:
        rec = Recorder(problem, threads, validate, best)
        theta, info = OPTIMIZERS[optimizer](rec, warm if start == "warm" else np.zeros(problem.layout.size))
        name = f"{optimizer}_{start}"
        runs[name] = {"optimizer": optimizer, "start": start, **info, **rec.close(theta)}
        if family(optimizer) in TIGHT:
            thetas[name] = theta
            f = runs[name]["trace"][-1]["f"]
            best = f if best is None else min(best, f)
        mark(t0, f"  {name}: {runs[name]['passes']:.0f} passes, {runs[name]['seconds']:.1f} s, F {runs[name]['trace'][-1]['f']:.10g}")
    return {**score(runs, thetas, len(problem.y)), "runs": runs}


def target_times(settings: dict) -> dict:
    """Seconds to the selection target per optimizer and setting, from cold starts, with Adam at its
    fastest learning rate. None where a run never reached it."""
    out: dict[str, dict] = {}
    for setting, s in settings.items():
        for r in s["runs"].values():
            if r["start"] != "cold":
                continue
            t = None if r["target"] is None else r["target"]["seconds"]
            have = out.setdefault(family(r["optimizer"]), {}).get(setting)
            out[family(r["optimizer"])][setting] = t if have is None else have if t is None else min(have, t)
    return out


def select(times: dict) -> dict:
    """§5.1's rule on times[optimizer][setting], the seconds to the target or None. An optimizer must reach
    the target at every setting. The winner is the fastest at every setting; if no optimizer is, the
    least total time. A deterministic optimizer within 20% of a stochastic winner at every setting
    replaces it."""
    settings = sorted({s for t in times.values() for s in t})
    eligible = {o: t for o, t in times.items() if all(t.get(s) is not None for s in settings)}
    out = {"rule": RULE, "ineligible": sorted(set(times) - set(eligible))}
    if not eligible:
        return {**out, "winner": None, "fastest": {}, "reason": "no optimizer reached the target at every setting"}

    def total(o):
        return sum(eligible[o][s] for s in settings)

    fastest = {s: min(eligible, key=lambda o: eligible[o][s]) for s in settings}
    if len(set(fastest.values())) == 1:
        winner = fastest[settings[0]]
        reason = f"{winner} reached the target fastest at every setting"
    else:
        winner = min(eligible, key=total)
        reason = (f"no optimizer was fastest at every setting ({', '.join(f'{s}: {o}' for s, o in fastest.items())}); "
                  f"{winner} has the least total time")
    if winner in STOCHASTIC:
        close = [o for o in eligible if o not in STOCHASTIC
                 and all(eligible[o][s] <= CLOSE * eligible[winner][s] for s in settings)]
        if close:
            deterministic = min(close, key=total)
            reason += f"; {deterministic} is deterministic and within 20% of it at every setting, so it is preferred"
            winner = deterministic
    return {**out, "winner": winner, "fastest": fastest, "reason": reason}


def spread(seconds: list[float]) -> dict:
    return {"median": float(np.median(seconds)), "min": float(min(seconds)), "max": float(max(seconds)), "seconds": seconds}


def timings(problem: Problem, train: Problem, threads: int) -> dict:
    """Unit costs (§6.3): loss_grad on the subsample and on the whole train fold at 1 and `threads`
    threads, alternating, and curvature and hess_vec on the subsample at `threads`."""
    def clock(fn, settings, reps):
        out = {t: [] for t in settings}
        for _ in range(reps):
            for t in settings:
                start = time.perf_counter()
                fn(t)
                out[t].append(time.perf_counter() - start)
        return {str(t): spread(v) for t, v in out.items()}

    zero, both = np.zeros(problem.layout.size), sorted({1, threads})
    w = logistic.curvature(problem, zero, threads)
    return {"games": len(problem.y), "train_games": len(train.y),
            "loss_grad_subsample": clock(lambda t: logistic.loss_grad(problem, zero, t), both, 5),
            "loss_grad_train_fold": clock(lambda t: logistic.loss_grad(train, zero, t), both, 3),
            "curvature_subsample": clock(lambda t: logistic.curvature(problem, zero, t), (threads,), 3),
            "hess_vec_subsample": clock(lambda t: logistic.hess_vec(problem, w, zero + 1.0, t), (threads,), 3)}


def synthetic_share(games: int, seed: int, layout: Layout = Layout(5, 173)) -> Problem:
    """A synthetic training set with the real layout: Zipf-like champion popularity and ten different
    champions per game, drawn by the Gumbel top-k trick in blocks so memory stays bounded."""
    P, K = layout
    rng = np.random.default_rng(seed)
    log_weight = -np.log(rng.permutation(np.arange(1, K + 1)))
    champ = np.empty((games, SLOTS), np.uint8)
    for start in range(0, games, 50_000):
        keys = log_weight + rng.gumbel(size=(min(50_000, games - start), K))
        champ[start:start + len(keys)] = rng.permuted(np.argpartition(-keys, SLOTS, axis=1)[:, :SLOTS], axis=1)
    return Problem(layout, LR3, champ, rng.integers(P, size=games, dtype=np.uint8), rng.normal(0.0, 0.05, games),
                   (rng.random(games) < 0.5).astype(np.float64), np.ones(layout.size))


def _scaling_worker(seed: int, games: int, reps: int, barrier, results) -> None:
    problem = synthetic_share(games, seed)
    theta = np.zeros(problem.layout.size)
    barrier.wait(timeout=600)
    seconds = []
    for _ in range(reps):
        start = time.perf_counter()
        logistic.loss_grad(problem, theta, 1)
        seconds.append(time.perf_counter() - start)
    results.put((seconds, peak_memory_mb().get("peak_private_mb")))


def scaling(s: Scaling) -> dict:
    """Weak scaling over processes (each its own synthetic share, single-threaded loss_grad, started
    together after a barrier) beside thread scaling on one share in this process."""
    ctx = mp.get_context("spawn")
    processes = []
    for k in s.workers:
        barrier, results = ctx.Barrier(k), ctx.Queue()
        procs = [ctx.Process(target=_scaling_worker, args=(i, s.games, s.reps, barrier, results), daemon=True) for i in range(k)]
        for p in procs:
            p.start()
        got = []
        while len(got) < k:
            try:
                got.append(results.get(timeout=10))
            except queue.Empty:
                if any(p.exitcode not in (None, 0) for p in procs):
                    raise RuntimeError(f"a scaling worker failed, exit codes {[p.exitcode for p in procs]}") from None
        for p in procs:
            p.join()
        medians = sorted(float(np.median(t)) for t, _ in got)
        peaks = [m for _, m in got if m is not None]
        processes.append({"workers": k, "median_pass_seconds": float(np.median(medians)), "worker_medians": medians,
                          "games_per_second": float(sum(s.games / m for m in medians)),
                          "worker_peak_private_mb": max(peaks) if peaks else None})
    problem = synthetic_share(s.games, 0)
    theta = np.zeros(problem.layout.size)
    threads = []
    for t in s.threads:
        seconds = []
        for _ in range(s.reps):
            start = time.perf_counter()
            logistic.loss_grad(problem, theta, t)
            seconds.append(time.perf_counter() - start)
        threads.append({"threads": t, "median_pass_seconds": float(np.median(seconds)), "seconds": seconds,
                        "games_per_second": s.games / float(np.median(seconds))})
    return {"games_per_worker": s.games, "reps": s.reps, "layout": list(problem.layout), "processes": processes, "threads": threads}


def mark(t0: float, what: str) -> None:
    print(f"{what} [{time.time() - t0:.0f}s]", flush=True)


def bench(data: Data, reference_tau2, games: int = FULL_GAMES, threads: int = 6, scale: Scaling | None = Scaling()) -> dict:
    """The optimizer benchmark of §5.1 and the unit-cost and scaling measurements of §6. scale=None skips
    the process and thread scaling."""
    t0 = time.time()
    layout = Layout(*data.shape[:2])
    tr, va = data.train, data.validation
    counts = counting.count(*tr, data.shape)
    pen, tau_check = penalties(counts, reference_tau2)
    eb = penalty_vector(layout, pen)
    r = {"hard": [*data.hard, tau_check], "sources": data.sources, "games": games, "smoke": games < FULL_GAMES,
         "threads": threads, "train_fold_games": len(tr.y), "validation_games": len(va.y), "columns": layout.size,
         "subsample_key": hex(SUBSAMPLE_KEYS[0]), "penalties": pen, "kappas": KAPPAS, "thresholds": list(THRESHOLDS),
         "target": {"gap": TARGET_GAP, "validation_gap": TARGET_VALIDATION}}
    problem, alpha, warm, r["warm_start_seconds"] = benchmark_problem(data, games, eb)
    train = Problem(layout, LR3, tr.champ, tr.patch, counts.alpha[tr.platform], tr.y, eb)
    del counts
    mark(t0, "problem built")
    r["timing"] = timings(problem, train, threads)
    del train
    mark(t0, "unit costs measured")
    if scale is not None:
        r["scaling"] = scaling(scale)
        mark(t0, "scaling measured")

    offset_v = alpha[va.platform]

    def validate(theta):
        return float(nll(logistic.logits(layout, LR3, theta, va.champ, va.patch, offset_v, threads), va.y).mean())

    r["settings"] = {}
    for setting, kappa in KAPPAS.items():
        mark(t0, f"setting {setting}")
        s = benchmark_setting(problem._replace(penalty=kappa * eb), warm, threads, validate, t0)
        r["settings"][setting] = {"kappa": kappa, **s}
        r["hard"].append(check(f"{setting}: final F of the four tight runs agree, relative spread", s["tight_relative_spread"],
                               f"below {AGREEMENT:g}", ok=s["tight_relative_spread"] <= AGREEMENT))
    times = target_times(r["settings"])
    r["selection"] = {"times": times, **select(times)}
    finish(r, t0, FILES)
    return r


def family_logit(name: str, model, champ, patch, platform) -> np.ndarray:
    return (pooled if name == POOLED else counting).logit(model, champ, patch, platform)


def controls(data: Data, reference_tau2, priors=PRIORS) -> dict:
    """count_strength, count_pairs and the pooled control on the validation fold (§5.4), each tuned over
    priors, from the counts of the whole train fold."""
    t0 = time.time()
    tr, va = data.train, data.validation
    counts = counting.count(*tr, data.shape)
    pen, tau_check = penalties(counts, reference_tau2)
    models, grid = {}, {}
    models[S], grid[S] = counting.tune(counts, False, *va, priors)
    models[SP], grid[SP] = counting.tune(counts, True, *va, priors)
    models[POOLED], grid[POOLED] = pooled.tune(counts, *va, priors)
    offset = counts.alpha[va.platform]
    loss = {BASELINE: nll(offset, va.y), **{f: nll(family_logit(f, m, *va[:3]), va.y) for f, m in models.items()}}

    idx = np.arange(min(SWAP_GAMES, len(va.y)))
    swap = {f: swap_violation(family_logit(f, m, va.champ[idx], va.patch[idx], va.platform[idx]),
                              family_logit(f, m, np.roll(va.champ[idx], 5, axis=1), va.patch[idx], va.platform[idx]),
                              offset[idx]) for f, m in models.items()}
    families = {f: {"prior": m.prior, "slope": m.slope, "validation_log_loss": float(loss[f].mean()),
                    "grid": [{"prior": p, **v} for p, v in grid[f].items()],
                    "delta": est(mean(loss[BASELINE] - loss[f]), data.player), "swap_violation": swap[f]}
                for f, m in models.items()}
    families[SP]["tau2"] = {"tuned": models[SP].tau2.tolist(), "prior_50": counting.tau2(counts, 50.0).tolist()}
    families[POOLED]["tau2"] = {"tuned": models[POOLED].tau2.tolist(), "prior_50": pooled.tau2(counts, 50.0).tolist()}
    r = {"hard": [*data.hard, tau_check,
                  check(f"swap antisymmetry on {len(idx):,} validation games, largest violation", swap,
                        f"below {SWAP_TOLERANCE:g}", ok=all(v < SWAP_TOLERANCE for v in swap.values()))],
         "sources": data.sources, "train_games": len(tr.y), "validation_games": len(va.y), "priors": list(priors),
         "penalties": pen, "baseline_log_loss": float(loss[BASELINE].mean()), "families": families,
         "paired": {f"{a} - {b}": est(mean(loss[b] - loss[a]), data.player) for a, b in PAIRED}}
    finish(r, t0, FILES)
    return r


def write(r: dict, path: Path) -> None:
    path.write_text(json.dumps(r, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--bench", action="store_true")
    ap.add_argument("--games", type=int, help=f"benchmark subsample size, default {FULL_GAMES:,}; fewer is a smoke run")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args()
    if args.controls and args.games is not None:
        ap.error("--controls always uses the whole train fold")
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory hard check")
    t0 = time.time()
    data = load(args.root, json.loads(SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][SP]["tau2"]
    mark(t0, "loaded")
    if args.controls:
        r, name = controls(data, reference), "controls.json"
    else:
        r, name = bench(data, reference, args.games or FULL_GAMES, args.threads), "optimizers.json"
    r["run"]["seconds_with_load"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    write(r, args.out / name)
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    print(f"wrote {args.out / name}; hard checks failed: {failed or 'none'}. Markdown: python -m scripts.q1_4.report --out {args.out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
