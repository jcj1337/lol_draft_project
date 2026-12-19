"""Diagnostics added after the overnight LR run, in answer to its review (docs/research/Q1.4.md R14).

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.diagnostics [--threads 6] [--root data/arrays] [--out outputs/q1_4]

Writes diagnostics.json. Five parts, none of which changes a selected model or writes to the fit store:

- equality: every pass of the blocked src/logistic.py against checkpoint A's (commit 6ba9747) on the real
  folds at the counting warm start: loss_grad, curvature and hess_vec on the train fold, logits on the
  validation fold, column_counts.
- early_stop: tuning fits copied from the store and run on to the tight stop in memory, their early-stop
  validation error, including both candidates of the closest decision (LR1, kappa_S = 1 against 1/2).
- isolation: LR3 fitted to the tight stop at the pooled control's own shrinkage (lambda_g = 1/(16 tau2) from
  pooled tau2, lambda_S = m/4, at the control's tuned prior m), so LR3iso - pooled measures joint estimation
  with the shrinkage target held fixed (Q1.4 R4).
- selection: selection optimism by split halves of the validation fold. Each LR model's configurations are
  selected on one half and scored on the other.
- rows: why the gauge fix moves so much strength (Q1.4 R5): each champion's pick-weighted and unweighted
  row means in raw LR3, summed over the tables that touch its role with the gauge fix's signs.
No test-fold outcome is read (scripts.q1_4.logistic.load).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check, finish
from scripts.q1_4 import evaluate as ev
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import pass_bench, pooled, tune
from src import dataset, logistic
from src.evaluation import calibration, mean, sigmoid
from src.logistic import GROUPS, MODELS, ROLES, Layout, Problem

FILES = ("scripts/q1_4/diagnostics.py", "scripts/q1_4/tune.py", "scripts/q1_4/evaluate.py", "src/logistic.py",
         "scripts/q1_4/pooled.py", "scripts/q1_3/counting.py")
EARLY = ("LR1_S+0_early", "LR1_S-1_early", "LR2_S+0_A+2_early", "LR2E_S+0_L-2_X-2_early", "LR3shared_lam+6_early")
HALF_SEED = 20261219


def equality(s: tune.Setup) -> tuple[dict, list]:
    old = pass_bench.unblocked()
    tr, va = s.data.train, s.data.validation
    v = np.random.default_rng(7).normal(0.0, 1.0, s.layout.size)
    out, hard = {}, []
    cc_old = old.column_counts(old.Layout(*s.layout), tr.champ, tr.patch, s.threads)
    out["column_counts"] = bool(np.array_equal(cc_old, s.column_counts))
    for name, blocks in MODELS.items():
        theta = q14.warm_start(s.layout, blocks, s.counts, q14.EB_PRIOR)
        pr = tune.problem(s, name, {c: 0 for c in tune.CLASSES[name]})
        po = pr._replace(layout=old.Layout(*s.layout))
        f0, g0 = old.loss_grad(po, theta, s.threads)
        f1, g1 = logistic.loss_grad(pr, theta, s.threads)
        w0, w1 = old.curvature(po, theta, s.threads), logistic.curvature(pr, theta, s.threads)
        off = s.counts.alpha[va.platform]
        z0 = old.logits(old.Layout(*s.layout), blocks, theta, va.champ, va.patch, off, s.threads)
        z1 = logistic.logits(s.layout, blocks, theta, va.champ, va.patch, off, s.threads)
        out[name] = {"loss_grad": f0 == f1 and bool(np.array_equal(g0, g1)), "curvature": bool(np.array_equal(w0, w1)),
                     "hess_vec": bool(np.array_equal(old.hess_vec(po, w1, v, s.threads), logistic.hess_vec(pr, w1, v, s.threads))),
                     "logits_validation": bool(np.array_equal(z0, z1))}
        hard.append(check(f"{name}: every pass of the blocked module gives checkpoint A's bits", out[name],
                          "all true", ok=all(out[name].values())))
    hard.append(check("column_counts give checkpoint A's bits", out["column_counts"], True))
    return out, hard


def early_stop(s: tune.Setup, store: tune.Store) -> list[dict]:
    out = []
    for k in EARLY:
        r = store.record(k)
        if r is None:
            continue
        theta, t = tune.fit(s, r["model"], r["exps"], store.theta(k), None, k)
        out.append({"key": k, "start": r["start"], "early_passes": r["passes"], "early_validation": r["validation"],
                    "tight_validation": t["validation"], "validation_error": abs(r["validation"] - t["validation"]),
                    "f_gap_per_game": (r["f"] - t["f"]) / len(s.data.train.y), "more_passes": t["passes"]})
    return out


def isolation(s: tune.Setup, cz: dict, cmodels: dict, store: tune.Store, keys: dict) -> tuple[dict, list]:
    va = s.data.validation
    prior = cmodels[q14.POOLED].prior
    t2 = pooled.tau2(s.counts, prior)
    pen = logistic.penalty_vector(s.layout, prior / 4, 1 / (16 * t2))
    tr = s.data.train
    pr = Problem(s.layout, MODELS["LR3"], tr.champ, tr.patch, s.counts.alpha[tr.platform], tr.y, pen)
    rec = q14.Recorder(pr, s.threads)
    theta, info = q14.lbfgs(rec, q14.warm_start(s.layout, MODELS["LR3"], s.counts, prior), s.column_counts / 4 + pen)
    run = rec.close(theta)
    base = s.counts.alpha[va.platform]
    z = logistic.logits(s.layout, MODELS["LR3"], theta, va.champ, va.patch, base, s.threads)
    v0 = float(nll(z, va.y).mean())
    rec2 = q14.Recorder(pr, s.threads)
    theta2, info2 = q14.lbfgs(rec2, theta, s.column_counts / 4 + pen, options=tune.RESTART_OPTIONS)
    z2 = logistic.logits(s.layout, MODELS["LR3"], theta2, va.champ, va.patch, base, s.threads)
    moved = abs(float(nll(z2, va.y).mean()) - v0)
    loss = {"LR3iso": nll(z, va.y), q14.POOLED: nll(cz[q14.POOLED], va.y), q14.SP: nll(cz[q14.SP], va.y),
            "LR3": nll(tune.validation_logits(s, "LR3", store.theta(keys["LR3"])), va.y),
            "LR3_eb": nll(tune.validation_logits(s, "LR3", store.theta(keys["LR3_eb"])), va.y)}
    h = z - base
    sl = counting.calibrate(h, base, va.y)
    loss["LR3iso_slope"] = nll(base + sl * h, va.y)
    pairs = {"LR3iso - pooled": ("LR3iso", q14.POOLED), "LR3iso_slope - pooled": ("LR3iso_slope", q14.POOLED),
             "LR3 - LR3iso": ("LR3", "LR3iso"), "LR3_eb - LR3iso": ("LR3_eb", "LR3iso"), "pooled - count_pairs": (q14.POOLED, q14.SP)}
    _, b = calibration(sigmoid(z), va.y)
    out = {"prior": prior, "strength_lambda": prior / 4, "tau2_pooled": t2.tolist(), "fit": {**info, "passes": run["passes"],
           "seconds": run["seconds"], "f_per_game": run["trace"][-1]["f"] / len(tr.y)}, "validation_log_loss": v0,
           "restart_validation_change": moved, "slope_fitted": sl, "calibration_slope": est(b, s.data.player),
           "delta": est(mean(nll(base, va.y) - loss["LR3iso"]), s.data.player),
           "paired": {k: est(mean(loss[bb] - loss[a]), s.data.player) for k, (a, bb) in pairs.items()}}
    hard = [check("isolation fit not ended by the pass cap", int(info["status"]), "not 1", ok=int(info["status"]) != 1),
            check("isolation fit restart moved validation less than 1e-9", moved, "below 1e-9", ok=moved < 1e-9)]
    return out, hard


def selection(s: tune.Setup, store: tune.Store, tuning: dict) -> dict:
    """Each LR model's configurations selected on one random half of the validation games and scored on
    the other, both ways. Optimism is the out-of-half loss of the configuration chosen elsewhere minus the
    in-half loss of the half's own best, averaged over the two halves."""
    va = s.data.validation
    half = np.random.default_rng(HALF_SEED).random(len(va.y)) < 0.5
    out = {}
    for m, runs in tuning["fits"].items():
        sums = []
        for x in runs:
            k = ev.saved_key(store, m, x["exps"])
            loss = nll(tune.validation_logits(s, m, store.theta(k)), va.y)
            sums.append((x["exps"], float(loss[half].mean()), float(loss[~half].mean()), float(loss.mean())))
        best_a = min(sums, key=lambda t: t[1])
        best_b = min(sums, key=lambda t: t[2])
        best = min(sums, key=lambda t: t[3])
        optimism = 0.5 * ((best_a[2] - best_b[2]) + (best_b[1] - best_a[1]))
        out[m] = {"configurations": len(sums), "selected_full": best[0], "selected_half_a": best_a[0],
                  "selected_half_b": best_b[0], "optimism": optimism}
    return out


def rows(s: tune.Setup, store: tune.Store, keys: dict, names: list[str]) -> dict:
    """For each champion with at least 2,000 games in a role: the pick-weighted and the unweighted means of
    its rows and columns in raw LR3, summed over the tables that touch the role with the strength signs of
    the gauge fix, against the strength the fix actually moved."""
    P, K = s.layout
    raw = store.theta(keys["LR3"])
    fixed = logistic.gauge_fix(s.layout, raw, s.column_counts)
    w = s.column_counts[:s.layout.strength_size].reshape(P, ROLES, K)

    def patch_avg(th):
        S = th[:s.layout.strength_size].reshape(P, ROLES, K)
        S = S - (w * S).sum(-1, keepdims=True) / np.maximum(w.sum(-1, keepdims=True), 1)
        return (w * S).sum(0) / np.maximum(w.sum(0), 1)

    moved = patch_avg(fixed) - patch_avg(raw)
    weighted, unweighted = np.zeros((ROLES, K)), np.zeros((ROLES, K))
    for g, (a, b, enemy) in enumerate(GROUPS):
        T = raw[s.layout.group_slice(g)].reshape(K, K)
        n = s.column_counts[s.layout.group_slice(g)].reshape(K, K)
        if a == b:
            up = np.triu(np.ones((K, K), bool), 1)
            A = np.where(up, T, 0.0) - np.where(up, T, 0.0).T
            N = np.where(up, n, 0.0) + np.where(up, n, 0.0).T
            weighted[a] += (N * A).sum(1) / np.maximum(N.sum(1), 1)
            unweighted[a] += A.sum(1) / K
            continue
        weighted[a] += (n * T).sum(1) / np.maximum(n.sum(1), 1)
        unweighted[a] += T.sum(1) / K
        sign = -1.0 if enemy else 1.0
        weighted[b] += sign * (n * T).sum(0) / np.maximum(n.sum(0), 1)
        unweighted[b] += sign * T.sum(0) / K
    nn = w.sum(0)
    ok = nn >= ev.MIN_GAMES["strength"]
    rms = lambda x: float(np.sqrt((nn[ok] * x[ok] ** 2).sum() / nn[ok].sum()))
    return {"champions": int(ok.sum()), "rms_moved": rms(moved), "rms_weighted_row_means": rms(weighted),
            "rms_unweighted_row_means": rms(unweighted), "rms_fixed_strength": rms(patch_avg(fixed)),
            "corr_moved_weighted": ev.weighted_corr(moved[ok], weighted[ok], nn[ok]),
            "corr_moved_unweighted": ev.weighted_corr(moved[ok], unweighted[ok], nn[ok]),
            "example": [{"role": ev.ROLE_NAMES[r], "champion": names[c], "moved": float(moved[r, c]),
                         "weighted": float(weighted[r, c]), "unweighted": float(unweighted[r, c])}
                        for r, c in ((4, names.index("Braum")), (3, names.index("Lucian")), (4, names.index("Nami")))]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    args = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first")
    t0 = time.time()
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
    s = tune.setup(data, reference, args.threads)
    names = [c[1] for c in dataset.codes(args.root)["champion"]]
    store = tune.Store(args.out / "fits")
    tuning = json.loads((args.out / "tuning.json").read_text(encoding="utf-8"))
    full = json.loads((args.out / "full_run.json").read_text(encoding="utf-8"))
    keys = ev.selected_keys(store, tuning, full)
    cz, cmodels = ev.counting_logits(s)
    r = {"hard": list(s.hard), "sources": data.sources}
    q14.mark(t0, "set up")
    r["equality"], h = equality(s)
    r["hard"] += h
    q14.mark(t0, "equality")
    r["rows"] = rows(s, store, keys, names)
    r["selection"] = selection(s, store, tuning)
    q14.mark(t0, "rows and selection")
    r["early_stop"] = early_stop(s, store)
    q14.mark(t0, "early stop")
    r["isolation"], h = isolation(s, cz, cmodels, store, keys)
    r["hard"] += h
    q14.mark(t0, "isolation")
    finish(r, t0, FILES)
    r["run"]["seconds_with_load"] = round(time.time() - t0, 1)
    q14.write(r, args.out / "diagnostics.json")
    failed = [x["check"] for x in r["hard"] if not x["ok"]]
    print(f"wrote {args.out / 'diagnostics.json'}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
