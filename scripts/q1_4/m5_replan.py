"""The measurements and arithmetic behind the product-driven replan (docs/research/Q1.4_M5T.md, docs/ENGINE_ARCHITECTURE.md).
It fits nothing, writes nothing to a fit store and never reads a test-fold outcome (scripts.q1_4.logistic.load).

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.m5_replan --part attribution|floor|convex|gates|gauge|engine|eta [--root data/arrays] [--out outputs/q1_4]

    attribution  Where M5.2F's 500k validation gain over LR3 comes from: the pilot's stored fits, gauge-fixed, with one
                 model's tables put into the other for a set of role-pair groups, scored on the validation fold.
    floor        How many groups' tau^2 sits at counting.TAU_FLOOR by training size, for the per-patch estimator behind
                 LR3's and M5.1's penalties and for the pooled one behind mu^EB, in the two half folds too, and the full-fold
                 ratio of the two.
    convex       The convex hybrid's objective and gradient at the pilot's selected M5.2F solution, at the same gamma,
                 mu and strength penalty: one pass over the pilot's games.
    gates        The selected full-scale LR3 against M5T's model gates on validation: calibration slope after the cross-fitted
                 slope, reliability in equal-count bins, and the slope in the quartile of games with the thinnest pairs.
    gauge        What an open slot adds on average to LR3's log-odds in the pick-weighted gauge, given one visible pick: its
                 strength over the champions actually met, and its pair term over those and over the role's pick rates.
    engine       On the selected full-scale LR3: the time to score every champion for a slot, incrementally and by full
                 rescoring, and a 1,000-sample completion; and the size of the best plausible alternative's predicted
                 advantage next to its standard error.
    eta          Cost of execution plans A, B and C from the pilot's pass counts and the measured seconds per pass.

Writes outputs/q1_4/m5/replan/<part>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from scripts.p0.build import peak_memory_mb
from scripts.q1_3 import counting
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_eval, pooled, svd, tune
from scripts.q1_4.evaluate import group_name
from src import dataset, logistic, lowrank, splits
from src.evaluation import calibration, estimate, log_loss, mean, reliability, sigmoid
from src.logistic import GROUPS, TERMS, Layout
from src.splits import SUBSAMPLE_KEYS

PILOT_GAMES = 500_000
SIZES = (100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000)
EB_PRIOR = q14.EB_PRIOR
FLOOR_LAMBDA = 1 / (16 * counting.TAU_FLOOR)
PLAUSIBLE_GAMES = 10_000
DRAFTS, TIMED_RUNS, SAMPLES = 20_000, 200, 1_000


def load(args) -> q14.Data:
    data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    bad = [h for h in data.hard if not h["ok"]]
    if bad:
        raise SystemExit(f"load checks failed: {bad}")
    return data


def subset(data: q14.Data, n: int) -> tuple[q14.Fold, np.ndarray]:
    mask = splits.subsample(data.rowid, np.ones(len(data.train.y), bool), n, SUBSAMPLE_KEYS[0])
    return q14.Fold(*(a[mask] for a in data.train)), data.rowid[mask]


def pilot(args) -> dict:
    return json.loads((args.out / "m5/d/d1_pilot_500k.json").read_text(encoding="utf-8"))["stages"]["pilot"]


def stored(folder: Path, key: str) -> tuple[np.ndarray, dict]:
    return np.load(folder / f"{key}.npy"), json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))


def spec_of(layout: Layout, seen: np.ndarray, record: dict) -> lowrank.Spec:
    s = record["spec"]
    return lowrank.make_spec(layout, s["form"], s["k"], seen, s["strength_lambda"], s["gamma"], s["mu"])


def lambdas(counts: counting.Counts) -> tuple[np.ndarray, np.ndarray]:
    """Each group's empirical-Bayes ridge from the per-patch and from the pooled tau^2."""
    return (1 / (16 * np.asarray(counting.tau2(counts, EB_PRIOR))), 1 / (16 * np.asarray(pooled.tau2(counts, EB_PRIOR))))


def attribution(args) -> dict:
    data, p = load(args), pilot(args)
    fold, rowid = subset(data, PILOT_GAMES)
    if m5.games_sha(rowid) != p["games_sha"]:
        raise SystemExit("the pilot's games did not reproduce")
    layout, va = Layout(*data.shape[:2]), data.validation
    counts = counting.count(*fold, data.shape)
    cc = logistic.column_counts(layout, fold.champ, fold.patch, args.threads)
    seen = m5.sp.role_counts(layout, cc) > 0
    fits = args.out / "m5/d/fits"
    keys = {"M5.1": p["m51_seeds"]["selected_fit"]["key"], "M5.2F": p["hf"]["selected_fit"]["key"]}
    theta = {"LR3": np.load(Path(p["lr3"]["store"].replace("\\", "/")) / f"{p['lr3']['key']}.npy")}
    ranks = None
    for name, key in keys.items():
        phi, r = stored(fits / "pilot", key)
        theta[name] = lowrank.theta(spec_of(layout, seen, r), phi)
        if name == "M5.2F":
            ranks, mu = np.asarray(r["diagnostics"]["ranks"]), np.asarray(r["spec"]["mu"])
    offset = counts.alpha[va.platform]

    def loss(t: np.ndarray) -> np.ndarray:
        return log_loss(sigmoid(logistic.logits(layout, logistic.MODELS["LR3"], t, va.champ, va.patch, offset, args.threads)), va.y)

    base = {k: loss(t) for k, t in theta.items()}
    anchor = {"LR3": p["lr3"]["validation"], "M5.1": p["m51_seeds"]["selected_fit"]["validation"], "M5.2F": p["hf"]["selected_fit"]["validation"]}
    for k, v in anchor.items():
        if abs(base[k].mean() - v) > 1e-12:
            raise SystemExit(f"{k}'s rescored validation loss {base[k].mean()} is not its record {v}")
    fixed = {k: logistic.gauge_fix(layout, t, cc) for k, t in theta.items()}

    def swap(into: str, source: str, groups) -> np.ndarray:
        t = fixed[into].copy()
        for g in groups:
            t[layout.group_slice(g)] = fixed[source][layout.group_slice(g)]
        return t

    lam, _ = lambdas(counts)
    floor = np.isclose(lam, FLOOR_LAMBDA)
    empty = ranks == 0
    G = lambda mask: np.flatnonzero(mask).tolist()  # noqa: E731
    cases = {"M5.2F - LR3": ("LR3", theta["M5.2F"]), "M5.2F - M5.1": ("M5.1", theta["M5.2F"]),
             "LR3 with M5.2F's tables where LR3's penalty is at the floor - LR3": ("LR3", swap("LR3", "M5.2F", G(floor))),
             "LR3 with M5.2F's tables in the other groups - LR3": ("LR3", swap("LR3", "M5.2F", G(~floor))),
             "LR3 with M5.2F's tables where M5.2F's L is zero - LR3": ("LR3", swap("LR3", "M5.2F", G(empty))),
             "LR3 with M5.2F's tables where M5.2F's L is not zero - LR3": ("LR3", swap("LR3", "M5.2F", G(~empty))),
             "M5.1 with M5.2F's tables where M5.1's penalty is at the floor - M5.1": ("M5.1", swap("M5.1", "M5.2F", G(floor)))}
    out = {}
    for name, (ref, t) in cases.items():
        e = estimate(mean(base[ref] - loss(t)), data.player)
        out[name] = {"value": e.value, "se": e.se, "low": e.value - 1.96 * e.se, "high": e.value + 1.96 * e.se}
        print(f"{1e3 * e.value:+.3f} [{1e3 * out[name]['low']:+.3f}, {1e3 * out[name]['high']:+.3f}]  {name}")
    groups = [{"group": group_name(g), "lr3_ridge": lam[g] * 2.0 ** p["lr3"]["exps"][m5.BLOCK_CLASS[logistic.GROUP_BLOCK[g]]],
               "m52f_mu": mu[g], "at_floor": bool(floor[g]), "m52f_rank": int(ranks[g])} for g in range(len(GROUPS))]
    print(f"at the floor {int(floor.sum())}, zero L {int(empty.sum())}, zero L among the floored {int((floor & empty).sum())}")
    return {"differences": out, "groups": groups, "at_floor": int(floor.sum()), "zero_L": int(empty.sum()),
            "zero_L_at_floor": int((floor & empty).sum()), "validation": anchor}


def floor_by_size(args) -> dict:
    data = load(args)
    rows = []
    for n in (*SIZES, len(data.train.y)):
        fold = data.train if n == len(data.train.y) else subset(data, n)[0]
        a, b = lambdas(counting.count(*fold, data.shape))
        rows.append({"games": n, "per_patch_at_floor": int(np.isclose(a, FLOOR_LAMBDA).sum()),
                     "pooled_at_floor": int(np.isclose(b, FLOOR_LAMBDA).sum())})
        print(rows[-1])
    k_u = splits.unit(data.rowid, svd.HALF_KEYS[0])
    halves = {}
    for side, mask in (("A", k_u < 0.5), ("B", k_u >= 0.5)):
        h, _ = lambdas(counting.count(*q14.Fold(*(x[mask] for x in data.train)), data.shape))
        halves[side] = {"games": int(mask.sum()), "at_floor": [group_name(g) for g in np.flatnonzero(np.isclose(h, FLOOR_LAMBDA))]}
    print("half folds", halves)
    k = {c: 2.0 ** e for c, e in m5.SELECTED.items()}
    groups = [{"group": group_name(g), "lr3_ridge": a[g] * k[m5.BLOCK_CLASS[logistic.GROUP_BLOCK[g]]], "pooled_eb": b[g]} for g in range(len(GROUPS))]
    ratio = np.array([x["pooled_eb"] / x["lr3_ridge"] for x in groups])
    print(f"full fold, pooled EB ridge over LR3's selected ridge: median {np.median(ratio):.2f}, range {ratio.min():.2f} to {ratio.max():.2f}")
    return {"sizes": rows, "halves": halves, "full_fold": groups, "ratio": {"median": float(np.median(ratio)), "min": float(ratio.min()), "max": float(ratio.max())}}


def convex(args) -> dict:
    data, p = load(args), pilot(args)
    fold, rowid = subset(data, PILOT_GAMES)
    if m5.games_sha(rowid) != p["games_sha"]:
        raise SystemExit("the pilot's games did not reproduce")
    layout = Layout(*data.shape[:2])
    counts = counting.count(*fold, data.shape)
    cc = logistic.column_counts(layout, fold.champ, fold.patch, args.threads)
    seen = m5.sp.role_counts(layout, cc) > 0
    phi, r = stored(args.out / "m5/d/fits/pilot", p["hf"]["selected_fit"]["key"])
    spec_f = spec_of(layout, seen, r)
    spec_c = lowrank.make_spec(layout, "convex", 0, seen, spec_f.strength_lambda, spec_f.gamma, spec_f.mu)
    problem = lowrank.data_problem(spec_c, logistic.Problem(layout, logistic.MODELS["LR3"], fold.champ, fold.patch, counts.alpha[fold.platform],
                                                            fold.y, np.zeros(layout.size)))
    beta = lowrank.theta(spec_f, phi)
    f, g = lowrank.objective(spec_c, lowrank.cpu_pass(problem, args.threads), beta)
    d = lowrank.diagonal(spec_c, cc, beta)
    decrement = float(0.5 * np.sum(g * g / d))
    out = {"f_factorized_record": r["f"], "f_convex_at_its_solution": f, "relative_difference": abs(f - r["f"]) / r["f"],
           "gradient_norm": float(np.linalg.norm(g)), "scaled_gradient_decrement_per_game": decrement / PILOT_GAMES,
           "ranks_convex": lowrank.ranks(spec_c, beta).tolist(), "ranks_factorized": r["diagnostics"]["ranks"]}
    print(json.dumps(out, indent=1))
    return out


def selected_lr3(args, data: q14.Data) -> tuple[Layout, np.ndarray, np.ndarray, dict]:
    layout = Layout(*data.shape[:2])
    tuning = json.loads((args.out / "tuning.json").read_text(encoding="utf-8"))
    theta = np.load(args.out / "fits" / f"{tuning['finals']['LR3']['key']}.npy")
    return layout, theta, logistic.column_counts(layout, data.train.champ, data.train.patch, args.threads), tuning


def gates(args) -> dict:
    data = load(args)
    layout, theta, cc, tuning = selected_lr3(args, data)
    va = data.validation
    offset = counting.count(*data.train, data.shape).alpha[va.platform]
    raw = logistic.logits(layout, logistic.MODELS["LR3"], theta, va.champ, va.patch, offset, args.threads)
    z, slopes = m5_eval.calibrated(raw, offset, va.y)
    q = sigmoid(z)
    bins = reliability(q, va.y, 20)
    gap = [100 * (b["win_rate"] - b["mean_q"]) for b in bins]
    outside = [i for i, b in enumerate(bins) if b["wilson"][0] > b["mean_q"] + 0.01 or b["wilson"][1] < b["mean_q"] - 0.01]
    setup = m5.Setup(tune.Setup(data, layout, None, {}, cc, [], args.threads), None, None, "", {})
    med, _ = m5_eval.pair_counts(setup, va.champ, va.patch)
    thin = med <= np.quantile(med, 0.25)

    def slope(mask) -> dict:
        intercept, b = calibration(q[mask], va.y[mask])
        e = estimate(b, data.player[mask])
        return {"slope": e.value, "low": e.value - 1.96 * e.se, "high": e.value + 1.96 * e.se, "intercept": intercept.value}

    out = {"model": tuning["finals"]["LR3"]["key"], "fitted_slopes": slopes, "all": slope(np.ones(len(z), bool)), "thin_quartile": slope(thin),
           "games_per_bin": bins[0]["games"], "largest_gap_points": max(gap, key=abs), "bins_outside_one_point": outside}
    print(json.dumps(out, indent=1))
    return out


def gauge(args) -> dict:
    data = load(args)
    layout, theta, cc, _ = selected_lr3(args, data)
    K, tr = layout.champions, data.train
    fixed = logistic.gauge_fix(layout, theta, cc)
    S, T = fixed[:layout.strength_size].reshape(layout.patches, 5, K), full_tables(layout, fixed)
    N = cc[layout.strength_size:].reshape(len(GROUPS), K, K).copy()
    picks = m5.sp.role_counts(layout, cc).astype(np.float64)
    freq = picks / picks.sum(1, keepdims=True)
    rows = {}
    for g, (a, b, enemy) in enumerate(GROUPS):
        n = N[g]
        if a == b:
            n = np.triu(n, 1) + np.triu(n, 1).T
        ways = [(a, b, T[g], n)] + ([] if a == b else [(b, a, T[g].T, n.T)])
        for x, y, table, count in ways:
            total, games = np.zeros(K), np.zeros(K)
            for side in (0, 5):
                c, other = tr.champ[:, side + x], (5 - side if enemy else side) + y
                total += np.bincount(c, S[tr.patch, y, tr.champ[:, other]], K)
                games += np.bincount(c, minlength=K)
            big = games >= PLAUSIBLE_GAMES
            values = {"strength_met": total[big] / games[big], "pair_met": ((count * table).sum(1)[big] / np.maximum(count.sum(1)[big], 1)),
                      "pair_by_pick_rate": (table @ freq[y])[big]}
            w = games[big] / games[big].sum()
            rows[f"{group_name(g)}, given {'top jungle mid adc support'.split()[x]}"] = {
                k: {"rms": float(np.sqrt(w @ (v * v))), "largest": float(np.abs(v).max())} for k, v in values.items()}
    out = {"views": rows, "summary": {k: {"rms_max": max(r[k]["rms"] for r in rows.values()), "largest": max(r[k]["largest"] for r in rows.values()),
                                          "where": max(rows, key=lambda name: rows[name][k]["largest"])} for k in ("strength_met", "pair_met", "pair_by_pick_rate")}}
    print(json.dumps(out["summary"], indent=1))
    return out


def full_tables(layout: Layout, theta: np.ndarray) -> np.ndarray:
    """(25, K, K) tables read as [first slot's champion, second slot's], lanes as full antisymmetric matrices."""
    T = theta[layout.strength_size:].reshape(len(GROUPS), layout.champions, layout.champions).copy()
    for g, (a, b, _) in enumerate(GROUPS):
        if a == b:
            U = np.triu(T[g], 1)
            T[g] = U - U.T
    return T


PARTNERS = [[(j, g, 1.0 if i < 5 else -1.0, False) if i == s else (i, g, 1.0 if i < 5 else -1.0, True) for i, j, g in TERMS if s in (i, j)]
            for s in range(10)]


def slot_scores(S: np.ndarray, T: np.ndarray, patch: int, visible: dict, slot: int) -> np.ndarray:
    """What each champion in slot adds to the draft's log-odds for blue, given the visible picks {slot: champion}."""
    out = (1.0 if slot < 5 else -1.0) * S[patch, slot % 5]
    for other, g, sign, second in PARTNERS[slot]:
        if other in visible:
            out = out + sign * (T[g, visible[other]] if second else T[g, :, visible[other]])
    return out


def spread(seconds: list) -> dict:
    ms = 1e3 * np.asarray(seconds)
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.quantile(ms, 0.95)), "min_ms": float(ms.min()), "runs": len(ms)}


def engine(args) -> dict:
    data = load(args)
    layout, theta, cc, tuning = selected_lr3(args, data)
    va = data.validation
    lam = logistic.penalty_vector(layout, tuning["penalties"]["strength_lambda"], np.asarray(tuning["penalties"]["group_lambda"]) / 2)
    var = 1 / (cc / 4 + lam)
    K = layout.champions
    S, T = theta[:layout.strength_size].reshape(layout.patches, 5, K), full_tables(layout, theta)
    VS = var[:layout.strength_size].reshape(layout.patches, 5, K)
    VT = var[layout.strength_size:].reshape(len(GROUPS), K, K).copy()
    for g, (a, b, _) in enumerate(GROUPS):
        if a == b:
            VT[g] = np.triu(VT[g], 1) + np.triu(VT[g], 1).T
    role_games = m5.sp.role_counts(layout, cc)
    rng = np.random.default_rng(0)
    rows = rng.choice(len(va.y), DRAFTS, replace=False)
    blocks = logistic.MODELS["LR3"]

    def full(champ: np.ndarray, patch: np.ndarray) -> np.ndarray:
        return logistic.logits(layout, blocks, theta, champ, patch, np.zeros(len(patch)), 1)

    # Correctness: the incremental score of every candidate against a full rescoring of the ten picks.
    worst = 0.0
    for row in rows[:200]:
        c, pt, slot = va.champ[row].astype(int), int(va.patch[row]), int(rng.integers(10))
        others = {j: c[j] for j in range(10) if j != slot}
        boards = np.repeat(c[None], K, 0)
        boards[:, slot] = np.arange(K)
        ok = ~np.isin(np.arange(K), list(others.values()))
        whole = full(boards.astype(np.uint8), np.full(K, pt, np.uint8))
        part = slot_scores(S, T, pt, others, slot)
        d = (whole - part)[ok]
        worst = max(worst, float(np.ptp(d)))
    timings = {"incremental": [], "full_rescoring": [], "completion_samples": []}
    freq = role_games / role_games.sum(1, keepdims=True)
    for row in rows[:TIMED_RUNS]:
        c, pt = va.champ[row].astype(int), int(va.patch[row])
        slot, visible = 7, {j: c[j] for j in (0, 1, 2, 5, 6)}
        others = {j: c[j] for j in range(10) if j != slot}
        t = time.perf_counter()
        a = slot_scores(S, T, pt, others, slot)
        timings["incremental"].append(time.perf_counter() - t)
        boards = np.repeat(c[None], K, 0).astype(np.uint8)
        boards[:, slot] = np.arange(K)
        t = time.perf_counter()
        b = full(boards, np.full(K, pt, np.uint8))
        timings["full_rescoring"].append(time.perf_counter() - t)
        open_slots = [j for j in range(10) if j not in visible and j != slot]
        t = time.perf_counter()
        total = slot_scores(S, T, pt, visible, slot)[None]
        drawn = {}
        for j in open_slots:
            drawn[j] = rng.choice(K, SAMPLES, p=freq[j % 5])
            total = total + slot_scores(S, T, pt, visible, j)[drawn[j]][:, None]
        for i, j, g in TERMS:
            sign = 1.0 if i < 5 else -1.0
            if i in drawn and j in drawn:
                total = total + sign * T[g][drawn[i], drawn[j]][:, None]
            elif i == slot and j in drawn:
                total = total + sign * T[g][:, drawn[j]].T
            elif j == slot and i in drawn:
                total = total + sign * T[g][drawn[i]]
        value = sigmoid(total).mean(0)
        timings["completion_samples"].append(time.perf_counter() - t)
        if not (np.isfinite(a).all() and np.isfinite(b).all() and value.shape == (K,)):
            raise SystemExit("a timed run produced a bad score")

    # Size of the advice against its uncertainty: the best plausible champion for one random slot, all else as played.
    gain, se, plausible_n = np.empty(DRAFTS), np.empty(DRAFTS), np.empty(DRAFTS)
    base = full(va.champ[rows], va.patch[rows])
    for k, row in enumerate(rows):
        c, pt, slot = va.champ[row].astype(int), int(va.patch[row]), int(rng.integers(10))
        others = {j: c[j] for j in range(10) if j != slot}
        s = slot_scores(S, T, pt, others, slot)
        v = VS[pt, slot % 5].copy()
        for other, g, _, second in PARTNERS[slot]:
            v += VT[g, others[other]] if second else VT[g, :, others[other]]
        plausible = role_games[slot % 5] >= PLAUSIBLE_GAMES
        plausible[list(others.values())] = False
        side = 1.0 if slot < 5 else -1.0
        best = int(np.argmax(np.where(plausible, side * s, -np.inf)))
        before, after = side * base[k], side * (base[k] + s[best] - s[c[slot]])
        gain[k] = sigmoid(np.array(after)) - sigmoid(np.array(before))
        se[k] = 0.25 * math.sqrt(v[best] + v[c[slot]]) if best != c[slot] else 0.0
        plausible_n[k] = plausible.sum()
    z = full(va.champ, va.patch)
    out = {"model": tuning["finals"]["LR3"]["key"], "incremental_error": worst, "timings": {k: spread(v) for k, v in timings.items()},
           "lookups_per_candidate": 10, "artifact_values": int(layout.size), "artifact_mb_float32": 4 * layout.size / 1e6,
           "plausible_rule": f"at least {PLAUSIBLE_GAMES} training games in the role", "plausible_median": float(np.median(plausible_n)),
           "best_minus_actual_pp": {q: float(100 * np.quantile(gain, x)) for q, x in (("q10", .1), ("median", .5), ("q90", .9))},
           "standard_error_pp_median": float(100 * np.median(se[se > 0])),
           "draft_logit_sd": float(z.std()), "drafts": DRAFTS}
    print(json.dumps(out, indent=1))
    return out


# Seconds per full-scale GPU pass: the data pass measured at full scale (C2.7), and each family's own maps measured in the
# pilot, which do not depend on the number of games.
DATA_PASS = 1.60
N_RATIO = 8_013_207 / PILOT_GAMES
# Passes grow with the games. Factor forms: M5.1 at kappa_F = 8 took 147 passes at 500k (pilot) and 251 x 422/406 at 1M (C21.7,
# C2.6), and at kappa_F = 1 422 at 1M and 1,652 at 8.0M (C2.8). Convex forms: H-C took 117 at 500k (pilot) and 123 at 1M (C2.4),
# and from 1M to 8.0M LR3 grew by 533/188 (Q1.4 B2) and M5.1 by 1,652/422; the first is optimistic, the second realistic.
FACTOR_GROWTH = 251 * 422 / 406 / 147 * 1652 / 422
CONVEX_TIGHT = {"optimistic": 123 * 533 / 188, "realistic": 123 * 1652 / 422, "pessimistic": 1.7 * 123 * 1652 / 422}
SLOWER = {"optimistic": 0.8, "realistic": 1.0, "pessimistic": 1.7}
EARLY = {"convex": {"optimistic": 0.41, "realistic": 0.61, "pessimistic": 1.0}, "factorized": {"optimistic": 0.29, "realistic": 0.40, "pessimistic": 1.0}}
FIXED = {"gates": {"optimistic": 0.2, "realistic": 0.3, "pessimistic": 0.6}, "evaluation": {"optimistic": 0.2, "realistic": 0.4, "pessimistic": 1.0},
         "export": {"optimistic": 0.02, "realistic": 0.05, "pessimistic": 0.1}, "checks": {"optimistic": 0.2, "realistic": 0.4, "pessimistic": 0.8}}
PASS_CAP = 3_000


def eta(args) -> dict:
    p = pilot(args)
    rec = lambda fits: [(f["passes"], f["key"]) for f in fits]  # noqa: E731
    maps = {}
    for family, fit in (("M5.1", p["m51_seeds"]["selected_fit"]), ("H-C", p["hc_path"]["final"]), ("M5.2F", p["hf"]["selected_fit"])):
        maps[family] = fit["seconds_per_pass"] - fit["data_pass_seconds_per_pass"]
    per = {k: DATA_PASS + v for k, v in maps.items()}
    m51_half = p["m51_select"]["fits"]
    tight_m51 = next(x for x, k in rec(m51_half) if k == "M51_k16_F+2_S+0_spectral_tight")
    tight_hf = p["hf"]["fits"][0]["passes"]
    random_hf = max(r["passes"] for k, r in p["hf"]["seeds"]["runs"].items() if k.startswith("random"))
    out = {"seconds_per_pass": per, "factor_growth": FACTOR_GROWTH, "convex_tight_passes": CONVEX_TIGHT, "plans": {}, "milestones": {}}
    for sc in SLOWER:
        factor = lambda passes, family, share=1.0: share * min(passes * FACTOR_GROWTH * SLOWER[sc], PASS_CAP) * per[family] / 3600  # noqa: E731
        hc = CONVEX_TIGHT[sc] * per["H-C"] / 3600
        hc_early = hc * EARLY["convex"][sc]
        hf, hf_early = factor(tight_hf, "M5.2F"), factor(tight_hf, "M5.2F") * EARLY["factorized"][sc]
        half = lambda hours, family: hours * (DATA_PASS / 2 + maps[family]) / per[family]  # noqa: E731
        halves = 2 * half(factor(tight_m51, "M5.1"), "M5.1")
        fx = {k: v[sc] for k, v in FIXED.items()}
        final = hc - hc_early if hc_early < hc else 0.0
        A = {"gates": fx["gates"], "half-fold M5.1 (2)": halves, "hybrid tuning (5)": hc + 4 * hc_early, "final tight fit": final,
             "checks and loading": fx["checks"] / 2, "evaluation": fx["evaluation"], "export": fx["export"]}
        extra = {"optimistic": 0, "realistic": 2, "pessimistic": 4}[sc]
        B = {"gates": fx["gates"], "half-fold M5.1 (2)": halves, "first hybrid fit, tight": hc,
             f"hybrid tuning ({8 + extra} more)": (8 + extra) * hc_early, "tight refits of close decisions (2)": 2 * final, "final tight fit": final,
             "L = 0 control (3)": hc + 2 * hc_early, "half-fold hybrids (2)": 2 * half(hc, "H-C"), "checks and loading": fx["checks"],
             "evaluation": fx["evaluation"], "export": fx["export"], "factorized cross-check, random start": factor(random_hf, "M5.2F")}
        B_factor = {**B, "first hybrid fit, tight": hf, f"hybrid tuning ({8 + extra} more)": (8 + extra) * hf_early,
                    "tight refits of close decisions (2)": 2 * (hf - hf_early), "final tight fit": hf - hf_early,
                    "half-fold hybrids (2)": 2 * half(hf, "M5.2F")}
        C = {"M5.1 sweep and selection (16)": sum(factor(x, "M5.1") for x, _ in rec(m51_half)),
             "M5.1 random starts (3)": sum(factor(r["passes"], "M5.1") for k, r in p["m51_seeds"]["runs"].items() if k != "spectral"),
             "half-fold M5.1 (2)": halves, "M5.2 path (14)": hc + 13 * hc_early + final,
             "M5.2F tuning (4)": hf + 3 * hf_early,
             "M5.2F random starts (3)": sum(factor(r["passes"], "M5.2F") for k, r in p["hf"]["seeds"]["runs"].items() if k != "from_m51"),
             "half-fold hybrids (4)": 2 * half(hc, "H-C") + 2 * half(hf, "M5.2F"), "checks and loading": fx["checks"],
             "evaluation and M5.3": 2 * fx["evaluation"]}
        out["plans"][sc] = {"A": A, "B": B, "B with the factorized solver": B_factor, "C": C, "optional M5.1 tail (3)":
                            {"M5.1 at kappa_F 2, 4 and 8": sum(factor(x, "M5.1") for x, k in rec(m51_half) if k in
                                                                 ("M51_k16_F+1_S+0_spectral_tight", "M51_k16_F+2_S+0_spectral_tight", "M51_k16_F+3_S+0_spectral_tight"))}}
        total, marks = 0.0, {}
        for name, h in B.items():
            total += h
            marks[name] = round(total, 2)
        out["milestones"][sc] = marks
        print(f"\n{sc}: " + ", ".join(f"{k} {sum(v.values()):.1f} h" for k, v in out["plans"][sc].items()))
        print("  plan B by step, with cumulative hours: " + "; ".join(f"{k} {B[k]:.2f} ({v})" for k, v in marks.items()))
    print("seconds per full-scale GPU pass", {k: round(v, 3) for k, v in per.items()}, "factor growth", round(FACTOR_GROWTH, 2),
          "convex tight passes", {k: round(v) for k, v in CONVEX_TIGHT.items()}, "M5.2F tight passes", round(tight_hf * FACTOR_GROWTH),
          "M5.1 tight passes", round(tight_m51 * FACTOR_GROWTH))
    return out


PARTS = {"attribution": attribution, "floor": floor_by_size, "convex": convex, "gates": gates, "gauge": gauge, "engine": engine, "eta": eta}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=tuple(PARTS), required=True)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first")
    t0 = time.time()
    r = PARTS[args.part](args)
    r["run"] = {"seconds": round(time.time() - t0, 1), "threads": args.threads, "memory": peak_memory_mb(),
                "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    path = args.out / "m5/replan" / f"{args.part}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1, default=tune._plain), encoding="utf-8")
    print(f"wrote {path} in {r['run']['seconds']} s, peak {r['run']['memory']}")


if __name__ == "__main__":
    main()
