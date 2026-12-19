"""The validation-fold evaluation and the coefficient analysis of stage 1.4's LR models
(docs/research/Q1.4.md §5.4 and §4.1).

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.evaluate [--threads 6] [--root data/arrays] [--out outputs/q1_4]

Reads the selected fits that scripts/q1_4/tune.py saved (tuning.json and outputs/q1_4/fits/), rescores
the counting models from the train fold exactly as --controls does, and writes validation.json and
coefficients.json. Every interval is the player-clustered 95% interval of src/evaluation.py. A paired
difference "A - B" is the mean of B's log loss minus A's over the same validation games, so a positive
value means A forecasts better. Nothing here reads a test-fold outcome (scripts.q1_4.logistic.load).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check, finish
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import pooled, tune
from src import dataset, logistic
from src.evaluation import accuracy, auc, brier, calibration, mean, sigmoid, spread, subset_mean, swap_violation
from src.logistic import GROUP_BLOCK, GROUPS, ROLES
from src.selection import ROLES as ROLE_NAMES

FILES = ("scripts/q1_4/evaluate.py", "scripts/q1_4/tune.py", "scripts/q1_4/logistic.py", "src/logistic.py",
         "scripts/q1_4/pooled.py", "scripts/q1_3/counting.py", "src/evaluation.py")
LR = ("LR1", "LR2", "LR2E", "LR3", "LR3shared")
COUNTING = (q14.S, q14.SP, q14.POOLED)
SLOPE_GAP = 0.02
GAUGE_TOLERANCE = 1e-9
PAIRED = {
    "LR1 - count_strength": ("LR1", q14.S),
    "pooled - count_pairs": (q14.POOLED, q14.SP),
    "LR3 - pooled": ("LR3", q14.POOLED),
    "LR3 - count_pairs": ("LR3", q14.SP),
    "LR3 - LR3shared": ("LR3", "LR3shared"),
    "LR2 - LR1": ("LR2", "LR1"),
    "LR2E - LR1": ("LR2E", "LR1"),
    "LR3 - LR2E": ("LR3", "LR2E"),
    "LR3 - LR2": ("LR3", "LR2"),
    "LR3 - LR1": ("LR3", "LR1"),
    "LR3_eb - pooled": ("LR3_eb", q14.POOLED),
    "LR3 - LR3_eb": ("LR3", "LR3_eb"),
    "LR1 - LR1_eb": ("LR1", "LR1_eb"),
    "LR2 - LR2_eb": ("LR2", "LR2_eb"),
    "LR2E - LR2E_eb": ("LR2E", "LR2E_eb"),
    "LR3 - LR3_unrefined": ("LR3", "LR3_unrefined"),
    "LR3shared - pooled": ("LR3shared", q14.POOLED),
    "count_pairs - count_strength": (q14.SP, q14.S),
    "LR1 - baseline": ("LR1", q14.BASELINE),
}
MIN_GAMES = {"strength": 2_000, "pair": 1_000, "popular_strength": 50_000, "well_supported_pair": 10_000}
EXAMPLE_ROW = 9_481
TOP = 10
BINS = (1, 10, 100, 1_000, 10_000, np.inf)


def counting_logits(s: tune.Setup, priors=q14.PRIORS) -> tuple[dict, dict]:
    """Validation log-odds of the three counting models, each tuned over priors with its slope as in
    --controls, and the fitted models."""
    va = s.data.validation
    models = {q14.S: counting.tune(s.counts, False, *va, priors)[0],
              q14.SP: counting.tune(s.counts, True, *va, priors)[0],
              q14.POOLED: pooled.tune(s.counts, *va, priors)[0]}
    logits = {f: q14.family_logit(f, m, va.champ, va.patch, va.platform) for f, m in models.items()}
    return logits, models


def metrics(z: np.ndarray, base: np.ndarray, y: np.ndarray, player: np.ndarray, patch: np.ndarray, patches: int) -> dict:
    loss = nll(z, y)
    q = sigmoid(z)
    a, b = calibration(q, y)
    sp = spread(q, y)
    gain = base - loss
    return {"validation_log_loss": float(loss.mean()), "delta": est(mean(gain), player),
            "calibration": {"intercept": est(a, player), "slope": est(b, player)},
            "favourite_at_least_60": sp["f_t"][0.60], "sigma_q": sp["sigma_q"], "brier": float(brier(q, y).mean()),
            "accuracy": accuracy(q, y), "auc": auc(q, y),
            "delta_by_patch": [est(subset_mean(gain, patch == p), player) for p in range(patches)]}


def saved_key(store: tune.Store, model: str, exps: dict) -> str | None:
    """The tight fit of a configuration if saved, else its early fit, else None."""
    return next((k for k in (tune.key(model, exps, "tight"), tune.key(model, exps, "early")) if store.record(k)), None)


def selected_keys(store: tune.Store, tuning: dict, full: dict) -> dict:
    """Store keys of every LR forecast the evaluation scores: the five final fits, each model at the
    empirical-Bayes penalties (kappa = 1) where that configuration was fitted, and LR3 before its
    per-class refinement."""
    keys = {m: tuning["finals"][m]["key"] for m in LR}
    keys["LR3_eb"] = full["fit"]["key"]
    keys["LR1_eb"] = saved_key(store, "LR1", {"S": 0})
    keys["LR2_eb"] = saved_key(store, "LR2", {"S": 0, "A": 0})
    keys["LR2E_eb"] = saved_key(store, "LR2E", {"S": 0, "L": 0, "X": 0})
    keys["LR3_unrefined"] = saved_key(store, "LR3", tuning["selected"]["LR3_before_refinement"])
    return {k: v for k, v in keys.items() if v is not None}


def model_of(name: str) -> str:
    return name.split("_")[0]


def evaluate(s: tune.Setup, store: tune.Store, tuning: dict, full: dict, cz: dict, cmodels: dict) -> dict:
    t0 = time.time()
    va = s.data.validation
    base = s.counts.alpha[va.platform]
    base_loss = nll(base, va.y)
    patches = s.data.shape[0]
    hard = list(s.hard)
    z, configs = {q14.BASELINE: base}, {}
    z.update(cz)
    keys = selected_keys(store, tuning, full)
    for name, k in keys.items():
        r = store.record(k)
        z[name] = tune.validation_logits(s, model_of(name), store.theta(k))
        configs[name] = {"key": k, "exps": r["exps"], "mode": r["mode"]}
        scored = float(nll(z[name], va.y).mean())
        hard.append(check(f"{name}: rescored validation loss equals the fit's record", abs(scored - r["validation"]),
                          "below 1e-12", ok=abs(scored - r["validation"]) < 1e-12))
    loss = {k: nll(v, va.y) for k, v in z.items()}
    out = {k: metrics(v, base_loss, va.y, s.data.player, va.patch, patches) for k, v in z.items() if k != q14.BASELINE}
    for name in LR:
        slope = out[name]["calibration"]["slope"]
        if slope["high"] < 1 - SLOPE_GAP or slope["low"] > 1 + SLOPE_GAP:
            h = z[name] - base
            sl = counting.calibrate(h, base, va.y)
            zs = base + sl * h
            out[f"{name}_slope"] = {**metrics(zs, base_loss, va.y, s.data.player, va.patch, patches), "slope_fitted": sl}
            loss[f"{name}_slope"] = nll(zs, va.y)

    paired = {label: est(mean(loss[b] - loss[a]), s.data.player) for label, (a, b) in PAIRED.items() if a in loss and b in loss}
    phi_a = 0.5 * ((loss["LR1"] - loss["LR2"]) + (loss["LR2E"] - loss["LR3"]))
    phi_e = 0.5 * ((loss["LR1"] - loss["LR2E"]) + (loss["LR2"] - loss["LR3"]))
    shapley = {"ally": est(mean(phi_a), s.data.player), "enemy": est(mean(phi_e), s.data.player),
               "sum_minus_LR3_gain_over_LR1": float(np.abs(phi_a + phi_e - (loss["LR1"] - loss["LR3"])).max())}

    idx = np.arange(min(q14.SWAP_GAMES, len(va.y)))
    swapped = np.roll(va.champ[idx], 5, axis=1)
    swap = {}
    for name in keys:
        m = model_of(name)
        th = store.theta(keys[name])
        zz = logistic.logits(s.layout, tune.blocks(m), th, va.champ[idx], va.patch[idx], base[idx], s.threads)
        zw = logistic.logits(s.layout, tune.blocks(m), th, swapped, va.patch[idx], base[idx], s.threads)
        swap[name] = swap_violation(zz, zw, base[idx])
    for f, m in cmodels.items():
        swap[f] = swap_violation(cz[f][idx], q14.family_logit(f, m, swapped, va.patch[idx], va.platform[idx]), base[idx])
    hard.append(check(f"swap antisymmetry on {len(idx):,} validation games, largest violation", swap,
                      f"below {q14.SWAP_TOLERANCE:g}", ok=all(v < q14.SWAP_TOLERANCE for v in swap.values())))
    val = {m: out[m]["validation_log_loss"] for m in ("LR1", "LR2", "LR2E", "LR3")}
    for big, small in (("LR3", "LR2"), ("LR3", "LR2E"), ("LR2", "LR1"), ("LR2E", "LR1")):
        hard.append(check(f"nested: {big} validation loss not above {small}'s", val[big] - val[small], "at most 0",
                          ok=val[big] <= val[small]))

    r = {"hard": hard, "sources": s.data.sources, "train_games": len(s.data.train.y), "validation_games": len(va.y),
         "baseline_log_loss": float(base_loss.mean()), "configs": configs,
         "counting": {f: {"prior": m.prior, "slope": m.slope} for f, m in cmodels.items()},
         "configurations_tried": {**tuning["configurations"], **{f: len(q14.PRIORS) for f in COUNTING}},
         "models": out, "paired": paired, "shapley": shapley, "swap_violation": swap, "slope_gap": SLOPE_GAP}
    finish(r, t0, FILES)
    return r


def components(n: np.ndarray, lane: bool) -> int:
    """Connected components among the champions seen in a table, with an edge for each seen cell. A
    gauge-fixed table is unique only up to one constant per component (checkpoint A, concern 2)."""
    K = len(n)
    x, y = np.nonzero(np.triu(n, 1) if lane else n)
    seen = np.unique(np.concatenate([x, y])) if lane else None
    if lane:
        g = coo_matrix((np.ones(len(x)), (x, y)), shape=(K, K))
        labels = connected_components(g, directed=False)[1]
        return len(np.unique(labels[seen])) if len(seen) else 0
    g = coo_matrix((np.ones(len(x)), (x, K + y)), shape=(2 * K, 2 * K))
    labels = connected_components(g, directed=False)[1]
    used = np.unique(np.concatenate([x, K + y]))
    return len(np.unique(labels[used])) if len(used) else 0


def weighted_corr(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    am, bm = (w * a).sum(), (w * b).sum()
    cov = (w * (a - am) * (b - bm)).sum()
    return float(cov / np.sqrt((w * (a - am) ** 2).sum() * (w * (b - bm) ** 2).sum()))


def count_pairs_tables(s: tune.Setup, prior: float, t2: np.ndarray) -> np.ndarray:
    """count_pairs' per-patch residual tables averaged over patches, weighted by each patch's games."""
    S = counting.strength(s.counts.strength_n, s.counts.strength_w, prior)
    out = np.zeros(s.counts.pair_n.shape[:1] + s.counts.pair_n.shape[2:])
    for g, (a, b, enemy) in enumerate(GROUPS):
        n = s.counts.pair_n[g]
        e = counting.expected(S[:, a, :, None], S[:, b, None, :], enemy)
        R = counting.residual(n, s.counts.pair_w[g], e, t2[g])
        out[g] = np.divide((n * R).sum(0), n.sum(0), out=np.zeros_like(out[g]), where=n.sum(0) > 0)
    return out


def group_name(g: int) -> str:
    a, b, enemy = GROUPS[g]
    if a == b:
        return f"{ROLE_NAMES[a]} lane"
    return f"{ROLE_NAMES[a]} vs enemy {ROLE_NAMES[b]}" if enemy else f"{ROLE_NAMES[a]} with {ROLE_NAMES[b]}"


def worked_example(s: tune.Setup, root: Path, raw: np.ndarray, fixed: np.ndarray, names: list[str], row: int = EXAMPLE_ROW) -> dict:
    """The brief's worked example (Q1.4 §3.4, P0 row 9,481) under the final LR3: each of its 55 terms'
    contribution to blue's log-odds, raw and gauge-fixed. Reads the row's draft, patch and server, never
    its outcome."""
    champ = np.asarray(dataset.load("champ", root)[row:row + 1])
    patch = np.asarray(dataset.load("patch", root)[row:row + 1])
    platform = int(dataset.load("platform", root)[row])
    cols, signs = logistic.encode(s.layout, champ, patch, logistic.BLOCKS)
    terms = [("strength", t, -1) for t in range(10)] + [("pair", i, j) for i, j, _ in logistic.TERMS]
    out = []
    for k, (kind, i, j) in enumerate(terms):
        g = logistic.TERM_GROUP[k]
        side = "blue" if logistic.TERM_I[k] < ROLES else "red"
        what = (f"{side} {ROLE_NAMES[i % ROLES]} {names[champ[0, i]]}" if kind == "strength" else
                f"{group_name(g)}: {side} {names[champ[0, i]]} / {names[champ[0, j]]}")
        out.append({"term": what, "block": "strength" if g < 0 else GROUP_BLOCK[g], "games": int(s.column_counts[cols[0, k]]),
                    "raw": float(signs[0, k] * raw[cols[0, k]]), "fixed": float(signs[0, k] * fixed[cols[0, k]])})
    alpha = float(s.counts.alpha[platform])
    return {"row": row, "champions": [names[c] for c in champ[0]], "alpha": alpha, "terms": out,
            "logit_raw": alpha + sum(t["raw"] for t in out), "logit_fixed": alpha + sum(t["fixed"] for t in out)}


def optimality(s: tune.Setup, theta: np.ndarray, lam: np.ndarray) -> dict:
    """§4.1's condition at the optimum, on raw coefficients: along the null direction that moves champion
    c's strength in role a into its row of table k, the penalty's derivative is zero, so
    lambda_S sum_p S[p, a, c] equals lambda_k times the row's unweighted sum (for a lane, row minus
    column; for a cross-role table's column side, minus the column sum). Residuals are relative to the
    largest |lambda_S sum_p S| over champions with at least MIN_GAMES['strength'] games in the role."""
    P, K = s.layout
    S = theta[:s.layout.strength_size].reshape(P, ROLES, K)
    lam_s = float(lam[0])
    n = s.column_counts[:s.layout.strength_size].reshape(P, ROLES, K).sum(0)
    lhs = lam_s * S.sum(0)
    out = {}
    for g, (a, b, enemy) in enumerate(GROUPS):
        T = theta[s.layout.group_slice(g)].reshape(K, K)
        lam_k = float(lam[s.layout.group_slice(g)][0])
        upper = np.triu(T, 1)
        sides = [(a, lam_k * (upper.sum(1) - upper.sum(0)))] if a == b else \
                [(a, lam_k * T.sum(1)), (b, (-1.0 if enemy else 1.0) * lam_k * T.sum(0))]
        worst = 0.0
        for role, rhs in sides:
            ok = n[role] >= MIN_GAMES["strength"]
            scale = np.abs(lhs[role, ok]).max()
            worst = max(worst, float(np.abs(lhs[role, ok] - rhs[ok]).max() / scale))
        out[group_name(g)] = worst
    return {"lambda_strength": lam_s, "largest_relative_residual": max(out.values()), "by_group": out}


def coefficients(s: tune.Setup, store: tune.Store, tuning: dict, full: dict, cmodels: dict, names: list[str],
                 root: Path | None = None) -> dict:
    """Gauge-fixed coefficients (§4.1): checks, strengths, the largest pair effects, shrinkage by cell
    size and agreement with the counting tables."""
    t0 = time.time()
    P, K = s.layout
    va = s.data.validation
    cc = s.column_counts
    keys = selected_keys(store, tuning, full)
    hard = list(s.hard)
    idx = np.arange(min(200_000, len(va.y)))
    base = s.counts.alpha[va.platform[idx]]
    fixed, raw, out = {}, {}, {"models": {}}
    for name in ("LR1", "LR2", "LR2E", "LR3", "LR3shared", "LR3_eb"):
        th = store.theta(keys[name])
        fx = logistic.gauge_fix(s.layout, th, cc)
        m = model_of(name)
        z0 = logistic.logits(s.layout, tune.blocks(m), th, va.champ[idx], va.patch[idx], base, s.threads)
        z1 = logistic.logits(s.layout, tune.blocks(m), fx, va.champ[idx], va.patch[idx], base, s.threads)
        diff = float(np.abs(z1 - z0).max())
        hard.append(check(f"{name}: gauge fix changes no validation logit, largest change on {len(idx):,} games", diff,
                          f"below {GAUGE_TOLERANCE:g}", ok=diff < GAUGE_TOLERANCE))
        Sr, Sf = th[:s.layout.strength_size].reshape(P, ROLES, K), fx[:s.layout.strength_size].reshape(P, ROLES, K)
        w = cc[:s.layout.strength_size].reshape(P, ROLES, K)
        Sr_c = Sr - (w * Sr).sum(-1, keepdims=True) / np.maximum(w.sum(-1, keepdims=True), 1)
        moved = float(np.sqrt((w * (Sf - Sr_c) ** 2).sum() / max((w * Sf ** 2).sum(), 1e-300)))
        out["models"][name] = {"key": keys[name], "max_logit_change": diff,
                               "strength_moved_by_gauge_fix": moved,
                               "table_sum_of_squares_raw": float(np.sum(th[s.layout.strength_size:] ** 2)),
                               "table_sum_of_squares_fixed": float(np.sum(fx[s.layout.strength_size:] ** 2))}
        fixed[name], raw[name] = fx, th

    n_tab = [cc[s.layout.group_slice(g)].reshape(K, K) for g in range(len(GROUPS))]
    out["components"] = {group_name(g): components(n_tab[g], GROUP_BLOCK[g] == "lane") for g in range(len(GROUPS))}

    def strengths(th):
        """Patch-averaged strengths, each (patch, role) first centred by pick weight, which removes the
        constant that raw strengths carry along the first null direction of §4.1."""
        S = th[:s.layout.strength_size].reshape(P, ROLES, K)
        w = cc[:s.layout.strength_size].reshape(P, ROLES, K)
        S = S - (w * S).sum(-1, keepdims=True) / np.maximum(w.sum(-1, keepdims=True), 1)
        return (w * S).sum(0) / np.maximum(w.sum(0), 1), w.sum(0)

    S3, n_s = strengths(fixed["LR3"])
    S1, _ = strengths(fixed["LR1"])
    S3raw, _ = strengths(raw["LR3"])
    cs = counting.strength(s.counts.strength_n, s.counts.strength_w, cmodels[q14.S].prior)
    ws = s.counts.strength_n
    cs = cs - (ws * cs).sum(-1, keepdims=True) / np.maximum(ws.sum(-1, keepdims=True), 1)
    Sc, _ = strengths(np.concatenate([cs.ravel(), np.zeros(s.layout.size - s.layout.strength_size)]))
    role_tables = {}
    for r in range(ROLES):
        ok = np.flatnonzero(n_s[r] >= MIN_GAMES["strength"])
        order = ok[np.argsort(-S3[r, ok])]
        row = lambda c: {"champion": names[c], "games": int(n_s[r, c]), "LR3": float(S3[r, c]), "LR3_raw": float(S3raw[r, c]),
                         "LR1": float(S1[r, c]), "count_strength": float(Sc[r, c])}
        popular = order[n_s[r, order] >= MIN_GAMES["popular_strength"]]
        role_tables[ROLE_NAMES[r]] = {"cells": int(len(ok)), "top": [row(c) for c in order[:TOP]],
                                      "bottom": [row(c) for c in order[::-1][:TOP]], "popular_cells": int(len(popular)),
                                      "popular_top": [row(c) for c in popular[:TOP]],
                                      "popular_bottom": [row(c) for c in popular[::-1][:TOP]],
                                      "corr_LR3_LR1": weighted_corr(S3[r, ok], S1[r, ok], n_s[r, ok]),
                                      "corr_LR3_count_strength": weighted_corr(S3[r, ok], Sc[r, ok], n_s[r, ok]),
                                      "corr_LR3raw_LR1": weighted_corr(S3raw[r, ok], S1[r, ok], n_s[r, ok])}
    out["strengths"] = role_tables

    po_prior = cmodels[q14.POOLED].prior
    CP = count_pairs_tables(s, cmodels[q14.SP].prior, cmodels[q14.SP].tau2)
    PO = pooled.table(s.counts, po_prior, pooled.tau2(s.counts, po_prior))
    N, W, E, D = pooled._sums(s.counts, po_prior)
    rawres = np.divide(W - E, D, out=np.zeros_like(D), where=D > 0)
    upper = np.triu(np.ones((K, K), bool), 1)
    lam = tune.penalty(s, "LR3", tuning["finals"]["LR3"]["exps"])
    groups, cells = {}, {"lane": [], "cross_role": [], "ally": []}
    for g in range(len(GROUPS)):
        block = GROUP_BLOCK[g]
        T3 = fixed["LR3"][s.layout.group_slice(g)].reshape(K, K)
        Traw = raw["LR3"][s.layout.group_slice(g)].reshape(K, K)
        n = n_tab[g]
        mask = (n > 0) & (upper if block == "lane" else True)
        big = mask & (n >= 100)
        lam_g = float(lam[s.layout.group_slice(g)][0])
        bins = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = mask & (n >= lo) & (n < hi)
            if m.any():
                bins.append({"from": lo, "to": None if hi == np.inf else hi, "cells": int(m.sum()),
                             "median_abs_LR3": float(np.median(np.abs(T3[m]))),
                             "median_abs_raw_residual": float(np.median(np.abs(rawres[g][m]))),
                             "median_theory_shrink": float(np.median(D[g][m] / (D[g][m] + lam_g)))})
        groups[group_name(g)] = {"block": block, "lambda": lam_g, "cells_seen": int(mask.sum()), "cells_100": int(big.sum()),
                                 "corr_count_pairs": weighted_corr(T3[big], CP[g][big], n[big]) if big.sum() > 2 else None,
                                 "corr_pooled": weighted_corr(T3[big], PO[g][big], n[big]) if big.sum() > 2 else None,
                                 "corr_raw_LR3": weighted_corr(T3[big], Traw[big], n[big]) if big.sum() > 2 else None,
                                 "sd_LR3_weighted": float(np.sqrt(np.average(T3[big] ** 2, weights=n[big]))) if big.any() else None,
                                 "shrinkage": bins}
        a, b, _ = GROUPS[g]
        for x, y in zip(*np.nonzero(mask & (n >= MIN_GAMES["pair"]))):
            cells[block].append({"group": group_name(g), "role_a": ROLE_NAMES[a], "role_b": ROLE_NAMES[b],
                                 "a": names[x], "b": names[y], "games": int(n[x, y]), "LR3": float(T3[x, y]),
                                 "LR3_raw": float(Traw[x, y]), "pooled": float(PO[g][x, y]), "count_pairs": float(CP[g][x, y]),
                                 "raw_residual": float(rawres[g][x, y])})
    out["groups"] = groups
    out["largest"] = {block: {"positive": sorted(c, key=lambda d: -d["LR3"])[:2 * TOP],
                              "negative": sorted(c, key=lambda d: d["LR3"])[:2 * TOP]} for block, c in cells.items()}
    top_lane = [c for c in cells["lane"] if c["group"] == "top lane"]
    out["top_lane_largest"] = sorted(top_lane, key=lambda d: -abs(d["LR3"]))[:TOP]
    out["largest_well_supported"] = {block: {"positive": sorted([d for d in c if d["games"] >= MIN_GAMES["well_supported_pair"]],
                                                                key=lambda d: -d["LR3"])[:TOP],
                                             "negative": sorted([d for d in c if d["games"] >= MIN_GAMES["well_supported_pair"]],
                                                                key=lambda d: d["LR3"])[:TOP]} for block, c in cells.items()}
    out["optimality"] = optimality(s, raw["LR3"], lam)
    out["by_group_largest"] = {gname: sorted([c for blk in cells.values() for c in blk if c["group"] == gname],
                                             key=lambda d: -abs(d["LR3"]))[:5] for gname in groups}
    rare = []
    for g in range(len(GROUPS)):
        n = n_tab[g]
        mask = (n > 0) & (n < 50) & (upper if GROUP_BLOCK[g] == "lane" else True)
        for x, y in zip(*np.nonzero(mask)):
            rare.append((abs(rawres[g][x, y]), g, x, y))
    rare.sort(reverse=True)
    out["rare_extremes"] = [{"group": group_name(g), "a": names[x], "b": names[y],
                             "games": int(n_tab[g][x, y]), "raw_residual": float(rawres[g][x, y]),
                             "LR3": float(fixed["LR3"][s.layout.group_slice(g)].reshape(K, K)[x, y]),
                             "pooled": float(PO[g][x, y])} for _, g, x, y in rare[:TOP]]
    if root is not None:
        out["worked_example"] = worked_example(s, root, raw["LR3"], fixed["LR3"], names)
    out["hard"] = hard
    out["sources"] = s.data.sources
    out["min_games"] = MIN_GAMES
    finish(out, t0, FILES)
    return out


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
    failed = []
    cz, cmodels = counting_logits(s)
    v = evaluate(s, store, tuning, full, cz, cmodels)
    v["run"]["seconds_with_load"] = round(time.time() - t0, 1)
    q14.write(v, args.out / "validation.json")
    c = coefficients(s, store, tuning, full, cmodels, names, args.root)
    q14.write(c, args.out / "coefficients.json")
    for r, name in ((v, "validation.json"), (c, "coefficients.json")):
        failed += [f"{name}: {h['check']}" for h in r["hard"] if not h["ok"]]
    print(f"wrote validation.json and coefficients.json in {args.out}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
