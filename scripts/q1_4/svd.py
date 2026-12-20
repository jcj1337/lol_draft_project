"""M5.0: SVD and interaction-structure diagnostics of LR3's tables (docs/research/Q1.4_M5.md §3, §8.4).

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.svd [--threads 6] [--root data/arrays] [--out outputs/q1_4] [--smoke]
    python -m scripts.q1_4.svd_report [--out outputs/q1_4]

Stages run in order and each writes outputs/q1_4/m5/stages/<stage>.json as it finishes; a rerun reuses a
finished stage unless --redo names it. Fits (six half-fold LR3 fits, nine strength refits) go to
outputs/q1_4/m5/fits/ through tune.Store and are reused across runs. Arrays go to outputs/q1_4/m5/artifacts/.
Both folders are git-ignored. The combined record is outputs/q1_4/m5/svd.json.

    structure    D1 spectra, D6 gauges, D10 spectral starts, constraint checks, soft-threshold residuals
    nulls        D3 noise floors at the selected penalties, D7 spectra and floors at other penalties
    weighted     D2 weighted approximation, its stability over starts and ridge
    predictive   D5 plug-in compression on validation, gauge variants, D2's exact training-loss change
    refits       D5 strength refits with compressed tables held fixed
    halves       D4's six half-fold LR3 fits
    replication  D4 reproducibility, D8 alignment, residual reproducibility, D9 tails, League examples

Every diagnostic is exploratory except HM1 to HM3 (§8.4). No test-fold outcome is read
(scripts.q1_4.logistic.load), and nothing fitted on more games starts a fit on fewer.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check, finish
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import spectral as sp
from scripts.q1_4 import tune
from scripts.q1_4.evaluate import group_name, saved_key
from src import dataset, logistic, splits
from src.evaluation import mean
from src.logistic import GROUP_BLOCK, GROUPS, ROLES, Problem
from src.selection import ROLES as ROLE_NAMES

FILES = ("scripts/q1_4/svd.py", "scripts/q1_4/spectral.py", "scripts/q1_4/tune.py", "scripts/q1_4/logistic.py",
         "src/logistic.py", "scripts/q1_3/counting.py", "src/evaluation.py")
STAGES = ("structure", "nulls", "weighted", "predictive", "refits", "halves", "replication")
KS = (1, 2, 4, 8, 16, 32)
KS0 = (0, *KS)
SELECTED = {"S": 0, "L": -1, "X": -1, "A": -1}
HALF_KEYS = (0x4A1F1, 0x4A1F2, 0x4A1F3)
DRAWS = 200
NULL_SEED = 20261220
START_SEEDS = (1, 2, 3)
STABILITY_KS = (2, 8)
THICK = 1_000
WELL = 10_000
KAPPA_FITS = {"16": {"S": 0, "L": 4, "X": 4, "A": 4}, "4": {"S": 0, "L": 2, "X": 2, "A": 2},
              "1": {"S": 0, "L": 0, "X": 0, "A": 0}, "1/2": SELECTED, "1/4": {"S": 0, "L": -2, "X": -2, "A": -2}}
KAPPA_TAU = (1.0, 0.5, 0.25, 0.125)
REFITS = tuple([("weighted", k) for k in KS] + [("unweighted", k) for k in (2, 8, 32)])
CLASSES = ("lane", "cross_role", "ally")
APOSTROPHE = {"KSante": "K'Sante", "RekSai": "Rek'Sai", "Chogath": "Cho'Gath", "Khazix": "Kha'Zix", "KogMaw": "Kog'Maw",
              "Velkoz": "Vel'Koz", "Kaisa": "Kai'Sa", "Belveth": "Bel'Veth", "MonkeyKing": "Wukong", "DrMundo": "Dr. Mundo",
              "Leblanc": "LeBlanc", "JarvanIV": "Jarvan IV", "Nunu": "Nunu & Willump", "RenataGlasc": "Renata Glasc"}
EXAMPLES = {"control mages": ("Syndra", "Viktor", "Orianna", "Azir", "Xerath", "Hwei", "Anivia", "Lux"),
            "assassins": ("Fizz", "Katarina", "Zed", "Talon", "Akali", "Qiyana", "Ekko", "Kassadin")}
PAIRS = (("top lane", 0, "Malphite", "Sylas"), ("mid lane", 2, "Malphite", "Sylas"), ("jungle lane", 1, "Malphite", "Sylas"),
         ("top vs enemy jungle", 5, "Malphite", "Sylas"), ("top vs enemy mid", 6, "Malphite", "Sylas"),
         ("adc with support", 24, "Lucian", "Yuumi"), ("adc with support", 24, "Jhin", "Yuumi"),
         ("adc with support", 24, "Caitlyn", "Yuumi"), ("adc with support", 24, "Tristana", "Yuumi"),
         ("adc with support", 24, "Ezreal", "Yuumi"), ("adc with support", 24, "Samira", "Nautilus"),
         ("adc vs enemy support", 14, "Sivir", "Blitzcrank"), ("adc vs enemy support", 14, "Sivir", "Nautilus"),
         ("adc vs enemy support", 14, "Sivir", "Thresh"), ("adc with support", 24, "Kalista", "Taric"))


def display(name: str) -> str:
    return APOSTROPHE.get(name, re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name))


def rank(g: int, k: int) -> int:
    return 2 * k if sp.is_lane(g) else k


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


class Context:
    """The data, the selected LR3 and everything derived from the training fold that every stage reads."""

    def __init__(self, args, log):
        t0 = time.time()
        self.args, self.log, self.threads = args, log, args.threads
        self.data = q14.load(args.root, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
        reference = json.loads(q14.REFERENCE.read_text(encoding="utf-8"))["primary"]["families"][q14.SP]["tau2"]
        self.s = tune.setup(self.data, reference, args.threads)
        self.layout = self.s.layout
        self.K = self.layout.champions
        self.lr3_store = tune.Store(args.out / "fits")
        tuning = json.loads((args.out / "tuning.json").read_text(encoding="utf-8"))
        self.key = tuning["finals"]["LR3"]["key"]
        self.record = self.lr3_store.record(self.key)
        if self.record is None:
            raise SystemExit(f"{self.key} is missing or its SHA-256 does not match; run scripts.q1_4.tune --tune")
        self.theta = self.lr3_store.theta(self.key)
        self.counts = self.s.column_counts
        self.roles = sp.role_counts(self.layout, self.counts)
        self.seen = self.roles > 0
        self.seen1000 = self.roles >= THICK
        kappa = {c: 2.0 ** SELECTED[c] for c in "LXA"}
        cls = {"lane": "L", "cross_role": "X", "ally": "A"}
        self.lam = np.array([kappa[cls[b]] for b in GROUP_BLOCK]) * np.asarray(self.s.pen["group_lambda"])
        self.names = [display(c[1]) for c in dataset.codes(args.root)["champion"]]
        self.code = {n: i for i, n in enumerate(self.names)}
        self.m5 = args.out / ("m5_smoke" if args.smoke else "m5")
        self.store = tune.Store(self.m5 / "fits")
        self.art = self.m5 / "artifacts"
        self.art.mkdir(parents=True, exist_ok=True)
        self.hard = list(self.s.hard)
        self.hard.append(check("selected LR3 fit present with matching SHA-256", self.key, self.key))
        self.smoke = args.smoke
        self.ks0 = (0, 1, 8) if args.smoke else KS0
        self.ks = tuple(k for k in self.ks0 if k)
        self.opt = {"polish": 300, "max_sweeps": 50} if args.smoke else {}
        self.seeds = START_SEEDS[:1] if args.smoke else START_SEEDS
        log(f"loaded and set up in {time.time() - t0:.0f} s; LR3 = {self.key}")

    def table(self, g, theta=None):
        return sp.table(self.layout, self.theta if theta is None else theta, g)

    def cells(self, g, counts=None):
        return sp.cell_counts(self.layout, self.counts if counts is None else counts, g)

    def block(self, g, seen=None):
        return sp.block(g, self.seen if seen is None else seen)


def contribution(g: int, M: np.ndarray, champ: np.ndarray) -> np.ndarray:
    """Group g's term in each game's log-odds when its table (lane: full antisymmetric matrix) is M."""
    a, b, enemy = GROUPS[g]
    c = np.asarray(champ, dtype=np.intp)
    if a == b:
        return M[c[:, a], c[:, ROLES + a]]
    if enemy:
        return M[c[:, a], c[:, ROLES + b]] - M[c[:, ROLES + a], c[:, b]]
    return M[c[:, a], c[:, b]] - M[c[:, ROLES + a], c[:, ROLES + b]]


def compress(T: np.ndarray, W: np.ndarray, rows: np.ndarray, cols: np.ndarray, k: int, lane: bool,
             weighted: bool, start=None) -> dict:
    """T with its block replaced by main effects plus a rank-k (lane: 2k) approximation of the rest (§8.4).
    Unweighted: SVD truncation after uniform main effects. Weighted: weighted main effects and low rank
    fitted jointly. Cells outside the block are unchanged."""
    ix = np.ix_(rows, cols)
    B = T[ix]
    info = {}
    if weighted:
        kw = {} if start is None else {"P": start[0], "Q": start[1]}
        r = sp.weighted_approx(B, W[ix], k, lane, **kw)
        newB = r["M"]
        info = {"objective": r["objective"], "sweeps": r["sweeps"], "converged": r["converged"], "monotone": r["monotone"],
                "P": r["P"], "Q": r["Q"]}
    else:
        C, main = sp.center(B, lane)
        U, s, Vt = sp.svd(C)
        newB = main + sp.truncate(U, s, Vt, 2 * k if lane else k)
    out = T.copy()
    out[ix] = newB
    return {"table": out, **info}


def weighted_error(B: np.ndarray, W: np.ndarray, M: np.ndarray, lane: bool) -> float:
    E = W * (B - M) ** 2
    return float(np.triu(E, 1).sum() if lane else E.sum())


def edge(m: int, n: int, lane: bool) -> float:
    return 2 * np.sqrt(m) if lane else np.sqrt(m) + np.sqrt(n)


# ---------------------------------------------------------------------------------------------- stages


def stage_structure(cx: Context) -> dict:
    L, K = cx.layout, cx.K
    gauged = logistic.gauge_fix(L, cx.theta, cx.counts)
    starts, out, checks = {}, [], {"lane_antisymmetry": 0.0, "lane_lower_and_diagonal": 0.0, "pairing": 0.0,
                                   "unseen_cells_nonzero": 0.0, "diagonal_games": 0, "start_error": 0.0, "start_balance": 0.0}
    for g in range(len(GROUPS)):
        lane = sp.is_lane(g)
        T, n = cx.table(g), cx.cells(g)
        stored = cx.theta[L.group_slice(g)].reshape(K, K)
        if lane:
            checks["lane_antisymmetry"] = max(checks["lane_antisymmetry"], float(np.abs(T + T.T).max()))
            checks["lane_lower_and_diagonal"] = max(checks["lane_lower_and_diagonal"], float(np.abs(np.tril(stored)).max()))
        checks["unseen_cells_nonzero"] = max(checks["unseen_cells_nonzero"], float(np.abs(T[n == 0]).max()))
        checks["diagonal_games"] = max(checks["diagonal_games"], int(np.diag(n).max()))
        rows, cols = cx.block(g)
        ix = np.ix_(rows, cols)
        B, nb = T[ix], n[ix]
        C, main = sp.center(B, lane)
        U, s, Vt = sp.svd(C)
        if lane:
            m = min(64, len(s) - 1) // 2 * 2
            checks["pairing"] = max(checks["pairing"], float(np.abs(s[0:m:2] - s[1:m:2]).max() / s[0]))
        sh = sp.shares(s)
        upper = np.triu(np.ones_like(nb, bool), 1) if lane else np.ones_like(nb, bool)
        r1, c1 = cx.block(g, cx.seen1000)
        C1 = sp.center(T[np.ix_(r1, c1)], lane)[0]
        s1 = sp.singular_values(C1)
        gauges = {"uniform": s}
        gauges["raw"] = sp.singular_values(B)
        gauges["cell_count"] = sp.singular_values(cx.table(g, gauged)[ix])
        wa, wb = cx.roles[GROUPS[g][0], rows], cx.roles[GROUPS[g][1], cols]
        wa, wb = wa / wa.sum(), wb / wb.sum()
        if lane:
            srow = B @ wa
            Bw = B - srow[:, None] + srow[None, :]
        else:
            Pa, Pb = np.eye(len(rows)) - np.outer(np.ones(len(rows)), wa), np.eye(len(cols)) - np.outer(np.ones(len(cols)), wb)
            Bw = Pa @ B @ Pb.T
        gauges["pick_weighted"] = sp.singular_values(Bw)
        r4 = rank(g, 4)
        gauge_cos = {}
        for name, M in (("raw", B), ("cell_count", cx.table(g, gauged)[ix]), ("pick_weighted", Bw)):
            Ug = sp.svd(M)[0]
            gauge_cos[name] = float(sp.principal_cos2(U[:, :r4], Ug[:, :r4]).mean())
        soft = []
        mu = cx.lam[g]
        for kt in KAPPA_TAU:
            tau = kt * edge(len(rows), len(cols), lane) / np.sqrt(mu)
            reff = int((s > tau).sum())
            r_energy = reff * tau ** 2 + float(np.sum(s[reff:] ** 2))
            soft.append({"kappa_tau": kt, "tau": tau, "effective_rank": reff,
                         "share_of_R_inside_L_subspace": reff * tau ** 2 / r_energy if r_energy > 0 else 0.0,
                         "share_of_retained_energy_left_in_R": reff * tau ** 2 / float(np.sum(s[:reff] ** 2)) if reff else 0.0})
        for k in KS:
            P, Q = sp.spectral_start(C, k, lane)
            Lk = sp.lowrank(P, Q, lane)
            Ct = sp.truncate(U, s, Vt, rank(g, k))
            checks["start_error"] = max(checks["start_error"], float(np.abs(Lk - Ct).max() / max(np.abs(C).max(), 1e-300)))
            bal = np.abs(np.linalg.norm(P, axis=0) - np.linalg.norm(Q, axis=0)).max() if lane else np.abs(P.T @ P - Q.T @ Q).max()
            checks["start_balance"] = max(checks["start_balance"], float(bal / max(s[0], 1e-300)))
            starts[f"g{g}_k{k}_P"], starts[f"g{g}_k{k}_Q"] = P, Q
        starts[f"g{g}_rows"], starts[f"g{g}_cols"] = rows, cols
        out.append({"group": g, "name": group_name(g), "block": GROUP_BLOCK[g], "lane": lane, "rows": len(rows), "cols": len(cols),
                    "rows_1000": len(r1), "cols_1000": len(c1), "cells_seen": int((nb[upper] > 0).sum()),
                    "cells_100": int((nb[upper] >= 100).sum()), "cells_1000": int((nb[upper] >= THICK).sum()),
                    "possible_cells": int(upper.sum() - (0 if lane else len(set(rows) & set(cols)))),
                    "lambda": cx.lam[g], "singular_values": s[:64], "shares": sh[:65],
                    "share_at_k": {k: sh[min(rank(g, k), len(s))] for k in KS},
                    "singular_values_1000": s1[:64], "shares_1000": sp.shares(s1)[:65],
                    "gauges": {k: v[:16] for k, v in gauges.items()},
                    "gauge_shares_at_k": {name: {k: sp.shares(v)[min(rank(g, k), len(v))] for k in (1, 2, 8)} for name, v in gauges.items()},
                    "gauge_subspace_cos2_at_k4": gauge_cos, "soft_threshold": soft,
                    "frobenius_centered": float(np.linalg.norm(C)), "frobenius_main": float(np.linalg.norm(main))})
    np.savez_compressed(cx.art / "spectral_starts.npz", **starts)
    cx.hard += [check("lane tables exactly antisymmetric, largest |A + A^T|", checks["lane_antisymmetry"], 0.0),
                check("stored lane lower triangles and diagonals are zero", checks["lane_lower_and_diagonal"], 0.0),
                check("lane singular values pair, largest relative gap", checks["pairing"], "below 1e-8", ok=checks["pairing"] < 1e-8),
                check("cells with no training game hold exactly 0 in LR3", checks["unseen_cells_nonzero"], 0.0),
                check("training games on any table diagonal (impossible cells)", checks["diagonal_games"], 0),
                check("spectral starts reproduce the truncation, largest relative error", checks["start_error"], "below 1e-10",
                      ok=checks["start_error"] < 1e-10),
                check("spectral starts balanced, largest relative imbalance", checks["start_balance"], "below 1e-10",
                      ok=checks["start_balance"] < 1e-10)]
    return {"groups": out, "checks": checks, "spectral_starts": str(cx.art / "spectral_starts.npz")}


def null_count(cx: Context, g: int, theta: np.ndarray, lam: float, draws: int, seed: int) -> dict:
    lane = sp.is_lane(g)
    rows, cols = cx.block(g)
    ix = np.ix_(rows, cols)
    s = sp.singular_values(sp.center(cx.table(g, theta)[ix], lane)[0])
    V = sp.noise_variance(cx.cells(g)[ix], lam)
    null = sp.null_spectra(V, lane, draws, np.random.default_rng(seed))
    horn, cut = sp.parallel_count(s, null)
    return {"horn": horn, "max_rule": sp.max_rule_count(s, null), "cut": cut[:64], "null_mean": null.mean(0)[:64],
            "null_top_q95": float(np.quantile(null[:, 0], 0.95)), "singular_values": s[:64]}


def stage_nulls(cx: Context, draws: int) -> dict:
    sel = [{"group": g, **null_count(cx, g, cx.theta, cx.lam[g], draws, NULL_SEED + g)} for g in range(len(GROUPS))]
    kappa = {}
    for label, exps in KAPPA_FITS.items():
        if exps == SELECTED:
            continue
        k = saved_key(cx.lr3_store, "LR3", exps)
        if k is None:
            cx.log(f"D7: no saved LR3 fit at kappa {label}, skipped")
            continue
        th = cx.lr3_store.theta(k)
        lam_mult = 2.0 ** exps["L"]
        lam = lam_mult * np.asarray(cx.s.pen["group_lambda"])
        kappa[label] = {"key": k, "groups": [{"group": g, **null_count(cx, g, th, lam[g], draws, NULL_SEED + 100 + g)}
                                             for g in range(len(GROUPS))]}
    k = saved_key(cx.lr3_store, "LR3shared", {"lam": 8})
    if k is not None:
        th = cx.lr3_store.theta(k)
        kappa["shared 256"] = {"key": k, "groups": [{"group": g, **null_count(cx, g, th, 256.0, draws, NULL_SEED + 200 + g)}
                                                    for g in range(len(GROUPS))]}
    return {"draws": draws, "selected": sel, "kappa": kappa}


def stage_weighted(cx: Context) -> dict:
    out, arrays = [], {}
    monotone = True
    for g in range(len(GROUPS)):
        lane = sp.is_lane(g)
        T, n = cx.table(g), cx.cells(g)
        rows, cols = cx.block(g)
        ix = np.ix_(rows, cols)
        B, W = T[ix], n[ix]
        C, main = sp.center(B, lane)
        U, s, Vt = sp.svd(C)
        res = {"group": g, "ranks": {}}
        base = None
        for k in cx.ks0:
            t0 = time.time()
            r = sp.weighted_approx(B, W, k, lane, **cx.opt)
            err = weighted_error(B, W, r["M"], lane)
            unw = main + sp.truncate(U, s, Vt, rank(g, k))
            base = err if k == 0 else base
            res["ranks"][k] = {"weighted_error": err, "weighted_error_of_unweighted": weighted_error(B, W, unw, lane),
                               "unweighted_error_of_weighted": float(np.linalg.norm(sp.center(B - r["M"], lane)[0]) ** 2),
                               "objective": r["objective"], "objective_alternating": r["objective_alternating"],
                               "sweeps": r["sweeps"], "polish_iterations": r["polish_iterations"],
                               "gradient_ratio": r["gradient_ratio"], "last_tenth_relative_drop": r["last_tenth_relative_drop"],
                               "converged": r["converged"], "monotone": r["monotone"], "seconds": round(time.time() - t0, 2)}
            monotone &= r["monotone"]
            arrays[f"g{g}_k{k}"] = r["M"]
        for k in cx.ks0:
            res["ranks"][k]["weighted_share"] = 1 - res["ranks"][k]["weighted_error"] / base if base > 0 else 0.0
        stab = {}
        stab_ks = tuple(k for k in STABILITY_KS if k in cx.ks0)
        ref = {k: arrays[f"g{g}_k{k}"] for k in stab_ks}
        scale = float(np.sqrt(s[0] / max(len(rows), 1)))
        resid0 = weighted_error(B, W, arrays[f"g{g}_k0"], lane)
        for k in stab_ks:
            runs = []
            for seed in cx.seeds:
                rng = np.random.default_rng(seed + 1000 * g)
                P0, Q0 = rng.normal(0, scale, (len(rows), k)), rng.normal(0, scale, (len(cols), k))
                r = sp.weighted_approx(B, W, k, lane, P=P0, Q=Q0, **cx.opt)
                monotone &= r["monotone"]
                runs.append({"seed": seed, "weighted_error": weighted_error(B, W, r["M"], lane), "converged": r["converged"],
                             "sweeps": r["sweeps"], "table_difference": weighted_error(r["M"], W, ref[k], lane) / resid0 if resid0 else 0.0})
            stab[k] = runs
        r = sp.weighted_approx(B, W, 8, lane, ridge=1e-2, **cx.opt)
        res["stability"] = stab
        res["ridge_1e-2_at_k8"] = {"weighted_error": weighted_error(B, W, r["M"], lane),
                                   "table_difference": weighted_error(r["M"], W, ref[8], lane) / resid0 if resid0 else 0.0}
        out.append(res)
        cx.log(f"weighted: group {g} done")
    np.savez_compressed(cx.art / "weighted_blocks.npz", **arrays)
    cx.hard.append(check("weighted approximation never raised its objective", monotone, True))
    return {"groups": out}


def compressed_table(cx: Context, g: int, k: int, method: str, wblocks) -> np.ndarray:
    T = cx.table(g)
    rows, cols = cx.block(g)
    if method == "weighted":
        out = T.copy()
        out[np.ix_(rows, cols)] = wblocks[f"g{g}_k{k}"]
        return out
    return compress(T, None, rows, cols, k, sp.is_lane(g), weighted=False)["table"]


def stage_predictive(cx: Context) -> dict:
    va, tr = cx.s.data.validation, cx.s.data.train
    alpha = cx.s.counts.alpha
    z0 = tune.validation_logits(cx.s, "LR3", cx.theta)
    loss0 = nll(z0, va.y)
    rescored = float(loss0.mean())
    cx.hard.append(check("LR3 rescored validation loss equals its record", abs(rescored - cx.record["validation"]), "below 1e-12",
                         ok=abs(rescored - cx.record["validation"]) < 1e-12))
    player = cx.s.data.player
    wblocks = np.load(cx.art / "weighted_blocks.npz")

    def cost(delta):
        return est(mean(nll(z0 + delta, va.y) - loss0), player)

    unseen = []
    for g in range(len(GROUPS)):
        n = cx.cells(g)
        a, b, enemy = GROUPS[g]
        c = va.champ.astype(np.intp)
        if a == b:
            reads = [n[c[:, a], c[:, ROLES + a]]]
        elif enemy:
            reads = [n[c[:, a], c[:, ROLES + b]], n[c[:, ROLES + a], c[:, b]]]
        else:
            reads = [n[c[:, a], c[:, b]], n[c[:, ROLES + a], c[:, ROLES + b]]]
        r = np.concatenate(reads)
        unseen.append({"group": g, "unseen": float((r == 0).mean()), "under_100": float((r < 100).mean()),
                       "under_1000": float((r < THICK).mean()), "at_least_10000": float((r >= WELL).mean())})
    res = {"methods": {}}
    for method in ("unweighted", "weighted"):
        ranks = {}
        for k in cx.ks0:
            per, cls = {}, {c: np.zeros(len(va.y)) for c in CLASSES}
            for g in range(len(GROUPS)):
                d = contribution(g, compressed_table(cx, g, k, method, wblocks) - cx.table(g), va.champ)
                per[g] = cost(d)
                cls[GROUP_BLOCK[g]] += d
            total = sum(cls.values())
            ranks[k] = {"groups": per, "classes": {c: cost(cls[c]) for c in CLASSES}, "all": cost(total)}
            cx.log(f"predictive: {method} k={k}: all-table cost {ranks[k]['all']['value'] * 1e3:.4f} x 1e-3")
        res["methods"][method] = ranks
    gauged = logistic.gauge_fix(cx.layout, cx.theta, cx.counts)
    variants = {}
    for name, th in (("cell_count_gauge", gauged), ("raw", cx.theta)):
        z = tune.validation_logits(cx.s, "LR3", th)
        variants[f"{name}_logit_change"] = float(np.abs(z - z0).max())
        out = {}
        for k in cx.ks:
            total = np.zeros(len(va.y))
            for g in range(len(GROUPS)):
                T = cx.table(g, th)
                rows, cols = cx.block(g)
                ix = np.ix_(rows, cols)
                U, s, Vt = sp.svd(T[ix])
                new = T.copy()
                new[ix] = sp.truncate(U, s, Vt, rank(g, k))
                total += contribution(g, new - T, va.champ)
            out[k] = cost(z - z0 + total)
        variants[name] = out
    res["gauge_variants"] = variants
    zt0 = logistic.logits(cx.layout, logistic.MODELS["LR3"], cx.theta, tr.champ, tr.patch, alpha[tr.platform], cx.threads)
    train0 = float(nll(zt0, tr.y).mean())
    del zt0
    N = len(tr.y)
    exact = {}
    for method in ("unweighted", "weighted"):
        rows_out = {}
        for k in cx.ks0:
            th = cx.theta.copy()
            first = second = 0.0
            for g in range(len(GROUPS)):
                new = compressed_table(cx, g, k, method, wblocks)
                th = sp.put_table(cx.layout, th, g, new)
                delta = (th - cx.theta)[cx.layout.group_slice(g)]
                nc = cx.counts[cx.layout.group_slice(g)]
                first += float(-cx.lam[g] * np.dot(cx.theta[cx.layout.group_slice(g)], delta))
                second += float(np.dot(nc, delta ** 2) / 8)
            zt = logistic.logits(cx.layout, logistic.MODELS["LR3"], th, tr.champ, tr.patch, alpha[tr.platform], cx.threads)
            rows_out[k] = {"exact": float(nll(zt, tr.y).mean()) - train0, "first_order": first / N, "second_order": second / N}
            del zt
        exact[method] = rows_out
    res["training_loss_change"] = exact
    total, objectives = np.zeros(len(va.y)), []
    for g in range(len(GROUPS)):
        lane = sp.is_lane(g)
        T, n = cx.table(g), cx.cells(g)
        rows, cols = cx.block(g)
        ix = np.ix_(rows, cols)
        r = sp.weighted_approx(T[ix], n[ix], 8, lane, **({"polish": 600, "max_sweeps": 50} if cx.smoke else {"polish": 4 * 10_000}))
        objectives.append({"group": g, "objective": r["objective"], "gradient_ratio": r["gradient_ratio"],
                           "last_tenth_relative_drop": r["last_tenth_relative_drop"]})
        new = T.copy()
        new[ix] = r["M"]
        total += contribution(g, new - T, va.champ)
    res["hm3_budget_sensitivity"] = {"polish_iterations": 4 * 10_000, "all_cost": cost(total), "groups": objectives}
    cx.log("predictive: HM3 budget sensitivity done")
    res["unseen_reads"] = unseen
    res["validation_games"] = len(va.y)
    res["lr3_validation"] = rescored
    th_g = cx.theta.copy()
    th_c = gauged.copy()
    for g in range(len(GROUPS)):
        th_g = sp.put_table(cx.layout, th_g, g, compressed_table(cx, g, 8, "unweighted", wblocks))
        T = cx.table(g, gauged)
        rows, cols = cx.block(g)
        th_c = sp.put_table(cx.layout, th_c, g, compress(T, None, rows, cols, 8, sp.is_lane(g), False)["table"])
    za = tune.validation_logits(cx.s, "LR3", th_g)
    zb = tune.validation_logits(cx.s, "LR3", th_c)
    gap = float(np.abs(za - zb).max())
    cx.hard.append(check("compression modulo main effects gives the same forecasts from either gauge, largest logit gap",
                         gap, "below 1e-9", ok=gap < 1e-9))
    res["gauge_invariance_gap"] = gap
    return res


def stage_refits(cx: Context, smoke: bool) -> dict:
    va, tr = cx.s.data.validation, cx.s.data.train
    alpha = cx.s.counts.alpha
    wblocks = np.load(cx.art / "weighted_blocks.npz")
    z0 = tune.validation_logits(cx.s, "LR3", cx.theta)
    loss0 = nll(z0, va.y)
    pairs = ("lane", "cross_role", "ally")
    pen = tune.penalty(cx.s, "LR3", SELECTED)
    out = {}
    for method, k in [(m, k) for m, k in REFITS if k in cx.ks][:2 if smoke else None]:
        th = cx.theta.copy()
        for g in range(len(GROUPS)):
            th = sp.put_table(cx.layout, th, g, compressed_table(cx, g, k, method, wblocks))
        key = f"strength_refit_{method}_k{k}"
        offset_va = logistic.logits(cx.layout, pairs, th, va.champ, va.patch, alpha[va.platform], cx.threads)
        plug = logistic.logits(cx.layout, ("strength",), th, va.champ, va.patch, offset_va, cx.threads)
        r = cx.store.record(key)
        if r is None:
            offset_tr = logistic.logits(cx.layout, pairs, th, tr.champ, tr.patch, alpha[tr.platform], cx.threads)
            pr = Problem(cx.layout, ("strength",), tr.champ, tr.patch, offset_tr, tr.y, pen)
            theta0 = np.zeros(cx.layout.size)
            theta0[:cx.layout.strength_size] = cx.theta[:cx.layout.strength_size]
            rec = q14.Recorder(pr, cx.threads)
            fitted, info = q14.lbfgs(rec, theta0, cx.counts / 4 + pen,
                                     stop=(lambda rr: tune.triggered(rr.trace, len(pr.y), 1e-6)) if smoke else None)
            rr = rec.close(fitted)
            del offset_tr, pr
            zf = logistic.logits(cx.layout, ("strength",), fitted, va.champ, va.patch, offset_va, cx.threads)
            r = {"key": key, "method": method, "k": k, **info, "passes": rr["passes"], "seconds": rr["seconds"],
                 "f": rr["trace"][-1]["f"], "validation": float(nll(zf, va.y).mean())}
            cx.store.put(r, fitted)
            cx.log(f"refit {key}: {r['passes']} passes, {r['seconds']:.0f} s")
        fitted = cx.store.theta(key)
        zf = logistic.logits(cx.layout, ("strength",), fitted, va.champ, va.patch, offset_va, cx.threads)
        out[key] = {"method": method, "k": k, "passes": r["passes"], "seconds": r["seconds"], "status": r["status"],
                    "plug_in_cost": est(mean(nll(plug, va.y) - loss0), cx.s.data.player),
                    "refit_cost": est(mean(nll(zf, va.y) - loss0), cx.s.data.player),
                    "refit_gain_over_plug_in": est(mean(nll(plug, va.y) - nll(zf, va.y)), cx.s.data.player)}
    return {"refits": out}


def half_setup(cx: Context, key: int, side: str, smoke: bool) -> tuple[tune.Setup, int]:
    u = splits.unit(cx.data.rowid, key)
    mask = (u < 0.5) if side == "A" else (u >= 0.5)
    if smoke:
        mask &= splits.unit(cx.data.rowid, HALF_KEYS[0] ^ 0xFFFF) < 0.05
    tr = cx.data.train
    fold = q14.Fold(tr.champ[mask], tr.patch[mask], tr.platform[mask], tr.y[mask])
    data = cx.data._replace(train=fold, rowid=cx.data.rowid[mask])
    counts = counting.count(*fold, data.shape)
    cc = logistic.column_counts(cx.layout, fold.champ, fold.patch, cx.threads)
    return tune.Setup(data, cx.layout, counts, cx.s.pen, cc, [], cx.threads), int(mask.sum())


def half_key(key: int, side: str) -> str:
    return f"half_{key:x}_{side}_" + tune.key("LR3", SELECTED, "tight")


def stage_halves(cx: Context, smoke: bool) -> dict:
    out = {}
    for key in HALF_KEYS:
        for side in ("A", "B"):
            k = half_key(key, side)
            r = cx.store.record(k)
            if r is None:
                t0 = time.time()
                hs, games = half_setup(cx, key, side, smoke)
                theta0 = tune.counting_start(hs, "LR3")
                theta, r = tune.fit(hs, "LR3", SELECTED, theta0, 1e-6 if smoke else None, "counting solution of this half")
                rounds = []
                if not smoke:
                    for _ in range(3):
                        rs, theta2 = tune.restart(hs, "LR3", SELECTED, theta, r["f"], r["validation"])
                        rounds.append({k2: v for k2, v in rs.items() if k2 != "trace"})
                        if rs["ok"]:
                            break
                        theta, r["f"], r["validation"] = theta2, rs["f_after"], rs["validation_after"]
                r.update({"key": k, "half_key": key, "side": side, "games": games, "restart": rounds,
                          "seconds_with_setup": round(time.time() - t0, 1), "trace": r["trace"][-5:]})
                cx.store.put(r, theta)
                cx.log(f"half {k}: {games:,} games, {r['passes']} passes, {r['seconds']:.0f} s, "
                       f"restart ok {[x['ok'] for x in rounds]}")
                del hs, theta
            out[k] = {key2: r.get(key2) for key2 in ("half_key", "side", "games", "passes", "seconds", "status", "f_per_game",
                                                      "validation", "seconds_with_setup")}
            out[k]["restart_ok"] = bool(r["restart"][-1]["ok"]) if r.get("restart") else None
            if not smoke:
                cx.hard.append(check(f"{k}: not ended by the pass cap", int(r["status"]), "not 1", ok=int(r["status"]) != 1))
                cx.hard.append(check(f"{k}: restart check passed", out[k]["restart_ok"], True))
    return {"fits": out}


def subspace_curve(Ua, Ub, Va, Vb, lane, rmax):
    rows = []
    step = 2 if lane else 1
    for r in range(step, rmax + 1, step):
        cl = sp.principal_cos2(Ua[:, :r], Ub[:, :r])
        cr = cl if lane else sp.principal_cos2(Va[:, :r], Vb[:, :r])
        rows.append({"r": r, "mean_cos2": float((cl.mean() + cr.mean()) / 2), "min_cos2": float((cl.min() + cr.min()) / 2)})
    return rows


def wcorr(x, y, w):
    w = w / w.sum()
    mx, my = w @ x, w @ y
    cov = w @ ((x - mx) * (y - my))
    return float(cov / np.sqrt((w @ (x - mx) ** 2) * (w @ (y - my) ** 2)))


def stage_replication(cx: Context, nulls: dict) -> dict:
    halves = {}
    half_counts = {}
    for key in HALF_KEYS:
        for side in ("A", "B"):
            k = half_key(key, side)
            halves[(key, side)] = cx.store.theta(k)
            u = splits.unit(cx.data.rowid, key)
            mask = (u < 0.5) if side == "A" else (u >= 0.5)
            if cx.args.smoke:
                mask &= splits.unit(cx.data.rowid, HALF_KEYS[0] ^ 0xFFFF) < 0.05
            half_counts[(key, side)] = logistic.column_counts(cx.layout, cx.data.train.champ[mask], cx.data.train.patch[mask], cx.threads)
    groups, bases_full, bases_half = [], {}, {}
    rmax = 32
    for g in range(len(GROUPS)):
        lane = sp.is_lane(g)
        a, b, _ = GROUPS[g]
        rows, cols = cx.block(g, cx.seen1000)
        ix = np.ix_(rows, cols)
        Cf = sp.center(cx.table(g)[ix], lane)[0]
        Uf, sf, Vtf = sp.svd(Cf)
        bases_full[(g, "row")] = Uf
        bases_full[(g, "col")] = Vtf.T
        per_key = []
        for key in HALF_KEYS:
            CA = sp.center(cx.table(g, halves[(key, "A")])[ix], lane)[0]
            CB = sp.center(cx.table(g, halves[(key, "B")])[ix], lane)[0]
            UA, sA, VtA = sp.svd(CA)
            UB, sB, VtB = sp.svd(CB)
            bases_half[(g, key)] = (UA, VtA.T, UB, VtB.T)
            if lane:
                lead = float(sp.principal_cos2(UA[:, :2], UB[:, :2]).mean())
            else:
                lead = float(((UA[:, 0] @ UB[:, 0]) ** 2 + (VtA[0] @ VtB[0]) ** 2) / 2)
            nA, nB = cx.cells(g, half_counts[(key, "A")])[ix], cx.cells(g, half_counts[(key, "B")])[ix]
            mask = (nA > 0) & (nB > 0)
            if lane:
                mask &= np.triu(np.ones_like(mask), 1)
            w = np.minimum(nA, nB)[mask]
            rho = wcorr(CA[mask], CB[mask], w)
            cross = {}
            for k in KS:
                r = min(rank(g, k), len(sA))
                proj = UA[:, :r].T @ CB @ VtA[:r].T
                cross[k] = {"cross": float(np.sum(proj ** 2) / np.sum(CB ** 2)), "own": float(np.sum(sB[:r] ** 2) / np.sum(sB ** 2))}
            resid = {}
            for k in (1, 2, 4, 8, 16):
                r = rank(g, k)
                RA = CA - sp.truncate(UA, sA, VtA, r)
                RB = CB - sp.truncate(UB, sB, VtB, r)
                U2, s2, Vt2 = sp.svd(RA)
                denom = float(np.sum(RA * RB))
                low = {s_: float(np.sum(sp.truncate(U2, s2, Vt2, rank(g, s_)) * RB) / denom) if denom else None for s_ in (1, 2, 4)}
                resid[k] = {"weighted_corr": wcorr(RA[mask], RB[mask], w), "low_rank_share_of_cross_covariance": low}
            per_key.append({"key": key, "leading_cos2": lead, "curve": subspace_curve(UA, UB, VtA.T, VtB.T, lane, min(rmax, len(sA))),
                            "cell_corr": rho, "spearman_brown": 2 * rho / (1 + rho) if rho > -1 else None, "cross": cross,
                            "residuals": resid, "cells": int(mask.sum())})
        curve = []
        for i, row in enumerate(per_key[0]["curve"]):
            curve.append({"r": row["r"], "mean_cos2": float(np.mean([pk["curve"][i]["mean_cos2"] for pk in per_key])),
                          "min_cos2": float(np.mean([pk["curve"][i]["min_cos2"] for pk in per_key])),
                          "floor": row["r"] / (len(rows) - 1)})
        reproducible = max([c["r"] for c in curve if c["min_cos2"] >= 0.5], default=0)
        groups.append({"group": g, "name": group_name(g), "rows_1000": len(rows), "cols_1000": len(cols),
                       "leading_cos2": float(np.mean([pk["leading_cos2"] for pk in per_key])), "curve": curve,
                       "reproducible_rank": reproducible, "per_key": per_key,
                       "cell_corr": float(np.mean([pk["cell_corr"] for pk in per_key]))})
    align = {}
    for role in range(ROLES):
        sides = [(g, "row") for g in range(len(GROUPS)) if GROUPS[g][0] == role] + \
                [(g, "col") for g in range(len(GROUPS)) if GROUPS[g][1] == role and GROUPS[g][0] != role]
        K_r = int(cx.seen1000[role].sum())
        per_r = {}
        for r in (2, 4, 8):
            M = np.zeros((len(sides), len(sides)))
            for i, si in enumerate(sides):
                for j, sj in enumerate(sides):
                    M[i, j] = sp.principal_cos2(bases_full[si][:, :r], bases_full[sj][:, :r]).mean()
            ceiling = []
            for g, side in sides:
                vals = []
                for key in HALF_KEYS:
                    UA, VA, UB, VB = bases_half[(g, key)]
                    A_, B_ = (UA, UB) if side == "row" else (VA, VB)
                    vals.append(sp.principal_cos2(A_[:, :r], B_[:, :r]).mean())
                ceiling.append(float(np.mean(vals)))
            stack = np.hstack([bases_full[si][:, :r] for si in sides])
            sv2 = sp.singular_values(stack) ** 2
            d90 = int(np.searchsorted(np.cumsum(sv2) / sv2.sum(), 0.9) + 1)
            per_r[r] = {"matrix": M, "ceiling": ceiling, "floor": r / (K_r - 1), "union_dimension_90": d90,
                        "union_if_identical": r, "union_if_independent": min(len(sides) * r, K_r - 1)}
        align[ROLE_NAMES[role]] = {"tables": [f"{group_name(g)} ({side})" for g, side in sides], "champions": K_r, "by_rank": per_r}
    empirical = empirical_noise(cx, nulls, halves)
    tails = tail_analysis(cx, nulls, halves)
    league = league_examples(cx, halves)
    return {"groups": groups, "alignment": align, "empirical_noise": empirical, "tails": tails, "league": league}


def seq_count(above: np.ndarray) -> int:
    return int(np.argmin(above) if not above.all() else len(above))


def empirical_noise(cx: Context, nulls: dict, halves: dict) -> list:
    """D3b. The two fits of one split-half key share the model and the penalty and see disjoint games. Their
    mean and half their difference carry the same noise, (n/4)/(n/4 + 2λ)² per cell to first order, and the
    difference carries no signal, so the difference's spectrum is a noise floor for the mean's. That variance
    is the analytic null of a full-fold fit at twice the selected penalty (κ_I = 1), so comparing the two
    calibrates the analytic null. Comparing the full fit with the difference would not: a half fit at the
    full-fold penalty is shrunk harder, so its noise is smaller than the full fit's."""
    k1 = {r["group"]: r for r in nulls["kappa"].get("1", {}).get("groups", [])}
    out = []
    for g in range(len(GROUPS)):
        lane = sp.is_lane(g)
        rows, cols = cx.block(g)
        ix = np.ix_(rows, cols)
        per_key, diff = [], []
        for key in HALF_KEYS:
            TA, TB = cx.table(g, halves[(key, "A")])[ix], cx.table(g, halves[(key, "B")])[ix]
            sM = sp.singular_values(sp.center((TA + TB) / 2, lane)[0])
            sD = sp.singular_values(sp.center((TA - TB) / 2, lane)[0])
            per_key.append({"key": key, "horn": seq_count(sM > sD), "max_rule": seq_count(sM > sD[0])})
            diff.append(sD)
        D = np.array(diff)
        row = {"group": g, "horn": float(np.median([p["horn"] for p in per_key])),
               "max_rule": float(np.median([p["max_rule"] for p in per_key])), "per_key": per_key,
               "difference_singular_values": D.mean(0)[:64]}
        if g in k1:
            a = k1[g]
            null_mean, s1 = np.asarray(a["null_mean"]), np.asarray(a["singular_values"])
            row.update({"top_ratio_to_analytic_null": float(D[:, 0].mean() / null_mean[0]),
                        "ratio_to_analytic_null": D.mean(0)[:len(null_mean)] / null_mean,
                        "median_ratio_to_analytic_null": float(np.median(D.mean(0)[:32] / null_mean[:32])),
                        "analytic_horn": a["horn"], "analytic_max_rule": a["max_rule"],
                        "analytic_mean_rule": seq_count(s1[:len(null_mean)] > null_mean)})
        out.append(row)
    return out


def tail_analysis(cx: Context, nulls: dict, halves: dict) -> list:
    out = []
    horn = {r["group"]: r["horn"] for r in nulls["selected"]}
    for g in range(len(GROUPS)):
        lane = sp.is_lane(g)
        rows, cols = cx.block(g)
        ix = np.ix_(rows, cols)
        C = sp.center(cx.table(g)[ix], lane)[0]
        U, s, Vt = sp.svd(C)
        n = cx.cells(g)[ix]
        thick = n >= THICK
        if lane:
            thick &= np.triu(np.ones_like(thick), 1)
        v = sp.noise_variance(n[thick], cx.lam[g])
        res = {}
        for label, r in (("noise_floor_rank", horn[g]), ("k8", rank(g, 8))):
            e = (C - sp.truncate(U, s, Vt, r))[thick]
            tau2 = max(float(np.mean(e ** 2 - v)), 0.0)
            z = e / np.sqrt(v + tau2)
            zc = z - z.mean()
            kurt = float(np.mean(zc ** 4) / np.mean(zc ** 2) ** 2 - 3)
            # A rank-r truncation also absorbs part of the noise, so e is smaller than noise plus signal
            # residual and z is too narrow; the tail rates use z rescaled to unit robust spread instead.
            zr = zc / (1.4826 * np.median(np.abs(zc - np.median(zc))))
            qs = np.quantile(zr, [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
            res[label] = {"rank": r, "cells": int(thick.sum()), "residual_signal_variance": tau2, "noise_variance_mean": float(v.mean()),
                          "residual_to_noise_ratio": float(np.mean(e ** 2) / v.mean()),
                          "excess_kurtosis": kurt, "beyond_3": float(np.mean(np.abs(zr) > 3)), "beyond_4": float(np.mean(np.abs(zr) > 4)),
                          "quantiles": qs, "z_sample": np.sort(zr)[:: max(1, len(zr) // 400)]}
        out.append({"group": g, **res})
    return out


def league_examples(cx: Context, halves: dict) -> dict:
    """Champion-level readings, each with its sample size and its six half-fold values."""
    code = cx.code
    out = {"pairs": [], "neighbours": {}, "extremes": []}
    half_items = [(key, side) for key in HALF_KEYS for side in ("A", "B")]
    for label, g, c1, c2 in PAIRS:
        if c1 not in code or c2 not in code:
            continue
        lane = sp.is_lane(g)
        rows, cols = cx.block(g)
        i, j = code[c1], code[c2]
        if i not in rows or j not in cols:
            continue
        ix = np.ix_(rows, cols)
        C = sp.center(cx.table(g)[ix], lane)[0]
        U, s, Vt = sp.svd(C)
        ri, cj = int(np.flatnonzero(rows == i)[0]), int(np.flatnonzero(cols == j)[0])
        approx = {k: float(sp.truncate(U, s, Vt, rank(g, k))[ri, cj]) for k in KS}
        half_vals = [float(sp.center(cx.table(g, halves[h])[ix], lane)[0][ri, cj]) for h in half_items]
        out["pairs"].append({"group": g, "group_name": group_name(g), "row": c1, "col": c2, "games": int(cx.cells(g)[i, j]),
                             "centered": float(C[ri, cj]), "raw": float(cx.table(g)[i, j]), "approx": approx, "halves": half_vals})
    labels = None
    try:
        from src.champion_labels import get_champion_subclass
        labels = get_champion_subclass
    except ImportError:
        pass
    g = 2
    rows, cols = cx.block(g, cx.seen1000)
    ix = np.ix_(rows, cols)
    pop = cx.roles[2, rows] >= 20_000
    for which, theta in [("full", cx.theta)] + [(f"{h[0]:x}{h[1]}", halves[h]) for h in half_items]:
        C = sp.center(cx.table(g, theta)[ix], True)[0]
        U, s, Vt = sp.svd(C)
        prof = sp.truncate(U, s, Vt, 16)
        prof = prof / np.linalg.norm(prof, axis=1, keepdims=True)
        sim = prof @ prof.T
        nb = {}
        for i in np.flatnonzero(pop):
            order = [j for j in np.argsort(-sim[i]) if j != i and pop[j]][:5]
            nb[cx.names[rows[i]]] = [(cx.names[rows[j]], float(sim[i, j])) for j in order]
        out["neighbours"][which] = nb
    if labels is not None:
        full = out["neighbours"]["full"]
        lab = {}
        for name in full:
            try:
                lab[name] = labels(name)
            except Exception:
                lab[name] = None
        agree = [np.mean([lab.get(n) == lab[name] for n, _ in full[name]]) for name in full if lab.get(name)]
        names = [n for n in full if lab.get(n)]
        rng = np.random.default_rng(7)
        base = []
        for _ in range(200):
            perm = dict(zip(names, rng.permutation([lab[n] for n in names])))
            base.append(np.mean([np.mean([perm.get(n) == perm[name] for n, _ in full[name] if n in perm]) for name in names]))
        out["label_probe"] = {"champions": len(names), "neighbour_label_agreement": float(np.mean(agree)) if agree else None,
                              "permutation_mean": float(np.mean(base)), "permutation_q95": float(np.quantile(base, 0.95)),
                              "labels": lab}
    stab = []
    full = out["neighbours"]["full"]
    for name, nbs in full.items():
        mine = {n for n, _ in nbs}
        jacc = [len(mine & {n for n, _ in out["neighbours"][h][name]}) / len(mine | {n for n, _ in out["neighbours"][h][name]})
                for h in out["neighbours"] if h != "full" and name in out["neighbours"][h]]
        stab.append(float(np.mean(jacc)))
    out["neighbour_stability_jaccard"] = float(np.mean(stab)) if stab else None
    for g in range(len(GROUPS)):
        lane = sp.is_lane(g)
        rows, cols = cx.block(g)
        ix = np.ix_(rows, cols)
        C = sp.center(cx.table(g)[ix], lane)[0]
        U, s, Vt = sp.svd(C)
        R = C - sp.truncate(U, s, Vt, rank(g, 8))
        n = cx.cells(g)[ix]
        well = n >= WELL
        if lane:
            well &= np.triu(np.ones_like(well), 1)
        hv = np.stack([sp.center(cx.table(g, halves[h])[ix], lane)[0] for h in half_items])
        HR = np.stack([hv[i] - sp.truncate(*sp.svd(hv[i]), rank(g, 8)) for i in range(len(half_items))])
        idx = np.argwhere(well)
        if not len(idx):
            continue
        sd = np.sqrt(sp.noise_variance(n[well], cx.lam[g]))
        z = R[well] / sd
        for t in np.argsort(-np.abs(z))[:6]:
            i, j = idx[t]
            out["extremes"].append({"group": g, "group_name": group_name(g), "row": cx.names[rows[i]], "col": cx.names[cols[j]],
                                    "games": int(n[i, j]), "centered": float(C[i, j]), "k8": float(C[i, j] - R[i, j]),
                                    "residual": float(R[i, j]), "z": float(z[t]),
                                    "half_residuals": HR[:, i, j], "same_sign_halves": int(np.sum(np.sign(HR[:, i, j]) == np.sign(R[i, j])))})
        good = well & (np.abs(C) >= 0.05) & (np.abs(R) <= 0.2 * np.abs(C))
        for i, j in np.argwhere(good)[np.argsort(-np.abs(C[good]))][:3]:
            out.setdefault("captured", []).append({"group": g, "group_name": group_name(g), "row": cx.names[rows[i]],
                                                   "col": cx.names[cols[j]], "games": int(n[i, j]), "centered": float(C[i, j]),
                                                   "k8": float(C[i, j] - R[i, j])})
    return out


# ------------------------------------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4"))
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--redo", default="", help="comma-separated stages to recompute even if their JSON exists")
    ap.add_argument("--smoke", action="store_true", help="a quick run: 5%% halves with an early stop, 20 null draws")
    args = ap.parse_args()
    if os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        ap.error("set OPENBLAS_NUM_THREADS=1 first: OpenBLAS thread buffers would count against the memory hard check")
    t0 = time.time()
    m5 = args.out / ("m5_smoke" if args.smoke else "m5")
    log = tune.Log(m5 / "logs" / "svd.log")
    log(f"start: stages {args.stages}, redo {args.redo or 'none'}, smoke {args.smoke}")
    cx = Context(args, log)
    stage_dir = m5 / "stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    redo = set(filter(None, args.redo.split(",")))
    results = {}
    draws = 20 if args.smoke else DRAWS
    runners = {"structure": lambda: stage_structure(cx), "nulls": lambda: stage_nulls(cx, draws),
               "weighted": lambda: stage_weighted(cx), "predictive": lambda: stage_predictive(cx),
               "refits": lambda: stage_refits(cx, args.smoke), "halves": lambda: stage_halves(cx, args.smoke),
               "replication": lambda: stage_replication(cx, results["nulls"])}
    wanted = [st for st in STAGES if st in args.stages.split(",")]
    for st in STAGES:
        path = stage_dir / f"{st}.json"
        if st in wanted and (st in redo or not path.exists()):
            ts = time.time()
            before = len(cx.hard)
            results[st] = plain(runners[st]())
            results[st]["seconds"] = round(time.time() - ts, 1)
            results[st]["hard"] = plain(cx.hard[before:])
            path.write_text(json.dumps(results[st]), encoding="utf-8")
            log(f"stage {st} done in {results[st]['seconds']:.0f} s")
        elif path.exists():
            results[st] = json.loads(path.read_text(encoding="utf-8"))
            cx.hard += results[st].get("hard", [])
            log(f"stage {st} reused from {path}")
    r = {"hard": cx.hard, "sources": cx.data.sources, "lr3": {"key": cx.key, "theta_sha256": cx.record["theta_sha256"],
                                                              "validation": cx.record["validation"]},
         "train_games": len(cx.data.train.y), "validation_games": len(cx.data.validation.y),
         "constants": {"ks": KS, "half_keys": [hex(k) for k in HALF_KEYS], "draws": draws, "null_seed": NULL_SEED,
                       "thick": THICK, "well": WELL, "selected": SELECTED, "kappa_tau": KAPPA_TAU},
         "names": cx.names, "group_names": [group_name(g) for g in range(len(GROUPS))], "stages": results}
    finish(r, t0, FILES)
    q14.write(plain(r), m5 / "svd.json")
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    log(f"wrote {m5 / 'svd.json'}; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
