"""The blue-side offset and the engine's candidate model (docs/research/Q1.4_engine_model.md). Reads stored fits, exported
artifacts and the train and validation folds. Fits no model and reads no test-fold outcome.

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_4.m5_engine            # both parts, the artifact, outputs/q1_4/m5/engine/results.json and report.md
    python -m scripts.q1_4.m5_engine --report   # report.md from results.json, no data read

Run it after scripts/q1_4/plans/t.json. That plan's t_export stage writes outputs/models/index.json too, naming the model of
D-148, so this script has to run after any repeat of it.

Part 1, the offset. A game's forecast is sigmoid(alpha + d), with alpha blue's training log-odds on the server and d the draft
part, a sum of strengths, ally pairs and enemy pairs. alpha already contains the average draft's effect, so the training games
satisfy mean(y) = mean sigmoid(alpha) by construction, and any gap between mean(y) and mean sigmoid(alpha + d) there is the
average draft contribution. That is arithmetic, not evidence. What could come out otherwise, and is measured on validation:
the size and source of the average contribution, whether half-fold fits agree on it, whether each part has the right scale
(multiplier 1), whether it predicts the offset without reading an outcome, and whether it comes from the two teams' picks
depending on each other (reaction()) or from the sides preferring different champions.

A contribution in probability is d_k (sigmoid(alpha + d) - sigmoid(alpha)) / d. The parts add up to the forecast's exact
change, whatever order they are added in (the Aumann-Shapley value of a sum through a sigmoid).

Part 2, the candidate. It is M5.2F's exported strengths and shared tables, R dropped, plus one constant on every server's
baseline. Rules fixed before the first run on real data:
  - The constant is fitted on the validation games. Comparisons cross-fit it between two halves of them, as the slopes were.
  - The slope stays 1 if the 95% interval of the slope fitted beside the constant holds 1. Otherwise the fitted pair is used.
  - One constant serves every server and patch. Differences between them are reported and change nothing.
  - The candidate becomes the provisional engine model if it passes the gates of M5T §5.1, is not worse than the calibrated
    M5.2F or LR3 in §5.1's sense (delta = 0.1e-3), and its artifact passes every check that M5.2F's passed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import chi2

from scripts.p0.audit import table
from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check, finish
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5, m5_d, m5_t_eval, tune
from scripts.q1_4.m5_eval import CALIBRATION_KEY
from scripts.q1_4.m5_t_eval import SUPPORT_EDGES, gauged, model_gates, not_worse, scales, upper, with_tables
from scripts.q1_4.m5_t_split import fitted
from src import dataset, logistic, lowrank, splits
from src.engine import artifact, value
from src.evaluation import Stat, accuracy, auc, brier, calibration, combine, mean, reliability, sigmoid, subset_mean
from src.logistic import GROUP_BLOCK, GROUPS, ROLES, Layout

STUDY, MODELS = Path("outputs/q1_4/m5/t"), Path("outputs/models")
FILES = ("scripts/q1_4/m5_engine.py", "scripts/q1_4/m5_t_eval.py", "scripts/q1_4/m5_t_split.py", "src/evaluation.py", "src/logistic.py",
         "src/lowrank.py", "src/engine/artifact.py", "src/engine/value.py")
BLOCKS = ("strength", "ally", "lane", "cross_role")
BLOCK_NAMES = {"strength": "Champion-role strengths", "ally": "Allied synergies", "lane": "Lane matchups", "cross_role": "Cross-role enemy pairs"}
COLUMN_BLOCK = np.array(["strength"] * ROLES + list(GROUP_BLOCK))
ENEMY = [g for g, (_, _, enemy) in enumerate(GROUPS) if enemy]
ORIGINAL, SHARED, CANDIDATE, FALLBACK = "M5.2F, calibrated", "M5.2F without R", "M5.2F without R, with intercept", "LR3, calibrated"
ORIGINAL_A, FALLBACK_A, CANDIDATE_B = "M5.2F, slope and intercept", "LR3, slope and intercept", "M5.2F without R, slope and intercept"
VARIANTS = {ORIGINAL: ("M5.2F", False, True), SHARED: ("shared", False, False), CANDIDATE: ("shared", True, False), FALLBACK: ("LR3", False, True),
            ORIGINAL_A: ("M5.2F", True, True), FALLBACK_A: ("LR3", True, True), CANDIDATE_B: ("shared", True, True)}
PAIRED = ((CANDIDATE, ORIGINAL), (SHARED, ORIGINAL), (CANDIDATE, SHARED), (CANDIDATE, FALLBACK), (ORIGINAL, FALLBACK),
          (CANDIDATE, ORIGINAL_A), (CANDIDATE, FALLBACK_A), (CANDIDATE_B, CANDIDATE), (CANDIDATE_B, ORIGINAL), (CANDIDATE_B, FALLBACK))
RECORDED = {ORIGINAL: "M5.2F (calibrated)", FALLBACK: "LR3 (calibrated)"}
REPRODUCTION_LIMIT = 1e-8
TOP, ANSWERS, EXPOSED_GAMES, LISTED = 0, 10, 5_000, 12


# Draft contributions.

def parts(S: np.ndarray, T: np.ndarray, champ: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """(n, 5 + 25) signed contributions to blue's log-odds: each role's strengths, then each role pair's table."""
    out = np.zeros((len(patch), ROLES + len(GROUPS)))
    c, p = np.asarray(champ, dtype=np.intp), np.asarray(patch, dtype=np.intp)
    for s in range(value.N_SLOTS):
        out[:, s % ROLES] += (1.0 if s < ROLES else -1.0) * S[p, s % ROLES, c[:, s]]
    for i, j, g, sign in pair_terms():
        out[:, ROLES + g] += sign * T[g, c[:, i], c[:, j]]
    return out


def pair_terms() -> list[tuple[int, int, int, float]]:
    return value._pair_terms([{"first": artifact.ROLES[a], "second": artifact.ROLES[b], "enemy": e} for a, b, e in GROUPS])


def blocks(x: np.ndarray) -> np.ndarray:
    """(n, 4) the columns of parts() added up by block, in BLOCKS order."""
    return np.stack([x[:, COLUMN_BLOCK == b].sum(1) for b in BLOCKS], 1)


def per_log_odds(base: np.ndarray, d: np.ndarray) -> np.ndarray:
    """(sigmoid(base + d) - sigmoid(base)) / d, and the sigmoid's slope at base where d is about 0."""
    small = np.abs(d) < 1e-6
    p = sigmoid(base)
    return np.where(small, p * (1 - p), (sigmoid(base + d) - p) / np.where(small, 1.0, d))


def reaction(T: np.ndarray, champ: np.ndarray, stratum: np.ndarray, g: int) -> np.ndarray:
    """(n,) values whose mean is table g's average contribution minus what it would be if the two teams' picks were drawn
    independently from each side's own pick rates in the game's stratum. Per term it is t - E[t | first] - E[t | second] + E[t],
    which also makes the plain mean's influence values right for the product of estimated pick rates."""
    n_s = np.bincount(stratum)
    out = np.zeros(len(stratum))
    for i, j, h, sign in pair_terms():
        if h != g:
            continue
        first, second = (np.zeros((len(n_s), T.shape[1])) for _ in range(2))
        np.add.at(first, (stratum, champ[:, i]), 1.0)
        np.add.at(second, (stratum, champ[:, j]), 1.0)
        first, second = (a / np.maximum(n_s, 1)[:, None] for a in (first, second))
        by_first, by_second = second @ T[g].T, first @ T[g]
        whole = (first * by_first).sum(1)
        out += sign * (T[g][champ[:, i], champ[:, j]] - by_first[stratum, champ[:, i]] - by_second[stratum, champ[:, j]] + whole[stratum])
    return out


def leak_tables(champ: np.ndarray, patch: np.ndarray, a: artifact.Artifact, chunk: int = 1 << 19) -> tuple[np.ndarray, np.ndarray]:
    """(S, T) that ridge cells would take from an omitted constant of 1 log-odds: (games with the cell on blue's side - games
    on red's) / (games + 4 lambda), to first order and one cell at a time. Their average contribution is the share of a blue
    advantage that the draft part could have absorbed."""
    P, _, K = a.strength.shape
    S, T = np.zeros(P * ROLES * K), np.zeros((len(GROUPS), K * K))
    for lo in range(0, len(patch), chunk):
        c, p = champ[lo:lo + chunk].astype(np.intp), patch[lo:lo + chunk].astype(np.intp)
        for s in range(value.N_SLOTS):
            S += (1 if s < ROLES else -1) * np.bincount((p * ROLES + s % ROLES) * K + c[:, s], minlength=len(S))
        for i, j, g, sign in pair_terms():
            T[g] += sign * np.bincount(c[:, i] * K + c[:, j], minlength=K * K)
    T = T.reshape(len(GROUPS), K, K)
    for g in range(len(GROUPS)):
        if lowrank.is_lane(g):
            T[g] -= T[g].T.copy()
    pen = a.manifest["penalties"]
    return S.reshape(P, ROLES, K) / (a.strength_support + 4 * pen["strength"]), T / (a.support + 4 * np.asarray(pen["pair"])[:, None, None])


# The offset.

def constant(offset: np.ndarray, target: np.ndarray) -> Stat:
    """The a that makes the mean of sigmoid(offset + a) equal the mean of target, outcomes or probabilities."""
    return scales(np.ones((len(target), 1)), offset, target)[0]


def explained(base: np.ndarray, x: np.ndarray, y: np.ndarray, player: np.ndarray) -> dict:
    """The chain empirical rate, baseline, forecast, corrected forecast; each part's contribution in log-odds and in
    probability, whose intervals take the coefficients as given; and the offset that undoes the average draft beside the one
    that the outcomes give. Those two differ by these games' win rate minus their mean baseline whatever the drafts are, so
    their agreement checks the sample and not the explanation."""
    d = x.sum(1)
    b = blocks(x)
    in_points = b * per_log_odds(base, d)[:, None]
    q0, q1 = sigmoid(base), sigmoid(base + d)
    fit, predicted = constant(base + d, y), constant(base + d, q0)
    rows = {}
    for name, v, w in [*((name, b[:, k], in_points[:, k]) for k, name in enumerate(BLOCKS)), ("total", d, in_points.sum(1))]:
        rows[name] = {"log_odds": est(mean(v), player), "probability": est(mean(w), player), "sd_log_odds": float(v.std())}
    slope_at_mean = float(sigmoid(base.mean()) * (1 - sigmoid(base.mean())))
    return {"games": len(y), "blue_win_rate": est(mean(y), player), "mean_baseline": float(q0.mean()), "mean_forecast": float(q1.mean()),
            "mean_corrected": float(sigmoid(base + d + fit.value).mean()), "gap_baseline": est(mean(y - q0), player), "gap_forecast": est(mean(y - q1), player),
            "parts": rows, "total_if_the_sigmoid_were_linear": float(d.mean()) * slope_at_mean,
            "offset": {"fitted": est(fit, player), "predicted": est(predicted, player), "difference": est(combine((1.0, fit), (-1.0, predicted)), player)}}


def by_code(codes: np.ndarray, names: list, base: np.ndarray, d: np.ndarray, y: np.ndarray, player: np.ndarray, a: float) -> dict:
    """The offset per server or patch, the one its drafts predict, and what is left after the one constant a."""
    rows = []
    for k, name in enumerate(names):
        m = codes == k
        if not m.any():
            continue
        fit, predicted = constant(base[m] + d[m], y[m]), constant(base[m] + d[m], sigmoid(base[m]))
        rows.append({"name": name, "games": int(m.sum()), "blue_win_rate": float(y[m].mean()), "mean_baseline": float(sigmoid(base[m]).mean()),
                     "mean_forecast": float(sigmoid(base[m] + d[m]).mean()), "mean_draft": est(mean(d[m]), player[m]),
                     "offset": est(fit, player[m]), "predicted": est(predicted, player[m]), "left": fit.value - a})
    spread = {}
    for k, centre, df in (("one constant", lambda r: a, len(rows) - 1), ("each group's own prediction", lambda r: r["predicted"]["value"], len(rows))):
        q = float(sum(((r["offset"]["value"] - centre(r)) / r["offset"]["se"]) ** 2 for r in rows))
        spread[k] = {"chi2": q, "df": df, "p": float(chi2.sf(q, df))}
    return {"rows": rows, "spread": spread}


def lane_answers(T: np.ndarray, champ: np.ndarray, names: list[str]) -> dict:
    """Who gets the better lane matchup, from the picks alone. Per lane, how often it is red's, and how far the pairings are from
    side-symmetric: the mean over pairs {x, y} of (n_xy - n_yx)^2 / (n_xy + n_yx), 1 if either side is as likely to have x. For the top lane, the matchups
    that add most to red's side, with how often each side brings the better champion into the worse one, and each champion's
    average matchup by the side that plays it. Exploratory: added after the first run showed the top lane."""
    K, lanes = T.shape[1], []
    for g in range(ROLES):
        t = T[g][champ[:, g], champ[:, ROLES + g]]
        N = np.bincount(champ[:, g].astype(np.intp) * K + champ[:, ROLES + g], minlength=K * K).reshape(K, K).astype(np.float64)
        met = np.triu(N + N.T, 1) > 0
        lanes.append({"lane": artifact.ROLES[g], "asymmetry": float(((N - N.T)[met] ** 2 / (N + N.T)[met]).mean()), "red_better": float((t < 0).mean()), "blue_better": float((t > 0).mean()),
                      "red_better_by_0.1": float((t < -0.1).mean()), "blue_better_by_0.1": float((t > 0.1).mean())})
    N, t = np.bincount(champ[:, TOP].astype(np.intp) * K + champ[:, ROLES + TOP], minlength=K * K).reshape(K, K).astype(np.float64), T[TOP]
    red_answers, blue_answers = N / np.maximum(N.sum(1, keepdims=True), 1), N.T / np.maximum(N.T.sum(1, keepdims=True), 1)
    added = np.triu(t * (N - N.T) / N.sum(), 1)
    answers = []
    for flat in np.argsort(added, axis=None, kind="stable")[:ANSWERS]:
        x, y = (int(i) for i in np.unravel_index(flat, added.shape))
        if added[x, y] < 0:
            x, y = (x, y) if t[x, y] > 0 else (y, x)
            answers.append({"champion": names[x], "into": names[y], "effect": float(t[x, y]), "red_rate": float(red_answers[y, x]), "blue_rate": float(blue_answers[y, x]),
                            "red_games": int(N[y, x]), "blue_games": int(N[x, y]), "average_contribution": float(min(added[x, y], added[y, x]))})
    on_blue, on_red = (red_answers * t).sum(1), (blue_answers * t).sum(1)
    often = np.flatnonzero(np.minimum(N.sum(1), N.sum(0)) >= EXPOSED_GAMES)
    exposed = [{"champion": names[i], "games": int(N[i].sum() + N[:, i].sum()), "on_blue": float(on_blue[i]), "on_red": float(on_red[i])}
               for i in often[np.argsort(on_blue[often] - on_red[often], kind="stable")]]
    return {"lanes": lanes, "top_answers": answers, "top_exposure": exposed}


def multipliers(base: np.ndarray, x: np.ndarray, y: np.ndarray, player: np.ndarray) -> dict:
    """The factor the validation games put on each block, fitted together with a constant. A right-sized block has 1."""
    b = blocks(x)
    names = [k for k, name in enumerate(BLOCKS) if np.any(b[:, k])]
    out = scales(np.column_stack([np.ones(len(y)), b[:, names]]), base, y)
    return {"constant": est(out[0], player), **{BLOCKS[k]: est(s, player) for k, s in zip(names, out[1:])}}


def sources_of_enemy_part(T: np.ndarray, champ: np.ndarray, stratum: np.ndarray, x: np.ndarray, player: np.ndarray) -> dict:
    """The enemy tables' average contribution, split into the two teams' picks depending on each other and the rest, which
    comes from the sides picking different champions."""
    rows, whole, react = [], np.zeros(len(stratum)), np.zeros(len(stratum))
    for g in ENEMY:
        u, t = reaction(T, champ, stratum, g), x[:, ROLES + g]
        whole, react = whole + t, react + u
        rows.append({"table": m5_t_eval.group_name(g), "total": est(mean(t), player), "reaction": est(mean(u), player)})
    return {"tables": rows, "total": est(mean(whole), player), "reaction": est(mean(react), player), "side preferences": est(mean(whole - react), player)}


# The candidate.

def crossfit(base: np.ndarray, d: np.ndarray, y: np.ndarray, intercept: bool, slope: bool) -> tuple[np.ndarray, dict]:
    """base + a + b d with a and b, where asked for, fitted on the other half of the games, and the fits themselves."""
    def fit(m) -> tuple[float, float, list]:
        if not (intercept or slope):
            return 0.0, 1.0, []
        x = [np.ones(len(d[m]))] * intercept + [d[m]] * slope
        s = scales(np.column_stack(x), base[m] + (0.0 if slope else d[m]), y[m])
        return s[0].value if intercept else 0.0, s[-1].value if slope else 1.0, s
    half = splits.unit(np.arange(len(y)), CALIBRATION_KEY) < 0.5
    z, record = np.empty(len(y)), {}
    for name, m in (("fitted on A", half), ("fitted on B", ~half)):
        a, b, _ = fit(m)
        z[~m] = base[~m] + a + b * d[~m]
        record[name] = {"intercept": a, "slope": b}
    a, b, stats = fit(slice(None))
    return z, {**record, "in sample": {"intercept": a, "slope": b}, "stats": stats}


def scores(z: np.ndarray, y: np.ndarray, player: np.ndarray, thin: np.ndarray) -> dict:
    q = sigmoid(z)
    bins = reliability(q, y, m5_t_eval.BINS)
    gaps = [b["win_rate"] - b["mean_q"] for b in bins]

    def fit(m) -> dict:
        a, b = calibration(q[m], y[m])
        return {"intercept": est(a, player[m]), "slope": est(b, player[m])}
    loss = nll(z, y)
    return {"log_loss": float(loss.mean()), "accuracy": accuracy(q, y), "brier": float(brier(q, y).mean()), "auc": auc(q, y), **fit(slice(None)),
            "reliability": bins, "mean_gap": float(np.mean(gaps)), "largest_gap": max(gaps, key=abs), "bins_above": int(np.sum(np.array(gaps) > 0)),
            "thin": {"games": int(thin.sum()), "log_loss": float(loss[thin].mean()), "accuracy": accuracy(q[thin], y[thin]), "brier": float(brier(q[thin], y[thin]).mean()), **fit(thin)}}


def errors_by_support(halves: dict, n: np.ndarray, mu: np.ndarray, whole: tuple[np.ndarray, np.ndarray]) -> list[dict]:
    """By training games behind a pair: the sampling error of the full fit's tables, from the two half folds (half the RMS
    difference, if error variance falls as 1 / games), against the error the engine reports, (games / 4 + penalty)^-1/2."""
    groups = range(len(GROUPS))
    flat = lambda a: np.concatenate([upper(g, a[g]) for g in groups])
    games, shown = flat(n), flat(1 / (n / 4 + mu[:, None, None]))
    diff = {k: flat(halves["A"][k] - halves["B"][k]) for k in ("L", "T")}
    size = dict(zip(("L", "T"), (flat(a) for a in whole)))
    rows = []
    for lo, hi in zip(SUPPORT_EDGES[1:-1], SUPPORT_EDGES[2:]):
        k = (games >= lo) & (games < hi)
        if k.any():
            rows.append({"from": lo, "to": None if hi == np.inf else hi, "cells": int(k.sum()), "shown": float(np.sqrt(shown[k].mean())),
                         **{f"measured_{t}": float(np.sqrt(np.mean(diff[t][k] ** 2)) / 2) for t in diff}, **{f"rms_{t}": float(np.sqrt(np.mean(size[t][k] ** 2))) for t in size}})
    return rows


def candidate_manifest(parent: dict, a: float, b: float, cal: dict, metrics: dict, games: int) -> dict:
    """The parent's manifest with what the candidate changes. The baseline holds the corrected values, so a reader that knows
    nothing of the constant still scores correctly."""
    m = {k: v for k, v in parent.items() if k not in ("files", "manifest_sha256", "format", "version", "created_at")}
    alpha = np.asarray(parent["baseline"]["log_odds_by_server"], dtype=np.float64)
    m.update(model="M5.2F's strengths and shared pair structure, without its residual part, with a baseline constant", kind="pairwise",
             created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), status="provisional engine model, pending independent acceptance evaluation (OD-58)",
             derived_from={"version": parent["version"], "manifest_sha256": parent["manifest_sha256"], "refitted": False,
                           "change": "pairs.f32 is the parent's shared.f32; strength.f32 and both support files are the parent's, byte for byte",
                           "motivation": "an exploratory finding on the validation games (M5T R5) that dropping the residual part improves the forecast; the "
                                         "same games fitted the constant and judged the result"},
             baseline={"log_odds_by_server": (alpha + a).tolist(), "unknown_server": parent["baseline"]["unknown_server"] + a, "intercept": a,
                       "empirical_log_odds_by_server": alpha.tolist(),
                       "meaning": "blue's log-odds by server when the two drafts are even: the empirical log-odds plus the constant `intercept`, which is already "
                                  "added. The empirical values describe average drafts, and red's have been slightly better"},
             calibration={"slope": b, "intercept_in_baseline": a, "applies_to": "the slope multiplies the draft part; the intercept is part of the baseline",
                          "fitted_on": f"{games} validation games", "cross_fitted": cal},
             validation={**metrics, "note": "cross-fitted on the games that chose this model; not independent evidence"})
    m["penalties"] = {**parent["penalties"], "use": "a cell's approximate variance is 1 / (games / 4 + penalty). The penalties are those of the parent's residual "
                                                    "part, kept as a rule of thumb for the error of a pair (docs/research/Q1.4_engine_model.md, section 3)"}
    m["training"] = {**parent["training"], "derived_by": "scripts/q1_4/m5_engine.py", "derived_at_commit": m5_t_eval.git_commit()}
    return m


def verify(name: str, folder: Path, theta: np.ndarray, layout: Layout, engine_base: np.ndarray, slope: float, va, rows: np.ndarray) -> dict:
    """m5_t_eval.verify_artifact, which M5.2F's artifact passed, on a model given by its coefficients and engine baseline."""
    base = SimpleNamespace(counts=SimpleNamespace(alpha=engine_base), layout=layout)
    study = SimpleNamespace(sc=SimpleNamespace(s=SimpleNamespace(base=base)))
    return m5_t_eval.verify_artifact(SimpleNamespace(data=SimpleNamespace(validation=va)), {"study": study, "theta": {name: theta}}, name, folder, slope, rows)


# The run.

def shared_model(store: tune.Store, key: str, layout: Layout, seen: np.ndarray, cc: np.ndarray) -> dict:
    """A stored hybrid fit in the engine's gauge: its strengths S, shared tables L and whole tables T, float64."""
    spec, phi = fitted(store, key, layout, seen)
    L, R = (gauged(layout, t, cc) for t in lowrank.decompose(spec, phi))
    S = logistic.gauge_fix(layout, lowrank.theta(spec, phi), cc)[:layout.strength_size].reshape(layout.patches, ROLES, layout.champions)
    return {"S": S, "L": L, "T": L + R}


def run(out: Path) -> dict:
    t0, hard = time.time(), []
    versions = json.loads((STUDY / "t8_export.json").read_text(encoding="utf-8"))["stages"]["t_export"]["versions"]
    recorded = json.loads((STUDY / "t6_evaluate.json").read_text(encoding="utf-8"))["stages"]["t_evaluate"]
    key = json.loads((STUDY / "t3_tune.json").read_text(encoding="utf-8"))["stages"]["t_tune"]["final"]["key"]
    original, fallback = artifact.load(MODELS / versions["M5.2F"]), artifact.load(MODELS / versions["LR3"])
    before = {v: m["manifest_sha256"] for v, m in ((versions["M5.2F"], original.manifest), (versions["LR3"], fallback.manifest))}
    man = original.manifest
    layout = Layout(len(man["patches"]), len(man["champions"]))
    n = original.support.astype(np.float64)
    cc = np.concatenate([original.strength_support.astype(np.float64).ravel(), *((np.triu(n[g], 1) if lowrank.is_lane(g) else n[g]).ravel() for g in range(len(GROUPS)))])
    seen = original.strength_support.sum(0) > 0
    whole = shared_model(tune.Store(STUDY / "fits" / "full"), key, layout, seen, cc)
    halves = {side: shared_model(tune.Store(STUDY / "fits" / f"full_{side}"), key, layout, seen, cc) for side in "AB"}
    gap = max(float(np.abs(whole[k] - getattr(original, f)).max()) for k, f in (("S", "strength"), ("L", "shared"), ("T", "pairs")))
    hard.append(check("the stored fit against M5.2F's artifact, largest table difference", gap, "at most 1e-6", ok=gap <= 1e-6))

    data = q14.load(dataset.ROOT, json.loads(q14.SELECTION.read_text(encoding="utf-8")))
    hard.extend(data.hard)
    va, player, y = data.validation, data.player, data.validation.y
    alpha = np.asarray(man["baseline"]["log_odds_by_server"])
    base, stratum = alpha[va.platform], va.platform.astype(np.intp) * layout.patches + va.patch
    tables = {"M5.2F": (original.strength, original.pairs), "shared": (original.strength, original.shared), "LR3": (fallback.strength, fallback.pairs)}
    tables = {k: tuple(t.astype(np.float64) for t in v) for k, v in tables.items()}
    tables["M5.2F, slope applied"] = tuple(man["calibration"]["slope"] * t for t in tables["M5.2F"])
    tables["LR3, slope applied"] = tuple(fallback.manifest["calibration"]["slope"] * t for t in tables["LR3"])

    offset = {}
    for name in ("shared", "M5.2F, slope applied", "LR3, slope applied"):
        x = parts(*tables[name], va.champ, va.patch)
        offset[name] = explained(base, x, y, player)
        if name == "shared":
            draft, a_all = x.sum(1), offset[name]["offset"]["fitted"]["value"]
            offset[name].update(multipliers=multipliers(base, x, y, player), enemy=sources_of_enemy_part(tables[name][1], va.champ.astype(np.intp), stratum, x, player),
                                lane_answers=lane_answers(tables[name][1], va.champ, [c["name"] for c in man["champions"]]),
                                roles={r: est(mean(x[:, k]), player) for k, r in enumerate(artifact.ROLES)},
                                servers=by_code(va.platform, man["servers"], base, draft, y, player, a_all),
                                patches=by_code(va.patch, man["patches"], base, draft, y, player, a_all))
            team = {side: sum(tables[name][1][g, va.champ[:, i], va.champ[:, j]] for i, j, g, sign in pair_terms() if not GROUPS[g][2] and (i < ROLES) == (side == "blue"))
                    for side in ("blue", "red")}
            offset[name]["ally_by_team"] = {side: est(mean(v), player) for side, v in team.items()}
    offset["half folds"] = {side: dict(zip((*BLOCKS, "total"), (lambda b: [*b.mean(0).tolist(), float(b.sum(1).mean())])(blocks(parts(h["S"], h["L"], va.champ, va.patch)))))
                            for side, h in halves.items()}
    leak = blocks(parts(*leak_tables(data.train.champ, data.train.patch, original), va.champ, va.patch)).mean(0)
    offset["absorbed share"] = {**dict(zip(BLOCKS, leak.tolist())), "total": float(leak.sum())}

    tr, sums, d_train = data.train, np.zeros(ROLES + len(GROUPS)), np.empty(len(data.train.y))
    for lo in range(0, len(tr.y), 1 << 19):
        x = parts(*tables["shared"], tr.champ[lo:lo + (1 << 19)], tr.patch[lo:lo + (1 << 19)])
        sums += x.sum(0)
        d_train[lo:lo + (1 << 19)] = x.sum(1)
    base_train = alpha[tr.platform]
    by_block = {b: float(sums[COLUMN_BLOCK == b].sum() / len(tr.y)) for b in BLOCKS}
    offset["train"] = {"games": len(tr.y), "blue_win_rate": float(tr.y.mean()), "mean_baseline": float(sigmoid(base_train).mean()),
                       "mean_forecast": float(sigmoid(base_train + d_train).mean()), "parts": {**by_block, "total": float(d_train.mean())},
                       "offset": counting.calibrate(np.ones(len(tr.y)), base_train + d_train, tr.y)}
    drift = abs(offset["train"]["blue_win_rate"] - offset["train"]["mean_baseline"])
    hard.append(check("training games: blue's win rate against the mean baseline (the identity of part 1)", drift, "at most 1e-5", ok=drift <= 1e-5))
    del base_train, d_train, x

    med = np.empty(len(y))
    for lo in range(0, len(y), 1 << 16):
        c = va.champ[lo:lo + (1 << 16)].astype(np.intp)
        med[lo:lo + (1 << 16)] = np.median(np.stack([original.support[g, c[:, i], c[:, j]] for i, j, g, _ in pair_terms()], 1), axis=1)
    edge = float(np.quantile(med, 0.25))
    hard.append(check("thin quartile's edge, against t_evaluate's", edge, recorded["strata"]["quartile_edges"][0]))
    thin = med <= edge
    drafts = {k: parts(*tables[k], va.champ, va.patch).sum(1) for k in ("M5.2F", "shared", "LR3")}
    models, loss, fits, z = {}, {}, {}, {}
    for name, (k, with_a, with_b) in VARIANTS.items():
        z[name], fits[name] = crossfit(base, drafts[k], y, with_a, with_b)
        models[name], loss[name] = scores(z[name], y, player, thin), nll(z[name], y)
        stats = fits[name].pop("stats")
        fits[name]["intervals"] = dict(zip(["intercept"] * with_a + ["slope"] * with_b, (est(s, player) for s in stats)))
    for name, was in RECORDED.items():
        diff = abs(models[name]["log_loss"] - recorded["models"][was]["validation_log_loss"])
        hard.append(check(f"{name}: validation loss against t_evaluate's", diff, f"at most {REPRODUCTION_LIMIT:g}", ok=diff <= REPRODUCTION_LIMIT))
    paired = {f"{p} - {q}": {"all": est(mean(loss[q] - loss[p]), player), "thin": est(subset_mean(loss[q] - loss[p], thin), player)} for p, q in PAIRED}
    joint = fits[CANDIDATE_B]
    needs_slope = not joint["intervals"]["slope"]["low"] <= 1 <= joint["intervals"]["slope"]["high"]
    chosen = CANDIDATE_B if needs_slope else CANDIDATE
    a, b = (fits[chosen]["in sample"][k] for k in ("intercept", "slope"))
    parent_ok = recorded["gates"]["M5.2F"]["ok"]
    gates = model_gates(sigmoid(z[chosen]), y, player, thin, [] if parent_ok["interior optimum"] else ["parent"], parent_ok["convergence"])

    theta = with_tables(layout, whole["L"])
    theta[:layout.strength_size] = whole["S"].ravel()
    digest = m5.vector_sha(np.concatenate([theta, [a, b]]))[:8]
    m = candidate_manifest(man, a, b, {k: fits[chosen][k] for k in ("fitted on A", "fitted on B", "in sample")},
                           {k: models[chosen][k] for k in ("log_loss", "accuracy", "brier", "auc", "intercept", "slope")}, len(y))
    m["version"] = f"m52f-shared-{man['patches'][0].replace('.', '')}-{man['patches'][-1].replace('.', '')}-{digest}"
    rows = np.sort(np.random.default_rng(0).choice(len(y), m5_t_eval.PARITY_DRAFTS, replace=False))
    pick = rows[np.unique(np.linspace(0, len(rows) - 1, m5_t_eval.VECTORS).astype(int))]
    scored = logistic.logits(layout, logistic.BLOCKS, b * theta, va.champ[pick], va.patch[pick], base[pick] + a, 1)
    vectors = {"picks": va.champ[pick].tolist(), "patch": va.patch[pick].tolist(), "server": va.platform[pick].tolist(), "log_odds": scored.tolist(),
               "note": "calibrated log-odds for blue from the training code; picks from blue top to blue support, then red"}
    folder = artifact.save(MODELS, m, {"strength": original.strength, "pairs": original.shared, "strength_support": original.strength_support, "support": original.support}, vectors)
    made = artifact.load(folder)
    ver = verify(CANDIDATE, folder, theta, layout, alpha + a, b, va, rows)
    hard.extend(ver["checks"])
    files, theirs = made.manifest["files"], man["files"]
    same = {"strength": "strength", "pairs": "shared", "strength_support": "strength_support", "support": "support"}
    hard.append(check("the candidate's arrays are M5.2F's exported ones, by SHA-256", [files[k]["sha256"] for k in same], [theirs[v]["sha256"] for v in same.values()]))
    hard.append(check("M5.2F's and LR3's artifacts are unchanged", {v: artifact.load(MODELS / v).manifest["manifest_sha256"] for v in before}, before))
    speed = {"M5.2F (its own record)": json.loads((STUDY / "t8_export.json").read_text(encoding="utf-8"))["stages"]["t_export"]["artifacts"]["M5.2F"]["speed"], "candidate": ver["speed"]}

    accepted = {"gates of §5.1": gates["passed"], "not worse than the calibrated M5.2F": not_worse(paired[f"{chosen} - {ORIGINAL}"]["all"]),
                "not worse than LR3": not_worse(paired[f"{chosen} - {FALLBACK}"]["all"]), "artifact checks": ver["passed"]}
    r = {"versions": {**versions, "candidate": m["version"]}, "offset": offset, "variants": models, "fits": fits, "paired": paired, "gates": gates,
         "slope_needed": needs_slope, "constants": {"intercept": a, "slope": b}, "accepted": accepted, "artifact": {k: v for k, v in ver.items() if k != "checks"},
         "speed": speed, "errors_by_support": errors_by_support(halves, n, np.asarray(man["penalties"]["pair"]), (whole["L"], whole["T"])),
         "sources": data.sources, "hard": hard}
    finish(r, t0, FILES)
    ok = all(accepted.values()) and all(c["ok"] for c in r["hard"])
    r["provisional_engine_model"] = m["version"] if ok else None
    if ok:
        artifact.write_index(MODELS, m["version"], versions["LR3"])
    r = m5_d._plain(r)
    out.mkdir(parents=True, exist_ok=True)
    m5._write(out / "results.json", r)
    return r


# The report.

def ci(e: dict, k: float = 1.0, digits: int = 4) -> str:
    return f"{k * e['value']:+.{digits}f} [{k * e['low']:+.{digits}f}, {k * e['high']:+.{digits}f}]"


def report(r: dict) -> str:
    o, main = r["offset"], r["offset"]["shared"]
    pct = lambda v: f"{100 * v:.3f}%"
    out = ["# The blue-side offset and the engine's candidate model", "",
           "Rendered by `python -m scripts.q1_4.m5_engine --report` from `results.json`. Log-odds are for blue. Intervals are player-clustered, 95%.", "",
           "## 1. The offset", "", "### Mean probabilities", ""]
    chain = [[k, v["games"], pct(v["blue_win_rate"]["value"]), pct(v["mean_baseline"]), pct(v["mean_forecast"]), pct(v["mean_corrected"]), ci(v["gap_baseline"], 100, 3), ci(v["gap_forecast"], 100, 3)]
             for k, v in o.items() if "offset" in v and k != "train"]
    t = o["train"]
    chain.append(["shared, training games", t["games"], pct(t["blue_win_rate"]), pct(t["mean_baseline"]), pct(t["mean_forecast"]), "", f"{100 * (t['blue_win_rate'] - t['mean_baseline']):+.3f}", f"{100 * (t['blue_win_rate'] - t['mean_forecast']):+.3f}"])
    out += [table(["Model", "Games", "Blue wins", "Baseline", "With the draft", "With the constant", "Wins - baseline, points", "Wins - forecast, points"], chain), "",
            "### Average contribution to blue's log-odds and win probability", ""]
    for name in ("shared", "M5.2F, slope applied", "LR3, slope applied"):
        p = o[name]["parts"]
        extra = [f"{t['parts'][b]:+.4f}" for b in (*BLOCKS, "total")] if name == "shared" else [""] * 5
        half = [f"{o['half folds']['A'][b]:+.4f} / {o['half folds']['B'][b]:+.4f}" for b in (*BLOCKS, "total")] if name == "shared" else [""] * 5
        out += [f"**{name}**", "", table(["Part", "Log-odds", "Win probability, points", "SD over games, log-odds", "Training games", "Half-fold fits A / B"],
                                         [[BLOCK_NAMES.get(b, "Total"), ci(p[b]["log_odds"]), ci(p[b]["probability"], 100, 3), f"{p[b]['sd_log_odds']:.3f}", e, h] for b, e, h in zip((*BLOCKS, "total"), extra, half)]), ""]
    out += [f"With a linear sigmoid the total would be {100 * main['total_if_the_sigmoid_were_linear']:+.3f} points.", "", "### The offset, predicted and fitted (log-odds)", "",
            table(["Model", "Fitted on outcomes", "Undoes the average draft", "Fitted - that (win rate against baseline)"], [[k, *(ci(o[k]["offset"][q]) for q in ("fitted", "predicted", "difference"))] for k in ("shared", "M5.2F, slope applied", "LR3, slope applied")]),
            "", f"Fitted on the {t['games']:,} training games instead: {t['offset']:+.4f}.", "", "### Multiplier of each part, fitted together", "",
            table(["Part", "Multiplier"], [[BLOCK_NAMES.get(k, k), ci(v, 1, 3)] for k, v in main["multipliers"].items()]), "",
            "### Enemy pairs: the teams' picks depending on each other, against side preferences", ""]
    e = main["enemy"]
    out += [table(["Table", "Average contribution, log-odds", "Of it, from dependent picks"], [[x["table"], ci(x["total"]), ci(x["reaction"])] for x in e["tables"]] + [["All enemy tables", ci(e["total"]), ci(e["reaction"])]]), "",
            f"From side preferences: {ci(e['side preferences'])}. Strata are server and patch.", "",
            "### Who gets the better lane matchup, from the picks alone (exploratory, added after the first run)", "",
            table(["Lane", "Asymmetry of the pairings, 1 if none", "Red's matchup is better", "Blue's is better", "Red's by over 0.1 log-odds", "Blue's by over 0.1"],
                  [[x["lane"], f"{x['asymmetry']:.2f}", *(f"{100 * x[k]:.2f}%" for k in ("red_better", "blue_better", "red_better_by_0.1", "blue_better_by_0.1"))] for x in main["lane_answers"]["lanes"]]), "",
            table(["Top lane", "Effect, log-odds", "Red brings it into blue's", "Blue brings it into red's", "Games", "Average contribution"],
                  [[f"{x['champion']} into {x['into']}", f"{x['effect']:+.3f}", f"{100 * x['red_rate']:.2f}%", f"{100 * x['blue_rate']:.2f}%", f"{x['red_games']:,} and {x['blue_games']:,}", f"{x['average_contribution']:+.5f}"]
                   for x in main["lane_answers"]["top_answers"]]), "",
            f"A champion's average top-lane matchup by the side that plays it, log-odds for its own team, champions with at least {EXPOSED_GAMES:,} validation games on each side, the {LISTED} with the largest gaps:", "",
            table(["Champion", "Games", "On blue", "On red", "Blue - red"], [[x["champion"], x["games"], f"{x['on_blue']:+.3f}", f"{x['on_red']:+.3f}", f"{x['on_blue'] - x['on_red']:+.3f}"] for x in main["lane_answers"]["top_exposure"][:LISTED]]), "",
            table(["Strength by role, blue - red", "Log-odds"], [[k, ci(v)] for k, v in main["roles"].items()]), "",
            "Average ally pair sum: " + ", ".join(f"{k} {ci(v)}" for k, v in main["ally_by_team"].items()) + ".", "",
            "Share of an omitted blue advantage that the draft part could have absorbed in training: " + ", ".join(f"{BLOCK_NAMES.get(k, k)} {100 * v:.2f}%" for k, v in o["absorbed share"].items()) + ".", ""]
    for label in ("servers", "patches"):
        g = main[label]
        out += [f"### By {label[:-1] if label == 'servers' else 'patch'}", "",
                table(["", "Games", "Blue wins", "Baseline", "Forecast", "Average draft, log-odds", "Offset fitted", "Offset predicted", "Left after the constant"],
                      [[x["name"], x["games"], pct(x["blue_win_rate"]), pct(x["mean_baseline"]), pct(x["mean_forecast"]), ci(x["mean_draft"]), ci(x["offset"]), f"{x['predicted']['value']:+.4f}", f"{x['left']:+.4f}"] for x in g["rows"]]), "",
                " ".join(f"Around {k}: chi-square {v['chi2']:.1f} on {v['df']} degrees of freedom, p = {v['p']:.3f}." for k, v in g["spread"].items()), ""]
    order = list(VARIANTS)
    v = r["variants"]
    out += ["## 2. The candidate", "", "Constants are cross-fitted between two halves of the validation games.", "",
            table(["Model", "Log loss", "Accuracy", "Brier", "AUC", "Calibration slope", "Calibration intercept"],
                  [[k, f"{v[k]['log_loss']:.6f}", f"{100 * v[k]['accuracy']:.3f}%", f"{v[k]['brier']:.6f}", f"{v[k]['auc']:.5f}", ci(v[k]["slope"], 1, 3), ci(v[k]["intercept"])] for k in order]), "",
            "### Reliability in 20 equal-count bins, win rate minus forecast in points", "",
            table(["Model", "Mean", "Largest", "Bins above the forecast"], [[k, f"{100 * v[k]['mean_gap']:+.3f}", f"{100 * v[k]['largest_gap']:+.2f}", v[k]["bins_above"]] for k in order]), "",
            table(["Bin", "Forecast", *(k for k in order[:4])], [[i + 1, pct(v[CANDIDATE]["reliability"][i]["mean_q"]), *(f"{100 * (v[k]['reliability'][i]['win_rate'] - v[k]['reliability'][i]['mean_q']):+.2f}" for k in order[:4])] for i in range(m5_t_eval.BINS)]), "",
            f"### The quarter of games with the least-played pairs ({v[CANDIDATE]['thin']['games']:,} games)", "",
            table(["Model", "Log loss", "Accuracy", "Brier", "Calibration slope", "Calibration intercept"],
                  [[k, f"{v[k]['thin']['log_loss']:.6f}", f"{100 * v[k]['thin']['accuracy']:.3f}%", f"{v[k]['thin']['brier']:.6f}", ci(v[k]["thin"]["slope"], 1, 3), ci(v[k]["thin"]["intercept"])] for k in order]), "",
            "### Paired differences in log loss, nats x 1e-3, positive when the first is better", "",
            table(["Comparison", "All games", "Least-played quarter"], [[k, ci(x["all"], 1e3, 3), ci(x["thin"], 1e3, 3)] for k, x in r["paired"].items()]), "",
            "### Constants", "", table(["Model", "Fitted on A", "Fitted on B", "All validation games", "95% intervals"],
                                       [[k, *(f"{f[p]['intercept']:+.4f}, {f[p]['slope']:.4f}" for p in ("fitted on A", "fitted on B", "in sample")), "; ".join(f"{q} {ci(x)}" for q, x in f["intervals"].items())] for k, f in r["fits"].items()]), "",
            f"Slope correction needed: {'yes' if r['slope_needed'] else 'no'}. The artifact uses intercept {r['constants']['intercept']:+.6f} and slope {r['constants']['slope']:g}.", "",
            "### Rules", "", table(["Rule", "Passed"], [[k, "yes" if x else "no"] for k, x in {**r["gates"]["ok"], **r["accepted"]}.items()]), "",
            f"Provisional engine model: `{r['provisional_engine_model']}`.", "", "### Artifact", "",
            table(["Check", "Value", "Limit", "Passed"], [[c["check"], c["value"] if not isinstance(c["value"], float) else f"{c['value']:.3g}", c["expected"], "yes" if c["ok"] else "no"] for c in r["hard"] if c["check"].startswith("artifact ")]), "",
            table(["Milliseconds, median (95th percentile)", *r["speed"]], [[k, *(f"{s[k]['median_ms']:.3f} ({s[k]['p95_ms']:.3f})" for s in r["speed"].values())] for k in r["speed"]["candidate"]]), "",
            "## 3. The error shown for a pair", "", "Sampling error of a pair effect, log-odds: half the RMS difference between the two half-fold fits, against the formula the engine uses.", "",
            table(["Training games", "Pairs", "Engine's formula", "Measured, shared part", "Measured, whole pair", "RMS effect, shared part", "RMS effect, whole pair"],
                  [[f"{x['from']:,} to {x['to'] - 1:,}" if x["to"] else f"{x['from']:,} or more", x["cells"], *(f"{x[k]:.4f}" for k in ("shown", "measured_L", "measured_T", "rms_L", "rms_T"))] for x in r["errors_by_support"]]), "",
            "## 4. The run", "", f"{sum(c['ok'] for c in r['hard'])} of {len(r['hard'])} hard checks pass. {r['run']['seconds']:.0f} s, peak {r['run']['memory'].get('peak_private_mb')} MB of private memory.", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_4/m5/engine"))
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if not args.report and os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise SystemExit("set OPENBLAS_NUM_THREADS=1 first (scripts/q1_4/logistic.py says why)")
    r = json.loads((args.out / "results.json").read_text(encoding="utf-8")) if args.report else run(args.out)
    (args.out / "report.md").write_text(report(r), encoding="utf-8")
    failed = [c for c in r["hard"] if not c["ok"]]
    print(f"wrote {args.out / 'report.md'}; provisional engine model: {r['provisional_engine_model']}; failed hard checks: {failed}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
