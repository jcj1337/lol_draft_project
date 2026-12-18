"""The Q1.3 benchmark run (OD-11): the feasibility counting models on the real data under the Q1.3
protocol, with exact leave-ten-players-out evaluation (docs/research/Q1.3.md, benchmark report).

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_3.benchmark --dry-run --out <dir>   # a full-scale rehearsal: freeze and run with every
                                                             # test-fold outcome replaced by a coin flip at load
    python -m scripts.q1_3.benchmark --freeze                # tune on validation, check exact removal against
                                                             # refits, write the frozen plan
    python -m scripts.q1_3.benchmark                         # the scoring run, once
    python -m scripts.q1_3.benchmark --report                # benchmark.md from benchmark.json, no data read

The freeze loads coin flips in place of test-fold outcomes too, so nothing it records can depend on
them. It writes benchmark_plan.json: the two configurations, the priors and slopes tuned on
validation, fingerprints of the fitted counts, every evaluation with its criterion, H1.1's verdict
rule, the keys and the hashes of the code, this file included. It adds the evaluations to
test_plan.json with the plan's SHA-256.

The scoring run reads test-fold outcomes only after every gate passes: the plan and the code match
their hashes, the arrays match the P0 manifest, the test log holds no benchmark evaluation yet, a
refit of the primary models with the real outcomes reproduces the frozen counts and slopes (which
the freeze fitted without them), and the swap and label-invariance checks, which read no outcome,
pass. Each evaluation is then appended to test_log.jsonl with the hashes of the configurations it
used, and the results so far are saved after each section.

Per-game losses are computed from log-odds, log(1 + exp(-z)) for a blue win, so that the tiny
differences between a model and its refits keep their precision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.p0.build import REPO, code_version, peak_memory_mb, sha256
from scripts.q1_3 import counting
from scripts.q1_3.counting import CLASSES, SLOTS, TERM_CLASS, TERM_I, TERM_J, Model
from scripts.q1_3.splits import sources
from src import dataset, selection, splits
from src.evaluation import (EPSILON, Stat, Z95, auc, calibration, combine, estimate, head, leak_bracket, log_test_evaluation,
                            mean, permuted, ratio, read_test_log, relabelled, reliability, rho_range, slope, spread,
                            subset_mean, swap_violation)
from src.splits import RESERVE_KEYS, RESERVE_SHARE, TEST, VALIDATION

S, SP = "count_strength", "count_pairs"
FAMILIES = {S: False, SP: True}
RELABEL_KEY, PERMUTE_KEY, FREEZE_KEY, DRY_KEY, SPOT_KEY, SAMPLE_KEY = 0x7E57, 0x9E4A, 0xF2EE, 0xD27, 0x5B07, 0x1A7
SWAP_GAMES, INVARIANCE_GAMES, SPOT_RANDOM, SPOT_HEAVY, SPOT_POOL = 10_000, 100_000, 8, 2, 2_000
CHUNK = 4_000
SWAP_TOLERANCE = SPOT_TOLERANCE = 1e-9
STAND_IN_SHORT = 165_314
LONG_GAME = 1_200
K_BINS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3+", 3, SLOTS))
SHARED_KINDS = ("teammates here and there", "teammates here, opponents there", "opponents here and there",
                "opponents here, teammates there")
DUO_BINS = (("0", 0, 0), ("1-4", 1, 4), ("5-19", 5, 19), ("20+", 20, 10**9))
MEMORY_LIMIT_MB = 1_500
FROZEN_FILES = ("scripts/q1_3/counting.py", "scripts/q1_3/benchmark.py", "src/splits.py", "src/evaluation.py",
                "src/selection.py", "src/dataset.py")
READ = ("duration", "rowid", "player", "player_hash", "platform", "crawled_from", "patch", "blue_win", "champ")

COMMON = {
    "code": "scripts/q1_3/counting.py",
    "strength": "one cell per (patch, role, champion), both sides pooled; S = logit((w + m/2) / (n + m))",
    "priors": list(counting.PRIORS),
    "tuning": "the prior with the lowest log loss on the design's validation games; designs other than primary, "
              "single_source_primary, the permutation and the relabelled refit reuse the primary prior",
    "context": "alpha = logit of blue's win rate per server on the design's training games; servers with fewer than "
               "1,000 training games use the pooled rate (the side-and-server baseline q_0, D-024)",
    "calibration": "q = sigmoid(alpha[server] + s h); s maximizes the likelihood on the design's validation games",
}
CONFIGS = {
    S: {"family": S, "version": 1, **COMMON},
    SP: {"family": SP, "version": 1, **COMMON,
         "pairs": "25 role-pair groups per patch (5 lanes, 10 cross-role enemy pairs, 10 ally pairs); residual "
                  "shrink (w - n e) / n / (e (1 - e)) with e = sigmoid(S_i -/+ S_j)",
         "tau2": f"per group, method of moments over cells with at least {counting.MIN_TAU_GAMES} training games, "
                 f"floor {counting.TAU_FLOOR}",
         "shrinkage": f"n / (n + {counting.NOISE} / tau2)"},
}
EXACT = ("Exact leave-ten-players-out: each test game's 10 strength and 45 pair cells are recounted without every "
         "training game that holds any of its ten ids, each such game once, all of its slots. The prior, tau2, "
         "alpha and the slope keep the full model's values.")
H1_1_RULE = ("Supported if the lower 95% bound of R_low (the widened leave-players-out bracket, slopes averaged over "
             "three keys) is at least 0.5 and the lower 95% bound of R_exact is at least 0.5. Refuted if the upper "
             "95% bound of R_high is below 0.5 and the upper 95% bound of R_exact is below 0.5. Otherwise unresolved. "
             "R is a ratio of pair gains, so either verdict also needs the lower 95% bound of G_pair above zero. "
             "L, R and Delta_new from the bracket stay exploratory (OD-13 as approved 2026-12-18).")
EVALUATIONS = [
    {"id": "benchmark_swap_antisymmetry", "design": "primary", "scored_on": f"{SWAP_GAMES:,} test games, outcomes not read",
     "families": [S, SP], "measures": "swap_violation; a gate", "criterion": f"below {SWAP_TOLERANCE}"},
    {"id": "benchmark_label_invariance", "design": "primary, leave_players_out (first key), exact removal",
     "scored_on": f"none; predictions on the test fold and exact shifts on {INVARIANCE_GAMES:,} test games are compared",
     "families": [S, SP], "measures": "largest change in any prediction or shift; a gate", "criterion": "exactly zero"},
    {"id": "benchmark_primary", "design": "primary", "scored_on": "test fold", "families": [S, SP],
     "measures": "Delta against the side-and-server baseline and the constant, G_pair, calibration, reliability, "
                 "spread, accuracy, Brier, AUC; Delta and G_pair per patch, server and duration band"},
    {"id": "benchmark_conventional_drafts", "design": "primary", "scored_on": "test games with no rare-role pick",
     "families": [S, SP], "measures": "Delta_conv, Delta - Delta_conv, the rare-role games' share of the total gain, "
                                     "G_pair on conventional drafts; H1.7's criterion read as a benchmark, not a verdict"},
    {"id": "benchmark_short_games", "design": "primary", "scored_on": "the games the 15-minute rule removes",
     "families": [S, SP], "measures": "Delta_short, G_pair_short and the sensitivity s (Delta_short - Delta_kept)"},
    {"id": "benchmark_leave_players_out", "design": "leave_players_out under each of RESERVE_KEYS",
     "scored_on": "test fold, paired with primary; also its Diamond+-crawled games", "families": [S, SP],
     "measures": "directly measured: slope and intercept of d on k, mean d by k, term-level contrasts per pair class, "
                 "per key and averaged; exploratory: L, R, Delta_new from the widened rho bracket"},
    {"id": "benchmark_exact_ltpo", "design": "primary", "scored_on": "test fold, and its Diamond+-crawled games",
     "families": [S, SP], "measures": f"{EXACT} L_exact, R_exact, Delta_new; the multiset and per-id variants; "
                                     "the leak per class; shared training games by relation; the comparison with the "
                                     "regression; H1.1's verdict", "criterion": H1_1_RULE},
    {"id": "benchmark_single_source", "design": "single_source_primary (tuned) and single_source_leave_players_out "
     "under each key", "scored_on": "Diamond+-crawled test games", "families": [S, SP],
     "measures": "G_pair, the leave-players-out readout and exact removal inside one id namespace, beside the "
                 "all-source readouts on the same games"},
    {"id": "benchmark_leave_one_server_out", "design": "without_S and matched_S for S in KR, EUW1, VN2, NA1",
     "scored_on": "the test games of S", "families": [S, SP],
     "measures": "Delta and G_pair under both fits, R_S = G_pair(without) / G_pair(matched), pooled by test games; "
                 "transfer to a new population, no verdict"},
    {"id": "benchmark_permutation", "design": "primary with outcomes permuted within each server across the selection, "
     "tuned", "scored_on": "test fold", "families": [S, SP], "measures": "Delta",
     "criterion": f"95% upper bound below EPSILON / 10 = {EPSILON / 10:g}"},
]


def digest(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def fingerprint(counts: counting.Counts) -> str:
    h = hashlib.sha256()
    for a in counts:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def nll(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-game log loss in nats of a forecast with log-odds z for blue."""
    return np.logaddexp(0.0, np.where(np.asarray(y) == 1, -z, z))


class Data(NamedTuple):
    champ: np.ndarray
    patch: np.ndarray
    platform: np.ndarray
    y: np.ndarray
    source: np.ndarray
    band: np.ndarray
    conventional: np.ndarray
    fold: np.ndarray
    k: np.ndarray            # (len(RESERVE_KEYS), N) reserved ids per game under each key
    reserved: list           # per key, the reserved flag of each dense player id
    sel: np.ndarray          # P0 row of each selected game
    player: np.ndarray       # P0 memory map
    n_players: int
    codes: dict
    shape: tuple
    designs: dict            # name, with @i for the reservation key, -> packed Design
    y_relabelled: np.ndarray
    y_permuted: np.ndarray
    sample: dict             # name -> indices of selected games
    removed_share: float


def packed(design: splits.Design) -> tuple:
    return tuple(np.packbits(m) for m in design) + (len(design.train),)


def unpack(p: tuple) -> splits.Design:
    return splits.Design(*(np.unpackbits(m, count=p[-1]).astype(bool) for m in p[:3]))


def load(root: Path, mode: str) -> Data:
    """The selected games. In the freeze and the rehearsal every test-fold outcome is replaced by a
    keyed coin flip here, before anything else reads it."""
    keep = selection.mask(root)
    sel = np.flatnonzero(keep).astype(np.int32)
    rowid = np.asarray(dataset.load("rowid", root))[keep]
    fold = splits.folds(rowid)
    y = np.asarray(dataset.load("blue_win", root))[keep]
    if mode != "run":
        y = relabelled(y, fold == TEST, rowid, FREEZE_KEY if mode == "freeze" else DRY_KEY)
    player = dataset.load("player", root)
    phash = np.asarray(dataset.load("player_hash", root))
    reserved = [splits.reserved_ids(phash, key=key) for key in RESERVE_KEYS]
    del phash
    k = np.stack([splits.reserved_count(player, r)[keep] for r in reserved])
    platform = np.asarray(dataset.load("platform", root))[keep]
    source = np.asarray(dataset.load("crawled_from", root))[keep]
    codes = dataset.codes(root)
    designs = {}
    for i in range(len(RESERVE_KEYS)):
        d = splits.designs(splits.Split(fold, k[i], rowid, platform, source), codes)
        for name, design in d.items():
            if "leave_players_out" in name:
                designs[f"{name}@{i}"] = packed(design)
            elif i == 0:
                designs[name] = packed(design)
        del d
    test = np.flatnonzero(fold == TEST)
    validation = np.flatnonzero(fold == VALIDATION)
    sample = {"swap": test[np.argsort(splits.unit(rowid[test], SAMPLE_KEY), kind="stable")[:SWAP_GAMES]],
              "invariance": np.sort(test[np.argsort(splits.unit(rowid[test], SAMPLE_KEY + 1), kind="stable")[:INVARIANCE_GAMES]]),
              "spot": validation[np.argsort(splits.unit(rowid[validation], SPOT_KEY), kind="stable")[:SPOT_POOL]]}
    y_relabelled = relabelled(y, fold == TEST, rowid, RELABEL_KEY)
    y_permuted = permuted(y, platform, rowid, PERMUTE_KEY)
    del rowid
    champ = np.asarray(dataset.load("champ", root))[keep]
    conventional = ~selection.rare_role(champ, selection.role_counts(champ)).any(axis=1)
    band = (np.asarray(dataset.load("duration", root))[keep] >= LONG_GAME).astype(np.uint8)
    patch = np.asarray(dataset.load("patch", root))[keep]
    shape = (len(codes["patch"]), len(codes["champion"]), len(codes["platform"]))
    return Data(champ, patch, platform, y, source, band, conventional, fold, k, reserved, sel, player, len(reserved[0]),
                codes, shape, designs, y_relabelled, y_permuted, sample, 1 - len(sel) / len(keep))


def players(data: Data, idx: np.ndarray) -> np.ndarray:
    return np.asarray(data.player[data.sel[idx]])


def fit_design(data: Data, design: splits.Design, y: np.ndarray, priors: dict | None = None) -> tuple[dict, dict]:
    """Both families on one design: counts from its training games, the prior tuned or given, the
    slope fitted on its validation games."""
    tr, va = np.flatnonzero(design.train), np.flatnonzero(design.validation)
    counts = counting.count(data.champ[tr], data.patch[tr], data.platform[tr], y[tr], data.shape)
    v = (data.champ[va], data.patch[va], data.platform[va], y[va])
    models, record = {}, {"train_games": len(tr), "validation_games": len(va), "train_blue_rate": float(y[tr].mean())}
    for fam, pairs in FAMILIES.items():
        if priors is None:
            models[fam], record[fam] = counting.tune(counts, pairs, *v)
        else:
            models[fam], loss = counting.fit(counts, priors[fam], pairs, *v)
            record[fam] = {priors[fam]: {"validation_log_loss": loss, "slope": models[fam].slope}}
    return models, record


def logits(data: Data, models: dict, idx: np.ndarray) -> dict:
    return {f: counting.logit(m, data.champ[idx], data.patch[idx], data.platform[idx]) for f, m in models.items()}


def tuned(record: dict) -> dict:
    return {f: min(record[f], key=lambda m: record[f][m]["validation_log_loss"]) for f in FAMILIES}


def est(stat: Stat, player: np.ndarray, z: float = Z95) -> dict:
    e = estimate(stat, player)
    lo, hi = e.interval(z)
    return {"value": e.value, "se": e.se, "low": lo, "high": hi, "inflation": e.inflation, "n": e.n}


def exact(data: Data, models: dict, train: np.ndarray, ev: np.ndarray, y_ev: np.ndarray | None = None) -> tuple[dict, dict]:
    """Exact removal over the evaluation games ev: one patch's training index at a time, then chunks of
    CHUNK games, so that no array spans a whole patch's games. Training outcomes come from data.y.
    Without y_ev, returns every game's shifts. With y_ev, returns instead the per-game changes in log
    loss, float32 per family: exact, multiset, additive (the sum over the ten single-id removals),
    reserved (that sum over the ids each key reserves), classes (count_pairs: the strength terms, then
    each pair class) and clipped."""
    n = len(ev)
    if y_ev is None:
        out = {f: counting.Shifts(np.empty(n), np.empty(n), np.empty((n, SLOTS), np.float32),
                                  np.empty((n, 4)) if m.tau2 is not None else None, np.empty(n, bool)) for f, m in models.items()}
    else:
        out = {f: {"exact": np.empty(n, np.float32), "multiset": np.empty(n, np.float32), "additive": np.empty(n, np.float32),
                   "reserved": np.empty((len(RESERVE_KEYS), n), np.float32), "clipped": np.empty(n, bool),
                   **({"classes": np.empty((4, n), np.float32)} if m.tau2 is not None else {})} for f, m in models.items()}
    diag = {"games": np.empty(n, np.int32), "shared": np.empty((n, 4), np.int32)}
    for p in np.unique(data.patch[ev]):
        tr = np.flatnonzero(train & (data.patch == p))
        c_tr, y_tr, pl_tr = data.champ[tr], data.y[tr], players(data, tr)
        del tr
        index = counting.csr(pl_tr, data.n_players)
        in_patch = np.flatnonzero(data.patch[ev] == p)
        for start in range(0, len(in_patch), CHUNK):
            at = in_patch[start:start + CHUNK]
            e = ev[at]
            pl_e = players(data, e)
            sh, removed = counting.chunk_shifts(models, c_tr, y_tr, pl_tr, index, data.champ[e], pl_e, data.patch[e])
            diag["games"][at], diag["shared"][at] = removed.games, removed.shared
            for f, m in models.items():
                s = sh[f]
                if y_ev is None:
                    for field, value in zip(counting.Shifts._fields, s):
                        if value is not None:
                            getattr(out[f], field)[at] = value
                    continue
                yy = y_ev[at]
                z = counting.logit(m, data.champ[e], data.patch[e], data.platform[e])
                base = nll(z, yy)
                o_f = out[f]
                o_f["exact"][at] = nll(z + s.exact, yy) - base
                o_f["multiset"][at] = nll(z + s.multiset, yy) - base
                o_f["clipped"][at] = s.clipped
                add = np.zeros(len(at))
                res = np.zeros((len(RESERVE_KEYS), len(at)))
                for j in range(SLOTS):
                    one = nll(z + s.per_id[:, j].astype(np.float64), yy) - base
                    add += one
                    for i, flags in enumerate(data.reserved):
                        res[i] += np.where(flags[pl_e[:, j]], one, 0.0)
                o_f["additive"][at] = add
                o_f["reserved"][:, at] = res
                if s.classes is not None:
                    for c in range(4):
                        o_f["classes"][c, at] = nll(z + s.classes[:, c], yy) - base
        del index, c_tr, y_tr, pl_tr
    return out, diag


class Ctx(NamedTuple):
    out: Path
    plan: dict
    plan_sha: str
    code: dict
    manifests: dict
    anchors: dict


def record(ctx: Ctx, plan_id: str, result: dict) -> None:
    configs = {f: ctx.plan["families"][f]["config_sha256"] for f in FAMILIES}
    log_test_evaluation(ctx.out / "test_log.jsonl", ctx.out / "test_plan.json", plan_id=plan_id,
                        config_sha256=digest(configs), configs=configs, plan_sha256=ctx.plan_sha, code=ctx.code,
                        manifests=ctx.manifests, result=result)
    ctx.anchors[plan_id] = head(ctx.out / "test_log.jsonl")


def save(ctx: Ctx, r: dict, name: str = "benchmark.partial.json") -> None:
    (ctx.out / name).write_text(json.dumps(r, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                encoding="utf-8")


# ---- freeze ----------------------------------------------------------------------------------

def holds_any(data: Data, ids: np.ndarray) -> np.ndarray:
    out = np.zeros(len(data.sel), bool)
    for j in range(SLOTS):
        out |= np.isin(np.asarray(data.player[:, j])[data.sel], ids)
    return out


def spot_check(data: Data, models: dict, design: splits.Design) -> dict:
    """Exact removal against refits from scratch on real validation games. Recounting alone must match.
    Then tau2, alpha and the slope are refitted one after another, which measures what holding each at
    the full model's value changes. The slope is refitted on the validation games that hold none of the
    ten ids, which here excludes the game itself."""
    pool = data.sample["spot"]
    degree = np.zeros(data.n_players, np.int64)
    tr = np.flatnonzero(design.train)
    for j in range(SLOTS):
        degree += np.bincount(np.asarray(data.player[:, j])[data.sel[tr]], minlength=data.n_players)
    load_ = degree[players(data, pool)].sum(axis=1)
    del degree, tr
    picks = np.unique(np.concatenate([pool[:SPOT_RANDOM], pool[np.argsort(-load_, kind="stable")[:SPOT_HEAVY]]]))
    shifts, diag = exact(data, models, design.train, picks)
    rows = []
    for row, g in enumerate(picks):
        holds = holds_any(data, players(data, np.array([g]))[0])
        keep = np.flatnonzero(design.train & ~holds)
        bf = counting.count(data.champ[keep], data.patch[keep], data.platform[keep], data.y[keep], data.shape)
        va = np.flatnonzero(design.validation & ~holds)
        one = (data.champ[g:g + 1], data.patch[g:g + 1])
        r = {"game": int(g), "removed_games": int(diag["games"][row]), "families": {}}
        for f, m in models.items():
            pairs = m.tau2 is not None
            base = counting.draft(counting.gather(m.counts, *one), m)[0]
            cells = counting.gather(bf, *one)
            t2 = counting.tau2(bf, m.prior) if pairs else None
            h_recount = counting.draft(cells, m)[0]
            h_tau = counting.draft(cells, m._replace(tau2=t2))[0]
            full, _ = counting.fit(bf, m.prior, pairs, data.champ[va], data.patch[va], data.platform[va], data.y[va])
            server = data.platform[g]
            z0 = m.counts.alpha[server] + m.slope * base
            steps = {"recount": m.counts.alpha[server] + m.slope * h_recount,
                     "tau2": m.counts.alpha[server] + m.slope * h_tau,
                     "alpha": bf.alpha[server] + m.slope * h_tau,
                     "slope": bf.alpha[server] + full.slope * h_tau}
            fast = float(shifts[f].exact[row])
            r["families"][f] = {"exact_shift": fast, "recount_minus_fast": float(steps["recount"] - z0) - fast,
                                "tau2_effect": float(steps["tau2"] - steps["recount"]),
                                "alpha_effect": float(steps["alpha"] - steps["tau2"]),
                                "slope_effect": float(steps["slope"] - steps["alpha"]),
                                "full_refit_minus_fast": float(steps["slope"] - z0) - fast}
        rows.append(r)
        del bf, holds, keep, va
    fams = list(models)
    return {"games": rows, "tolerance": SPOT_TOLERANCE,
            "largest_recount_difference": max(abs(r["families"][f]["recount_minus_fast"]) for r in rows for f in fams),
            "largest_full_refit_difference": max(abs(r["families"][f]["full_refit_minus_fast"]) for r in rows for f in fams),
            "ok": all(abs(r["families"][f]["recount_minus_fast"]) < SPOT_TOLERANCE for r in rows for f in fams)}


def write_test_plan(path: Path, plan_sha: str) -> None:
    tp = json.loads(path.read_text(encoding="utf-8"))
    tp["evaluations"] = [e for e in tp["evaluations"] if not e["id"].startswith("benchmark_")]
    for e in tp["evaluations"]:
        if e["id"] == "single_source":
            e.pop("pending", None)
    tp["evaluations"] += [{"id": e["id"], "design": e["design"], "scored_on": e["scored_on"], "families": ", ".join(e["families"]),
                           "measures": e["measures"], "frozen_in": "outputs/q1_3/benchmark_plan.json", "plan_sha256": plan_sha}
                          for e in EVALUATIONS]
    tp["benchmark"] = {"frozen_in": "outputs/q1_3/benchmark_plan.json", "plan_sha256": plan_sha,
                       "note": "The benchmark_* evaluations (OD-11) were frozen before any test-fold outcome was read."}
    head_ = {k: v for k, v in tp.items() if k != "evaluations"}
    text = json.dumps(head_, indent=1, ensure_ascii=False)[:-2] + ',\n "evaluations": [\n'
    text += ",\n".join("  " + json.dumps(e, ensure_ascii=False) for e in tp["evaluations"]) + "\n ]\n}\n"
    path.write_text(text, encoding="utf-8")


def freeze(data: Data, out: Path, dry: bool) -> dict:
    t0 = time.time()
    primary = unpack(data.designs["primary"])
    models, rec = fit_design(data, primary, data.y)
    spot = spot_check(data, models, primary)
    plan = {
        "status": "frozen" + (" (rehearsal: test-fold outcomes replaced by coin flips)" if dry else ""),
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rule": "Every evaluation below reads test-fold outcomes once, in the scoring run, and is logged. Nothing measured "
                "on the test fold changes a configuration, a prior or a criterion here. The freeze replaced every "
                "test-fold outcome with a coin flip before fitting.",
        "families": {f: {"config": CONFIGS[f], "config_sha256": digest({"config": CONFIGS[f], "prior": tuned(rec)[f]}),
                         "prior": tuned(rec)[f], "slope": models[f].slope,
                         "tau2": None if models[f].tau2 is None else models[f].tau2.tolist(),
                         "counts_sha256": fingerprint(models[f].counts), "validation": rec[f]} for f in FAMILIES},
        "primary_fit": {k: rec[k] for k in ("train_games", "validation_games", "train_blue_rate")},
        "reservation": {"share": RESERVE_SHARE, "keys": [hex(k) for k in RESERVE_KEYS]},
        "keys": {"relabel": hex(RELABEL_KEY), "permute": hex(PERMUTE_KEY), "freeze": hex(FREEZE_KEY),
                 "sample": hex(SAMPLE_KEY), "spot": hex(SPOT_KEY)},
        "exact_removal": EXACT,
        "h1_1_rule": H1_1_RULE,
        "evaluations": EVALUATIONS,
        "pre_test_checks": {"exact_removal_against_refits": spot},
        "code_sha256": {f: sha256(REPO / f) for f in FROZEN_FILES},
        "seconds": round(time.time() - t0, 1),
        "memory": peak_memory_mb(),
    }
    if not spot["ok"]:
        raise SystemExit(f"exact removal differs from a recount by {spot['largest_recount_difference']:.3g}; not frozen")
    path = out / "benchmark_plan.json"
    path.write_text(json.dumps(plan, indent=1), encoding="utf-8")
    write_test_plan(out / "test_plan.json", sha256(path))
    return plan


# ---- gates -----------------------------------------------------------------------------------

def gates(data: Data, out: Path, root: Path) -> tuple[Ctx, dict, dict, list]:
    """Everything checkable before any test-fold outcome is read. Returns the context, the primary
    models and their record, and the checks."""
    plan_path = out / "benchmark_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan_sha = sha256(plan_path)
    tp = json.loads((out / "test_plan.json").read_text(encoding="utf-8"))
    keep = selection.mask(root)
    manifests, hard = sources(root, READ, json.loads(Path("outputs/q1_2/selection.json").read_text(encoding="utf-8")), keep)
    manifests["split"] = {"fold_sha256": hashlib.sha256(splits.folds(np.asarray(dataset.load("rowid", root))[keep]).tobytes()).hexdigest()}
    named = tp.get("benchmark", {}).get("plan_sha256")
    hard.append({"check": "test_plan.json names this plan's SHA-256", "value": named, "expected": plan_sha, "ok": named == plan_sha})
    hard.append({"check": "plan is frozen", "value": plan["status"], "expected": "frozen", "ok": plan["status"].startswith("frozen")})
    code = {f: sha256(REPO / f) for f in FROZEN_FILES}
    hard.append({"check": "code matches the plan", "value": [f for f in FROZEN_FILES if code[f] != plan["code_sha256"][f]],
                 "expected": [], "ok": code == plan["code_sha256"]})
    done = [r["plan_id"] for r in read_test_log(out / "test_log.jsonl") if r["plan_id"].startswith("benchmark_")]
    hard.append({"check": "the test log holds no benchmark evaluation yet", "value": done, "expected": [], "ok": not done})
    models, rec = fit_design(data, unpack(data.designs["primary"]), data.y)
    for f in FAMILIES:
        p = plan["families"][f]
        got = [tuned(rec)[f], models[f].slope, fingerprint(models[f].counts)]
        hard.append({"check": f"{f}: refit with the real outcomes reproduces the frozen prior, slope and counts",
                     "value": got, "expected": [p["prior"], p["slope"], p["counts_sha256"]],
                     "ok": got == [p["prior"], p["slope"], p["counts_sha256"]]})
    ctx = Ctx(out, plan, plan_sha, {**code_version(), "files": code}, manifests, {})
    return ctx, models, rec, hard


def check_swap(data: Data, models: dict) -> dict:
    idx = data.sample["swap"]
    out = {}
    for f, m in models.items():
        z = counting.logit(m, data.champ[idx], data.patch[idx], data.platform[idx])
        zs = counting.logit(m, np.roll(data.champ[idx], 5, axis=1), data.patch[idx], data.platform[idx])
        v = swap_violation(z, zs, m.counts.alpha[data.platform[idx]])
        out[f] = {"violation": v, "ok": v < SWAP_TOLERANCE}
    return {"games": len(idx), "tolerance": SWAP_TOLERANCE, "families": out, "ok": all(v["ok"] for v in out.values())}


def check_invariance(data: Data, models: dict, rec: dict, test: np.ndarray, priors: dict) -> dict:
    """Refits with every test-fold outcome replaced by a coin flip must change nothing (Q1.3 §7)."""
    out = {}
    primary = unpack(data.designs["primary"])
    rel, rec2 = fit_design(data, primary, data.y_relabelled)
    z, z2 = logits(data, models, test), logits(data, rel, test)
    out["primary"] = {f: float(np.abs(z2[f] - z[f]).max()) for f in FAMILIES}
    out["primary_priors_equal"] = tuned(rec2) == tuned(rec)
    del z, z2
    lpo = unpack(data.designs["leave_players_out@0"])
    a, _ = fit_design(data, lpo, data.y, priors)
    b, _ = fit_design(data, lpo, data.y_relabelled, priors)
    za, zb = logits(data, a, test), logits(data, b, test)
    out["leave_players_out"] = {f: float(np.abs(za[f] - zb[f]).max()) for f in FAMILIES}
    del a, b, za, zb
    idx = data.sample["invariance"]
    s1, _ = exact(data, models, primary.train, idx)
    s2, _ = exact(data._replace(y=data.y_relabelled), rel, primary.train, idx)
    out["exact"] = {f: max(float(np.abs(np.asarray(getattr(s1[f], k), np.float64) - np.asarray(getattr(s2[f], k), np.float64)).max())
                           for k in ("exact", "multiset", "per_id") + (("classes",) if f == SP else ())) for f in FAMILIES}
    out["largest_change"] = max(max(v.values()) for v in (out["primary"], out["leave_players_out"], out["exact"]))
    out["ok"] = out["largest_change"] == 0.0 and out["primary_priors_equal"]
    return out


# ---- evaluations -----------------------------------------------------------------------------

def evaluate_primary(data: Data, models: dict, rec: dict, test: np.ndarray, pl: np.ndarray) -> tuple[dict, dict]:
    y = data.y[test]
    z = logits(data, models, test)
    z0 = models[S].counts.alpha[data.platform[test]]
    zc = np.log(rec["train_blue_rate"]) - np.log1p(-rec["train_blue_rate"])
    loss = {"baseline": nll(z0, y), S: nll(z[S], y), SP: nll(z[SP], y)}
    constant = nll(np.full(len(y), zc), y)
    r = {"test_games": len(test), "families": {}, "pair_gain": est(mean(loss[S] - loss[SP]), pl),
         "baseline_vs_constant": est(mean(constant - loss["baseline"]), pl), "baseline_log_loss": float(loss["baseline"].mean())}
    for f in FAMILIES:
        q = 1.0 / (1.0 + np.exp(-z[f]))
        a, b = calibration(q, y)
        r["families"][f] = {
            "prior": models[f].prior, "slope": models[f].slope, "tau2": None if models[f].tau2 is None else models[f].tau2.tolist(),
            "delta": est(mean(loss["baseline"] - loss[f]), pl), "delta_vs_constant": est(mean(constant - loss[f]), pl),
            "log_loss": float(loss[f].mean()), "calibration_intercept": est(a, pl), "calibration_slope": est(b, pl),
            "reliability": reliability(q, y), "spread": spread(q, y),
            "accuracy": float(np.mean(np.where(q == 0.5, 0.5, (q > 0.5) == (y == 1)))),
            "brier_gain": float(np.mean((1.0 / (1.0 + np.exp(-z0)) - y) ** 2 - (q - y) ** 2)), "auc": auc(q, y)}
        del q, a, b
    del constant
    diag = {}
    g_pair = loss[S] - loss[SP]
    for name, values, labels in (("patch", data.patch[test], data.codes["patch"]), ("server", data.platform[test], data.codes["platform"]),
                                 ("duration", data.band[test], ["15 to 19 minutes", "20 minutes or more"])):
        diag[name] = []
        for code, label in enumerate(labels):
            m = values == code
            if m.any():
                diag[name].append({"label": label, "games": int(m.sum()),
                                   **{f"delta_{f}": est(subset_mean(loss["baseline"] - loss[f], m), pl) for f in FAMILIES},
                                   "pair_gain": est(subset_mean(g_pair, m), pl)})
    r["diagnostics"] = diag
    return r, {"loss": loss}


def primary_losses(data: Data, models: dict, test: np.ndarray) -> dict:
    y = data.y[test]
    z = logits(data, models, test)
    return {"loss": {"baseline": nll(models[S].counts.alpha[data.platform[test]], y), S: nll(z[S], y), SP: nll(z[SP], y)}}


def evaluate_conventional(data: Data, test: np.ndarray, pl: np.ndarray, p: dict) -> dict:
    conv = data.conventional[test]
    rare = ~conv
    loss = p["loss"]
    r = {"test_games": len(test), "conventional_games": int(conv.sum()), "rare_role_games": int(rare.sum()), "families": {}}
    for f in FAMILIES:
        g = loss["baseline"] - loss[f]
        r["families"][f] = {"delta": est(mean(g), pl), "delta_conv": est(subset_mean(g, conv), pl),
                            "delta_rare": est(subset_mean(g, rare), pl),
                            "gap": est(combine((1.0, mean(g)), (-1.0, subset_mean(g, conv))), pl),
                            "rare_share_of_total_gain": est(ratio(mean(np.where(rare, g, 0.0)), mean(g)), pl)}
    g_pair = loss[S] - loss[SP]
    r["pair_gain_conv"] = est(subset_mean(g_pair, conv), pl)
    r["pair_gain_rare"] = est(subset_mean(g_pair, rare), pl)
    gap = r["families"][SP]["gap"]
    r["h1_7_reading"] = {"model": SP, "gap_low": gap["low"], "gap_high": gap["high"], "epsilon": EPSILON,
                         "meets_support_criterion": gap["low"] >= EPSILON, "meets_refutation_criterion": gap["high"] < EPSILON,
                         "note": "a benchmark reading on the counting pair model; H1.7's verdict belongs to the stage 1.5 final model"}
    return r


def evaluate_short(data: Data, models: dict, test: np.ndarray, pl_test: np.ndarray, p: dict, root: Path, dry: bool) -> dict:
    """The models scored on the games the 15-minute rule removes. The rehearsal scores validation games
    in their place, so that it reads no protected outcome."""
    if dry:
        idx = np.flatnonzero(data.fold == VALIDATION)[:STAND_IN_SHORT]
        g = selection.Games(data.champ[idx], data.platform[idx], data.patch[idx], data.y[idx])
        pl_short = players(data, idx)
    else:
        g = selection.load(root, removed=True)
        pl_short = np.asarray(data.player[np.flatnonzero(~selection.mask(root))])
    z = {f: counting.logit(m, g.champ, g.patch, g.platform) for f, m in models.items()}
    y = g.blue_win
    l0 = nll(models[S].counts.alpha[g.platform], y)
    loss = {f: nll(z[f], y) for f in FAMILIES}
    is_short = np.r_[np.zeros(len(test), bool), np.ones(len(y), bool)]
    pl = np.concatenate([pl_test, pl_short])
    s = data.removed_share
    r = {"short_games": len(y), "share_s": s, "families": {}, "blue_win_rate_short": float(y.mean())}
    for f in FAMILIES:
        both = np.concatenate([p["loss"]["baseline"] - p["loss"][f], l0 - loss[f]])
        kept, sh = subset_mean(both, ~is_short), subset_mean(both, is_short)
        r["families"][f] = {"delta_short": est(sh, pl), "delta_kept": est(kept, pl), "sensitivity": est(combine((s, sh), (-s, kept)), pl)}
    both = np.concatenate([p["loss"][S] - p["loss"][SP], loss[S] - loss[SP]])
    r["pair_gain_short"] = est(subset_mean(both, is_short), pl)
    return r


def term_readout(data: Data, full: Model, minus: Model, test: np.ndarray, res: np.ndarray, contributions: bool,
                 block: int = 25_000) -> dict:
    """Q1.3 §4.2's term-level readout: per pair class, the sum over its terms of the mean change in the
    term's contribution between M and M- where both of its ids are reserved, minus where neither is.
    Each term's subset mean has influence (x - r) mask / share; a class adds them over its terms."""
    y = data.y[test]
    n = len(test)
    both_share = np.array([(res[:, i] & res[:, j]).mean() for i, j in zip(TERM_I, TERM_J)])
    none_share = np.array([(~res[:, i] & ~res[:, j]).mean() for i, j in zip(TERM_I, TERM_J)])
    a = np.zeros((len(CLASSES), n))
    contrib = np.zeros((len(CLASSES), n)) if contributions else None
    sum_both, sum_none = np.zeros(len(TERM_I)), np.zeros(len(TERM_I))
    for start in range(0, n, block):
        sl = slice(start, start + block)
        at, yy, rr = test[sl], y[sl], res[sl]
        dc = []
        for m in (full, minus):
            pt = counting.parts(counting.gather(m.counts, data.champ[at], data.patch[at]), m.prior, m.tau2)
            z = m.counts.alpha[data.platform[at]] + m.slope * pt.total()
            dc.append(nll(z[:, None] - m.slope * pt.pairs, yy[:, None]) - nll(z, yy)[:, None])
        x = dc[0] - dc[1]
        both = rr[:, TERM_I] & rr[:, TERM_J]
        none = ~rr[:, TERM_I] & ~rr[:, TERM_J]
        sum_both += (x * both).sum(0)
        sum_none += (x * none).sum(0)
        for c in range(len(CLASSES)):
            m_ = TERM_CLASS == c
            a[c, sl] = (x[:, m_] * both[:, m_] / both_share[m_]).sum(1) - (x[:, m_] * none[:, m_] / none_share[m_]).sum(1)
            if contributions:
                contrib[c, sl] = dc[0][:, m_].sum(1)
    r_both = sum_both / (both_share * n)
    r_none = sum_none / (none_share * n)
    out = {}
    for c, name in enumerate(CLASSES):
        m_ = np.flatnonzero(TERM_CLASS == c)
        for t in m_:
            both = res[:, TERM_I[t]] & res[:, TERM_J[t]]
            none = ~res[:, TERM_I[t]] & ~res[:, TERM_J[t]]
            a[c] -= r_both[t] * both / both_share[t] - r_none[t] * none / none_share[t]
        out[name] = {"leak": Stat(float((r_both[m_] - r_none[m_]).sum()), a[c]),
                     "terms_both_reserved": int(round(both_share[m_].sum() * n)),
                     "contribution": mean(contrib[c]) if contributions else None}
    return out


def evaluate_lpo(data: Data, name: str, primary: dict, test: np.ndarray, pl: np.ndarray, p: dict, priors: dict,
                 dplus: np.ndarray | None) -> tuple[dict, dict]:
    """The leave-players-out readout under each reservation key, paired with primary on test. Returns the
    report and the slopes averaged over keys (and over dplus games), as Stats."""
    keys = len(RESERVE_KEYS)
    lam = {f: None for f in FAMILIES}
    lam_dplus = {f: None for f in FAMILIES}
    leaks = {c: None for c in CLASSES}
    contrib = {}
    per_key = []
    y = data.y[test]
    for i in range(keys):
        design = unpack(data.designs[f"{name}@{i}"])
        models, rec = fit_design(data, design, data.y, priors)
        del design
        z = logits(data, models, test)
        k = data.k[i][test].astype(np.float64)
        key = {"key": hex(RESERVE_KEYS[i]), "train_games": rec["train_games"], "validation_games": rec["validation_games"],
               "families": {}}
        for f in FAMILIES:
            d = nll(z[f], y) - p["loss"][f]
            a, l_ = slope(d, k)
            lam[f] = l_ if lam[f] is None else combine((1.0, lam[f]), (1.0, l_))
            key["families"][f] = {"slope": models[f].slope, "intercept": est(a, pl), "lambda": est(l_, pl),
                                  "mean_d_by_k": [dict(est(subset_mean(d, (k >= lo) & (k <= hi)), pl), k=label,
                                                       games=int(((k >= lo) & (k <= hi)).sum())) for label, lo, hi in K_BINS]}
            if dplus is not None:
                _, l2 = slope(d[dplus], k[dplus])
                lam_dplus[f] = l2 if lam_dplus[f] is None else combine((1.0, lam_dplus[f]), (1.0, l2))
                key["families"][f]["lambda_dplus"] = est(l2, pl[dplus])
            del d, a, l_
        del z
        tr = term_readout(data, primary[SP], models[SP], test, data.reserved[i][pl], contributions=(i == 0))
        key["terms"] = {c: {"leak": est(v["leak"], pl), "terms_both_reserved": v["terms_both_reserved"]} for c, v in tr.items()}
        for c in CLASSES:
            leaks[c] = tr[c]["leak"] if leaks[c] is None else combine((1.0, leaks[c]), (1.0, tr[c]["leak"]))
            if i == 0:
                contrib[c] = tr[c]["contribution"]
        per_key.append(key)
        del models, tr
    lo, hi = rho_range()
    lam = {f: combine((1.0 / keys, lam[f])) for f in FAMILIES}
    out = {"keys": per_key, "families": {f: {"lambda_mean": est(lam[f], pl)} for f in FAMILIES}, "terms": {}}
    for c in CLASSES:
        leak = combine((1.0 / keys, leaks[c]))
        out["terms"][c] = {"leak": est(leak, pl), "contribution": est(contrib[c], pl), "label": "exploratory",
                           **{f"r_class_{tag}": est(combine((-1.0 / rho, ratio(leak, contrib[c])), constant=1.0), pl)
                              for tag, rho in (("rho_1", 1.0), ("rho_min", lo), ("rho_max", hi))}}
    stats = {"lambda": lam}
    if dplus is not None:
        stats["lambda_dplus"] = {f: combine((1.0 / keys, lam_dplus[f])) for f in FAMILIES}
    return out, stats


def class_contributions(data: Data, model: Model, idx: np.ndarray, y: np.ndarray, block: int = 25_000) -> np.ndarray:
    """(4, n): the rise in each game's log loss when the strength terms, or one pair class's terms, leave logit q."""
    out = np.empty((4, len(idx)), np.float32)
    for start in range(0, len(idx), block):
        at, yy = idx[start:start + block], y[start:start + block]
        pt = counting.parts(counting.gather(model.counts, data.champ[at], data.patch[at]), model.prior, model.tau2)
        z = model.counts.alpha[data.platform[at]] + model.slope * pt.total()
        base = nll(z, yy)
        out[0, start:start + block] = nll(z - model.slope * pt.strength.sum(-1), yy) - base
        for c in range(len(CLASSES)):
            out[1 + c, start:start + block] = nll(z - model.slope * pt.pairs[:, TERM_CLASS == c].sum(-1), yy) - base
    return out


def as64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def evaluate_exact(data: Data, models: dict, test: np.ndarray, pl: np.ndarray, p: dict, losses: dict, diag: dict,
                   lam: dict | None, subset: np.ndarray | None = None) -> dict:
    """The exact leave-ten-players-out readout on test, or on its subset, and with the averaged slopes lam
    (over the same games) the comparison with the regression and H1.1's verdict. One family's arrays at
    a time, to bound memory."""
    sub = np.ones(len(test), bool) if subset is None else subset
    plx = pl[sub]
    y = data.y[test][sub]
    base = p["loss"]["baseline"][sub]
    r = {"games": int(sub.sum()), "families": {}}
    leak = {}
    for f in FAMILIES:
        lf = losses[f]
        g = base - p["loss"][f][sub]
        exact_, multi, add = mean(as64(lf["exact"][sub])), mean(as64(lf["multiset"][sub])), mean(as64(lf["additive"][sub]))
        leak[f] = {"exact": exact_, "additive": add}
        fam = {"leak_exact": est(exact_, plx), "leak_multiset": est(multi, plx), "leak_additive": est(add, plx),
               "shared_overcount": est(combine((1.0, multi), (-1.0, exact_)), plx),
               "nonadditivity": est(combine((1.0, add), (-1.0, multi)), plx),
               "additive_over_exact": est(ratio(add, exact_), plx),
               "single_id_leak": est(combine((1.0 / SLOTS, add)), plx),
               "single_id_leak_reserved": [est(ratio(mean(as64(lf["reserved"][i][sub])), mean(data.k[i][test][sub].astype(np.float64))), plx)
                                           for i in range(len(RESERVE_KEYS))],
               "delta_seen": est(mean(g), plx), "delta_new": est(combine((1.0, mean(g)), (-1.0, exact_)), plx),
               "multiset_clipped_games": int(lf["clipped"][sub].sum())}
        del g, multi
        if "classes" in lf:
            contribution = class_contributions(data, models[f], test[sub], y)
            fam["classes"] = {}
            for c, name in enumerate(("strength",) + CLASSES):
                dc, cc = mean(as64(lf["classes"][c][sub])), mean(as64(contribution[c]))
                fam["classes"][name] = {"leak": est(dc, plx), "contribution": est(cc, plx),
                                        "share_of_contribution_from_seen_players": est(ratio(dc, cc), plx)}
                del dc, cc
            del contribution
        r["families"][f] = fam
    g_seen = mean(p["loss"][S][sub] - p["loss"][SP][sub])
    leak_pair = combine((1.0, leak[SP]["exact"]), (-1.0, leak[S]["exact"]))
    g_new = combine((1.0, g_seen), (-1.0, leak_pair))
    r["pair_gain_seen"] = est(g_seen, plx)
    r["pair_gain_new"] = est(g_new, plx)
    r["leak_pair"] = est(leak_pair, plx)
    r["r_exact"] = est(ratio(g_new, g_seen), plx)
    del leak_pair, g_new
    shared, games = diag["shared"][sub], diag["games"][sub]
    r["removed_games"] = {"mean": float(games.mean()), "p50": float(np.median(games)), "p99": float(np.quantile(games, 0.99)),
                          "max": int(games.max()), "repeat_incidences": int(shared.sum()),
                          "repeat_share_of_removals": float(shared.sum() / max(games.sum() + shared.sum(), 1)),
                          "by_relation": {k: int(shared[:, i].sum()) for i, k in enumerate(SHARED_KINDS)}}
    duo = shared[:, 0]
    bins = [(label, (duo >= lo) & (duo <= hi)) for label, lo, hi in DUO_BINS]
    r["duo_bins"] = [{"label": label, "games": int(m.sum())} for label, m in bins]
    for f in FAMILIES:
        ex = as64(losses[f]["exact"][sub])
        over = as64(losses[f]["multiset"][sub]) - ex
        for row, (_, m) in zip(r["duo_bins"], bins):
            row[f"overcount_share_{f}"] = float(over[m].sum() / over.sum()) if over.sum() else None
            row[f"leak_exact_share_{f}"] = float(ex[m].sum() / ex.sum()) if ex.sum() else None
            row[f"mean_leak_exact_{f}"] = float(ex[m].mean()) if m.any() else None
        del ex, over
    if lam is not None:
        r["regression"] = regression_vs_exact(lam, g_seen, leak, plx)
        r["h1_1"] = verdict(r["regression"], r)
    return r


def regression_vs_exact(lam: dict, g_pair: Stat, leak: dict, pl: np.ndarray) -> dict:
    """The exploratory bracket from the averaged slopes, and the ratios that compare it with exact removal."""
    b = leak_bracket(lam[SP], lam[S], g_pair)
    lo, hi = rho_range()
    return {"rho_range": [lo, hi], "label": "extrapolated",
            "leak_pair_low": est(b["leak_low"], pl), "leak_pair_high": est(b["leak_high"], pl),
            "r_low": est(b["r_low"], pl), "r_high": est(b["r_high"], pl),
            "leak_at_rho_1": {f: est(combine((10.0, lam[f])), pl) for f in FAMILIES},
            "leak_pair_at_rho_1": est(combine((10.0, lam[SP]), (-10.0, lam[S])), pl),
            "r_at_rho_1": est(combine((-1.0, ratio(combine((10.0, lam[SP]), (-10.0, lam[S])), g_pair)), constant=1.0), pl),
            "regression_minus_exact_additive": {f: est(combine((10.0, lam[f]), (-1.0, leak[f]["additive"])), pl) for f in FAMILIES},
            "regression_minus_exact": {f: est(combine((10.0, lam[f]), (-1.0, leak[f]["exact"])), pl) for f in FAMILIES}}


def verdict(reg: dict, ex: dict) -> dict:
    r_low_lower, r_high_upper, e = reg["r_low"]["low"], reg["r_high"]["high"], ex["r_exact"]
    signal = ex["pair_gain_seen"]["low"] > 0
    support = signal and r_low_lower >= 0.5 and e["low"] >= 0.5
    refute = signal and r_high_upper < 0.5 and e["high"] < 0.5
    return {"rule": H1_1_RULE, "pair_gain_lower_95": ex["pair_gain_seen"]["low"], "pair_gain_positive": signal,
            "r_low_lower_95": r_low_lower, "r_high_upper_95": r_high_upper, "r_exact": e,
            "regression_supports": r_low_lower >= 0.5, "exact_supports": e["low"] >= 0.5,
            "regression_refutes": r_high_upper < 0.5, "exact_refutes": e["high"] < 0.5,
            "verdict": "supported" if support else "refuted" if refute else "unresolved"}


def evaluate_single_source(data: Data, test: np.ndarray, dplus: np.ndarray, lam_all: dict, all_source_pair_gain: dict) -> dict:
    """The primary fit, the leave-players-out readout and exact removal inside the Diamond+-crawled games.
    lam_all and all_source_pair_gain are the all-source readouts on the same test games."""
    design = unpack(data.designs["single_source_primary"])
    models, rec = fit_design(data, design, data.y)
    priors = tuned(rec)
    ss_test = np.flatnonzero(design.test)
    if not np.array_equal(ss_test, test[dplus]):
        raise SystemExit("single-source test games differ from the Diamond+-crawled test games")
    pls = players(data, ss_test)
    z = logits(data, models, ss_test)
    y = data.y[ss_test]
    pss = {"loss": {"baseline": nll(models[S].counts.alpha[data.platform[ss_test]], y), S: nll(z[S], y), SP: nll(z[SP], y)}}
    del z
    out = {"priors": priors, "train_games": rec["train_games"], "test_games": len(ss_test),
           "primary": {"delta": {f: est(mean(pss["loss"]["baseline"] - pss["loss"][f]), pls) for f in FAMILIES},
                       "pair_gain": est(mean(pss["loss"][S] - pss["loss"][SP]), pls),
                       "all_source_pair_gain_same_games": all_source_pair_gain}}
    out["leave_players_out"], stats = evaluate_lpo(data, "single_source_leave_players_out", models, ss_test, pls, pss, priors, None)
    out["all_source_lambda_same_games"] = {f: est(lam_all[f], pls) for f in FAMILIES}
    del pss, pls
    losses, diag = exact(data, models, design.train, ss_test, y)
    pls, pss = players(data, ss_test), primary_losses(data, models, ss_test)
    out["exact"] = evaluate_exact(data, models, ss_test, pls, pss, losses, diag, stats["lambda"])
    return out


def evaluate_loso(data: Data, priors: dict) -> dict:
    rows, pooled = [], {"without": [], "matched": [], "pl": []}
    for name in splits.HELD_OUT_SERVERS:
        row = {"server": name}
        gains = {}
        for kind in ("without", "matched"):
            design = unpack(data.designs[f"{kind}_{name}"])
            test = np.flatnonzero(design.test)
            models, rec = fit_design(data, design, data.y, priors)
            z = logits(data, models, test)
            y = data.y[test]
            l0 = nll(models[S].counts.alpha[data.platform[test]], y)
            pl = players(data, test)
            gains[kind] = nll(z[S], y) - nll(z[SP], y)
            row[kind] = {"train_games": rec["train_games"], "test_games": len(test),
                         "delta": {f: est(mean(l0 - nll(z[f], y)), pl) for f in FAMILIES}, "pair_gain": est(mean(gains[kind]), pl),
                         "slopes": {f: models[f].slope for f in FAMILIES}}
            del models, z, design
        row["r_s"] = est(ratio(mean(gains["without"]), mean(gains["matched"])), pl)
        row["pair_gain_difference"] = est(mean(gains["without"] - gains["matched"]), pl)
        for kind in ("without", "matched"):
            pooled[kind].append(gains[kind])
        pooled["pl"].append(pl)
        rows.append(row)
    w, m, pl = (np.concatenate(pooled[k]) for k in ("without", "matched", "pl"))
    return {"servers": rows, "label": "transfer to a new population",
            "pooled": {"pair_gain_without": est(mean(w), pl), "pair_gain_matched": est(mean(m), pl), "r": est(ratio(mean(w), mean(m)), pl)}}


def evaluate_permutation(data: Data, test: np.ndarray, pl: np.ndarray) -> dict:
    models, rec = fit_design(data, unpack(data.designs["primary"]), data.y_permuted)
    z = logits(data, models, test)
    y = data.y_permuted[test]
    l0 = nll(models[S].counts.alpha[data.platform[test]], y)
    out = {"priors": tuned(rec), "slopes": {f: models[f].slope for f in FAMILIES}, "threshold": EPSILON / 10, "families": {}}
    for f in FAMILIES:
        e = est(mean(l0 - nll(z[f], y)), pl)
        out["families"][f] = {"delta": e, "ok": e["high"] < EPSILON / 10}
    return out


def mark(t0: float, what: str) -> None:
    print(f"{what} {time.time() - t0:.0f}s {peak_memory_mb()}", flush=True)


def run(data: Data, out: Path, root: Path, dry: bool) -> dict:
    t0 = time.time()
    ctx, models, rec, hard = gates(data, out, root)
    priors = {f: models[f].prior for f in FAMILIES}
    test = np.flatnonzero(data.fold == TEST)
    r = {"hard": hard, "plan_sha256": ctx.plan_sha, "manifests": ctx.manifests, "dry_run": dry, "seconds": {}}
    failed = [h["check"] for h in hard if not h["ok"]]
    if failed:
        save(ctx, r)
        raise SystemExit(f"gates failed, no test outcome read: {failed}")
    r["swap"] = check_swap(data, models)
    r["invariance"] = check_invariance(data, models, rec, test, priors)
    r["hard"].append({"check": "swap antisymmetry", "value": {f: v["violation"] for f, v in r["swap"]["families"].items()},
                      "expected": f"below {SWAP_TOLERANCE}", "ok": r["swap"]["ok"]})
    r["hard"].append({"check": "label invariance", "value": r["invariance"]["largest_change"], "expected": 0.0, "ok": r["invariance"]["ok"]})
    if not (r["swap"]["ok"] and r["invariance"]["ok"]):
        save(ctx, r)
        raise SystemExit("swap or label-invariance gate failed, no test outcome read")
    record(ctx, "benchmark_swap_antisymmetry", r["swap"])
    record(ctx, "benchmark_label_invariance", {"largest_change": r["invariance"]["largest_change"], "ok": r["invariance"]["ok"]})
    r["seconds"]["gates"] = round(time.time() - t0, 1)
    mark(t0, "gates passed")

    pl = players(data, test)
    dplus = data.source[test] == data.codes["crawled_from"].index(splits.SINGLE_SOURCE)
    r["primary"], p = evaluate_primary(data, models, rec, test, pl)
    record(ctx, "benchmark_primary", {**{f: r["primary"]["families"][f]["delta"] for f in FAMILIES}, "pair_gain": r["primary"]["pair_gain"]})
    r["conventional"] = evaluate_conventional(data, test, pl, p)
    record(ctx, "benchmark_conventional_drafts", {f: r["conventional"]["families"][f]["gap"] for f in FAMILIES})
    r["short"] = evaluate_short(data, models, test, pl, p, root, dry)
    record(ctx, "benchmark_short_games", {f: r["short"]["families"][f]["sensitivity"] for f in FAMILIES})
    save(ctx, r)
    mark(t0, "primary done")

    t1 = time.time()
    r["leave_players_out"], lpo = evaluate_lpo(data, "leave_players_out", models, test, pl, p, priors, dplus)
    r["seconds"]["leave_players_out"] = round(time.time() - t1, 1)
    record(ctx, "benchmark_leave_players_out", {f: r["leave_players_out"]["families"][f]["lambda_mean"] for f in FAMILIES})
    save(ctx, r)
    mark(t0, "leave-players-out done")

    t1 = time.time()
    del pl, p
    losses, diag = exact(data, models, unpack(data.designs["primary"]).train, test, data.y[test])
    r["seconds"]["exact_pass"] = round(time.time() - t1, 1)
    mark(t0, "exact pass done")
    pl, p = players(data, test), primary_losses(data, models, test)
    r["exact"] = evaluate_exact(data, models, test, pl, p, losses, diag, lpo["lambda"])
    r["exact_dplus"] = evaluate_exact(data, models, test, pl, p, losses, diag, lpo["lambda_dplus"], subset=dplus)
    r["h1_1"] = r["exact"].pop("h1_1")
    r["seconds"]["exact"] = round(time.time() - t1, 1)
    del losses, diag
    record(ctx, "benchmark_exact_ltpo", {"r_exact": r["exact"]["r_exact"], "leak_pair": r["exact"]["leak_pair"],
                                         "r_low": r["exact"]["regression"]["r_low"], "r_high": r["exact"]["regression"]["r_high"],
                                         "h1_1": r["h1_1"]["verdict"]})
    save(ctx, r)
    mark(t0, "exact done")

    t1 = time.time()
    gain_dplus = est(mean(p["loss"][S][dplus] - p["loss"][SP][dplus]), pl[dplus])
    del pl, p
    r["single_source"] = evaluate_single_source(data, test, dplus, lpo["lambda_dplus"], gain_dplus)
    r["seconds"]["single_source"] = round(time.time() - t1, 1)
    record(ctx, "benchmark_single_source", {"r_exact": r["single_source"]["exact"]["r_exact"],
                                            "pair_gain": r["single_source"]["primary"]["pair_gain"]})
    del lpo
    pl = players(data, test)
    save(ctx, r)
    mark(t0, "single source done")

    t1 = time.time()
    r["loso"] = evaluate_loso(data, priors)
    r["seconds"]["leave_one_server_out"] = round(time.time() - t1, 1)
    record(ctx, "benchmark_leave_one_server_out", r["loso"]["pooled"])
    t1 = time.time()
    r["permutation"] = evaluate_permutation(data, test, pl)
    r["seconds"]["permutation"] = round(time.time() - t1, 1)
    record(ctx, "benchmark_permutation", r["permutation"]["families"])
    r["anchors"] = ctx.anchors
    r["run"] = {"seconds": round(time.time() - t0, 1), "memory": peak_memory_mb(),
                "environment": {"python": sys.version.split()[0], "numpy": np.__version__}, "code": ctx.code}
    peak = r["run"]["memory"].get("peak_private_mb")
    r["hard"].append({"check": "permutation test", "value": {f: v["delta"]["high"] for f, v in r["permutation"]["families"].items()},
                      "expected": f"below {EPSILON / 10:g}", "ok": all(v["ok"] for v in r["permutation"]["families"].values())})
    r["hard"].append({"check": f"peak private memory under {MEMORY_LIMIT_MB:,} MB", "value": peak,
                      "expected": f"under {MEMORY_LIMIT_MB:,}", "ok": peak is None or peak < MEMORY_LIMIT_MB})
    return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=dataset.ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_3"))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        from scripts.q1_3.benchmark_report import render
        r = json.loads((args.out / "benchmark.json").read_text(encoding="utf-8"))
        (args.out / "benchmark.md").write_text(render(r), encoding="utf-8")
        print(f"wrote {args.out / 'benchmark.md'}")
        return
    if args.dry_run and args.out.resolve() == Path("outputs/q1_3").resolve():
        raise SystemExit("a rehearsal writes its own plan and log: give it --out outside outputs/q1_3")
    if not (args.freeze or args.dry_run) and (args.out / "benchmark.json").exists():
        raise SystemExit("benchmark.json exists: the scoring run has happened, and rerunning would read the test fold again")
    t0 = time.time()
    data = load(args.root, "freeze" if args.freeze else "dry" if args.dry_run else "run")
    mark(t0, "loaded")
    if args.dry_run:
        args.out.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path("outputs/q1_3/test_plan.json"), args.out / "test_plan.json")
        for name in ("test_log.jsonl", "benchmark.json", "benchmark.partial.json"):
            (args.out / name).unlink(missing_ok=True)
    if args.freeze or args.dry_run:
        plan = freeze(data, args.out, dry=args.dry_run)
        spot = plan["pre_test_checks"]["exact_removal_against_refits"]
        print(f"froze {args.out / 'benchmark_plan.json'}: priors {[plan['families'][f]['prior'] for f in FAMILIES]}, recount "
              f"difference {spot['largest_recount_difference']:.2g}, full refit {spot['largest_full_refit_difference']:.2g}", flush=True)
        mark(t0, "frozen")
        if args.freeze:
            return
    r = run(data, args.out, args.root, args.dry_run)
    (args.out / "benchmark.json").write_text(json.dumps(r, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                            encoding="utf-8")
    (args.out / "benchmark.partial.json").unlink(missing_ok=True)
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    print(f"wrote {args.out / 'benchmark.json'} in {time.time() - t0:.0f}s; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
