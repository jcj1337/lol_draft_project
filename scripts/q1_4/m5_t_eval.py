"""The targeted study's evaluation, choice of model, residual analysis and export (docs/research/Q1.4_M5T.md §5.1, §6 and
§7; docs/ENGINE_ARCHITECTURE.md §3). These stages read stored fits, compute none and read no test-fold outcome.

    t_evaluate    Every comparator on the validation fold, §5.1's gates, the paired comparisons that the rule and the
                  attribution need, support strata, selection optimism and the stability of L between half folds.
    t_residuals   The shared and specific parts of the selected hybrid: stability, support, examples, disagreements, and
                  what the specific part adds to prediction. The last is exploratory and decides nothing.
    t_export      Artifacts of LR3, the control and the hybrid, the artifact and speed gates, and the rule's final answer
                  in outputs/models/index.json, which is written only when both models it names pass.

§5.1 as fixed before any full-scale result (D-143). "X - Y" is the mean of Y's per-game log loss minus X's, slope-calibrated
by cross-fitting, with a player-clustered 95% interval. X is not worse than Y if the interval reaches zero and its lower
bound is above -DELTA. A gate on an interval uses the interval, and the thin-support gate uses the slope itself. Usable
structure needs MIN_TABLES tables with L not zero and a game-weighted correlation of L between the half folds, over the
cells of those tables together, of at least MIN_CORRELATION. The median table's correlation is reported beside it.

Shared and specific parts are compared in the engine's own gauge: the pick-weighted gauge of the whole training fold,
applied to L and to R separately. The move is linear, so the two parts still add up to the exported pair table.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check
from scripts.q1_4 import m5, m5_d, m5_eval, m5_guard, m5_t, svd, tune
from scripts.q1_4 import m5_residuals as mr
from scripts.q1_4 import spectral as sp
from scripts.q1_4.evaluate import group_name
from src import dataset, logistic, lowrank
from src.engine import artifact, value
from src.evaluation import EPSILON, Stat, bonferroni_z, calibration, mean, reliability, sigmoid, subset_mean
from src.logistic import GROUP_BLOCK, GROUPS, Layout

DELTA = 0.5 * EPSILON
SLOPE_RANGE, THIN_RANGE, BIN_LIMIT, BINS = (0.97, 1.03), (0.95, 1.05), 0.01, 20
MIN_TABLES, MIN_CORRELATION = 13, 0.7
PARITY_DRAFTS, PARITY_LIMIT, SIZE_LIMIT_MB, SPEED_LIMIT_MS = 10_000, 1e-6, 20.0, 5.0
SCORE_LIMIT = 1e-9
TIMED_RUNS, VECTORS = 500, 200
MODELS = ("LR3", "control", "M5.2F")
PAIRS = (("M5.2F", "LR3"), ("control", "LR3"), ("M5.2F", "control"))
BASELINES = (("LR3", "count_pairs"), ("LR3", "pooled"), ("M5.2F", "count_pairs"), ("M5.2F", "pooled"), ("control", "pooled"),
             ("count_pairs", "count_strength"))
QUARTILES = "median pair count, quartile"
SUPPORT_EDGES = (0, 1, 10, 100, 1_000, 10_000, np.inf)
MIN_GAMES = 1_000
PLAYER_NAMES = {"FiddleSticks": "Fiddlesticks", "Renata": "Renata Glasc"}
EXAMPLES = (("Xayah with Rakan", "adc", "support", False, "Xayah", "Rakan"),
            ("Lucian with Nami", "adc", "support", False, "Lucian", "Nami"),
            ("Kog'Maw with Lulu", "adc", "support", False, "Kog'Maw", "Lulu"),
            ("Irelia vs Yone (mid lane)", "mid", "mid", True, "Irelia", "Yone"),
            ("Irelia vs Yone (top lane)", "top", "top", True, "Irelia", "Yone"),
            ("Renekton vs Ambessa (top lane)", "top", "top", True, "Renekton", "Ambessa"),
            ("Tristana vs Leona (adc vs support)", "adc", "support", True, "Tristana", "Leona"),
            ("Garen vs Camille (top lane)", "top", "top", True, "Garen", "Camille"),
            ("Kalista with Taric", "adc", "support", False, "Kalista", "Taric"),
            ("Vex vs Yasuo (mid lane)", "mid", "mid", True, "Vex", "Yasuo"),
            ("Lucian with Yuumi", "adc", "support", False, "Lucian", "Yuumi"),
            ("Jinx with Braum", "adc", "support", False, "Jinx", "Braum"))
SYNDRA_OPPONENTS = 12
TOP = 15


# §5.1, as pure functions.

def not_worse(e: dict) -> bool:
    return e["high"] >= 0 and e["low"] > -DELTA


def usable_structure(ranks, correlation: dict) -> bool:
    return bool(int(np.sum(np.asarray(ranks) > 0)) >= MIN_TABLES and (correlation["pooled"] or 0.0) >= MIN_CORRELATION)


def decide(gates: dict, paired: dict, thin: dict, structure: bool) -> dict:
    """§5.1's rule. gates {"control", "M5.2F": all gates passed}; paired the calibrated comparisons of PAIRS; thin the
    corrected calibrated "M5.2F - LR3" in the lowest support quartile."""
    out, reasons = {}, {}
    for name in ("M5.2F", "control"):
        against = paired[f"{name} - LR3"]
        if not gates[name]:
            out[name] = "out: failed a gate"
        elif not not_worse(against):
            out[name] = "out: worse than LR3, or possibly worse by more than delta"
        else:
            r = ["prediction"] if against["low"] > 0 else []
            if name == "M5.2F":
                r += ["thin pairs"] if thin["low"] > 0 else []
                r += ["usable structure"] if structure else []
            out[name], reasons[name] = "eligible" if r else "no reason to replace LR3", r
    eligible = [n for n in ("M5.2F", "control") if reasons.get(n)]
    versus = paired["M5.2F - control"]
    if len(eligible) == 2:
        if versus["low"] > 0:
            choice, why = "M5.2F", "both challengers have a reason, and M5.2F beats the control"
        elif structure and not_worse(versus):
            choice, why = "M5.2F", "both challengers have a reason, and M5.2F has usable structure and is not worse than the control"
        else:
            choice, why = "control", "both challengers have a reason, and the simpler control is not beaten"
    elif eligible:
        choice, why = eligible[0], f"the only challenger with a reason ({', '.join(reasons[eligible[0]])})"
    else:
        choice, why = "LR3", "no challenger passed every gate with a reason to replace the incumbent"
    return {"selected": choice, "why": why, "challengers": out, "reasons": reasons, "usable_structure": structure, "delta": DELTA,
            "not_worse": {k: not_worse(v) for k, v in paired.items()}}


def model_gates(q: np.ndarray, y: np.ndarray, player: np.ndarray, thin: np.ndarray, flags: list, converged_: bool) -> dict:
    """§5.1's statistical gates on slope-calibrated probabilities."""
    def slope(mask):
        a, b = calibration(q[mask], y[mask])
        return {"slope": est(b, player[mask]), "intercept": est(a, player[mask])}

    everyone, lowest = slope(np.ones(len(y), bool)), slope(thin)
    bins = reliability(q, y, BINS)
    outside = [i for i, b in enumerate(bins) if b["wilson"][0] > b["mean_q"] + BIN_LIMIT or b["wilson"][1] < b["mean_q"] - BIN_LIMIT]
    gap = max((b["win_rate"] - b["mean_q"] for b in bins), key=abs)
    s, t = everyone["slope"], lowest["slope"]
    ok = {"calibration slope": SLOPE_RANGE[0] <= s["low"] and s["high"] <= SLOPE_RANGE[1], "reliability": not outside,
          "thin support": THIN_RANGE[0] <= t["value"] <= THIN_RANGE[1], "interior optimum": not flags, "convergence": converged_}
    return {"ok": ok, "passed": all(ok.values()), "all_games": everyone, "thin_quartile": lowest, "largest_gap_points": 100 * gap,
            "bins_outside": outside, "flags": flags}


# Models as the study left them.

def converged(st, cfg, phi: np.ndarray, r: dict) -> dict:
    """The final fit's stop, its restart check and its objective recomputed on the CPU."""
    s, spec = st.sc.s, st.spec(cfg)
    f = lowrank.objective(spec, lowrank.cpu_pass(m5.train_problem(s, spec), s.base.threads), phi)[0]
    rel = abs(f - r["f"]) / abs(f)
    return {"f_relative": rel, "status": int(r["status"]), "restart_ok": bool(r["restart"]["ok"]),
            "ok": bool(rel <= m5.GPU_F_TOLERANCE and int(r["status"]) != 1 and r["restart"]["ok"])}


def load_models(cx) -> dict:
    """The study replayed: LR3, the control and the hybrid with their coefficient vectors, configurations and records."""
    if "models" not in cx.scopes:
        st = m5_t.full_study(cx, compute=False)
        pen = m5_t.penalty(cx, st)
        cfg, phi, r = st.selected()
        ct = m5_t.control_study(cx, st.sc, False, "control")
        cfg_c, phi_c, r_c = m5_t.control_selected(ct, cfg.eS)
        cx.scopes["models"] = {"study": st, "control_study": ct, "penalty": pen, "cfg": cfg, "phi": phi, "record": r, "control_cfg": cfg_c,
                               "control_phi": phi_c, "control_record": r_c,
                               "theta": {"LR3": st.sc.ref.theta, "control": lowrank.theta(ct.spec(cfg_c), phi_c),
                                         "M5.2F": lowrank.theta(st.spec(cfg), phi)}}
    return cx.scopes["models"]


def config_names(m: dict) -> dict:
    return {"M5.2F": m5.config_key(m["cfg"]), "control": m5.config_key(m["control_cfg"]), "LR3": m["study"].sc.ref.key}


def lr3_ridge(st) -> np.ndarray:
    exps = st.sc.lr3.get("exps", m5.SELECTED)
    return np.array([2.0 ** exps[m5.BLOCK_CLASS[b]] for b in GROUP_BLOCK]) * np.asarray(st.sc.s.base.pen["group_lambda"])


def champion_name(key: str) -> str:
    return PLAYER_NAMES.get(key) or svd.display(key)


def with_tables(layout: Layout, tables: np.ndarray) -> np.ndarray:
    """The coefficient vector with these (25, K, K) full tables and no strengths."""
    th = np.zeros(layout.size)
    for g in range(len(GROUPS)):
        th[layout.group_slice(g)] = lowrank.stored(tables[g], lowrank.is_lane(g)).ravel()
    return th


def gauged(layout: Layout, tables: np.ndarray, cc: np.ndarray) -> np.ndarray:
    """(25, K, K) full tables moved to the pick-weighted gauge of the counts cc."""
    fixed = logistic.gauge_fix(layout, with_tables(layout, tables), cc)
    return np.stack([sp.table(layout, fixed, g) for g in range(len(GROUPS))])


def split(st, cfg, phi: np.ndarray, cc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The shared and specific tables of a hybrid fit in the engine's gauge."""
    L, R = lowrank.decompose(st.spec(cfg), phi)
    return gauged(st.sc.s.base.layout, L, cc), gauged(st.sc.s.base.layout, R, cc)


def half_splits(cx, m: dict) -> dict:
    """{side: {"L", "R" in the engine's gauge, "theta", "ranks", "touched"}} of the half-fold hybrids. Each half's games are
    dropped before the next half loads, so the CPU memory limit holds at full scale."""
    if "half_splits" not in cx.scopes:
        cc, out = m["study"].sc.s.base.column_counts, {}
        for side, hs, phi, _ in m5_t.halves(cx, m["study"]):
            L, R = split(hs, m["cfg"], phi, cc)
            out[side] = {"L": L, "R": R, "theta": lowrank.theta(hs.spec(m["cfg"]), phi), "ranks": lowrank.ranks(hs.spec(m["cfg"]), phi), "touched": dict(hs.touched)}
            del hs, phi
            m5._poll()
        cx.scopes["half_splits"] = out
    return cx.scopes["half_splits"]


def games_per_cell(layout: Layout, cc: np.ndarray) -> np.ndarray:
    return np.stack([sp.cell_counts(layout, cc, g) for g in range(len(GROUPS))]).astype(np.float64)


def upper(g: int, a: np.ndarray) -> np.ndarray:
    """A table's cells once each: a lane's strict upper triangle, or every cell."""
    return a[np.triu_indices(len(a), 1)] if lowrank.is_lane(g) else a.ravel()


def table_correlations(A: np.ndarray, B: np.ndarray, n: np.ndarray, tables) -> dict:
    """The game-weighted correlation of A and B per table, pooled over the cells of `tables`, and its median over them. A
    table that is zero in A or B counts as 0 in the median. Weighted means are zero in this gauge, so none is removed."""
    per = [m5_t.weighted_corr(upper(g, n[g]), upper(g, A[g]), upper(g, B[g])) for g in range(len(GROUPS))]
    tables = [int(g) for g in tables]
    if not tables:
        return {"per_table": per, "pooled": None, "median": None, "tables": []}
    cat = [np.concatenate([upper(g, x[g]) for g in tables]) for x in (n, A, B)]
    return {"per_table": per, "pooled": m5_t.weighted_corr(*cat), "median": float(np.median([per[g] or 0.0 for g in tables])), "tables": tables}


# t_evaluate.

def attribution(cx, m: dict) -> dict:
    """Where the hybrid's raw gain over LR3 sits: LR3 with the hybrid's gauge-fixed tables swapped in for a set of tables,
    against LR3 (as m5_replan --part attribution did for the pilot)."""
    st = m["study"]
    b, va = st.sc.s.base, cx.data.validation
    fixed = {k: logistic.gauge_fix(b.layout, m["theta"][k], b.column_counts) for k in ("LR3", "M5.2F")}
    ranks, block = lowrank.ranks(st.spec(m["cfg"]), m["phi"]), np.array(GROUP_BLOCK)
    sets = {"tables with shared structure": ranks > 0, "tables without shared structure": ranks == 0, "lane tables": block == "lane",
            "cross-role tables": block == "cross_role", "ally tables": block == "ally"}
    lr3 = nll(tune.validation_logits(b, "LR3", m["theta"]["LR3"]), va.y)
    out = {}
    for name, mask in sets.items():
        th = fixed["LR3"].copy()
        for g in np.flatnonzero(mask):
            th[b.layout.group_slice(g)] = fixed["M5.2F"][b.layout.group_slice(g)]
        out[name] = {"tables": int(mask.sum()), **est(mean(lr3 - nll(tune.validation_logits(b, "LR3", th), va.y)), cx.data.player)}
    return out


def strata(loss: dict, med: np.ndarray, top: np.ndarray, player: np.ndarray) -> dict:
    """The calibrated comparisons by quartile of the games' median pair count and by the top-lane pair's count, with
    simultaneous (Bonferroni) 95% intervals within each definition. Quartile 1 is the thin-support gate's."""
    edges = np.quantile(med, [0.25, 0.5, 0.75])
    quartile = np.searchsorted(edges, med, side="left")
    defs = {QUARTILES: [(f"Q{i + 1}", quartile == i) for i in range(4)],
            "top-lane pair count": [("0", top == 0), ("1-99", (top >= 1) & (top < 100)), ("100-999", (top >= 100) & (top < 1_000)),
                                    ("1,000-9,999", (top >= 1_000) & (top < 10_000)), ("10,000+", top >= 10_000)]}
    out = {"quartile_edges": edges.tolist(), "definitions": {}}
    for name, bins in defs.items():
        z, rows = bonferroni_z(len(bins)), []
        for label, mask in bins:
            row = {"bin": label, "games": int(mask.sum())}
            for a, b in PAIRS:
                row[f"{a} - {b}"] = est(subset_mean(loss[b] - loss[a], mask), player, z) if mask.any() else None
            rows.append(row)
        out["definitions"][name] = {"z": z, "bins": rows}
    return out


def stage_evaluate(cx) -> dict:
    m5_t.ready(cx)
    m = load_models(cx)
    st, ct = m["study"], m["control_study"]
    b, va, player = st.sc.s.base, cx.data.validation, cx.data.player
    base = b.counts.alpha[va.platform]
    base_loss = nll(base, va.y)
    z, cmodels, skipped = m5_eval.counting_controls(b, smoke=cx.args.smoke)
    metrics, loss, slopes, gates = {"baseline": {"validation_log_loss": float(base_loss.mean())}}, {}, {}, {}
    for name, zz in z.items():
        metrics[name], loss[name] = m5_eval.model_metrics(zz, base_loss, cx.data), nll(zz, va.y)
    med, top = m5_eval.pair_counts(st.sc.s, va.champ, va.patch)
    thin = med <= np.quantile(med, 0.25)
    conv = {"LR3": {"ok": True, "source": "q1_4/tuning.json's final fit, recomputed at load (D-109)"},
            "control": converged(ct, m["control_cfg"], m["control_phi"], m["control_record"]), "M5.2F": converged(st, m["cfg"], m["phi"], m["record"])}
    flags = {"LR3": [], "control": ct.flags, "M5.2F": st.flags}
    for name in MODELS:
        zz = tune.validation_logits(b, "LR3", m["theta"][name])
        metrics[name], loss[name] = m5_eval.model_metrics(zz, base_loss, cx.data), nll(zz, va.y)
        zc, slopes[name] = m5_eval.calibrated(zz, base, va.y)
        cal = f"{name} (calibrated)"
        metrics[cal], loss[cal] = m5_eval.model_metrics(zc, base_loss, cx.data), nll(zc, va.y)
        gates[name] = model_gates(sigmoid(zc), va.y, player, thin, flags[name], conv[name]["ok"])
        m5._poll()
    spec = st.spec(m["cfg"])
    for keep, label in (("L", "M5.2F (R = 0)"), ("R", "M5.2F (L = 0)")):
        metrics[label] = m5_eval.model_metrics(tune.validation_logits(b, "LR3", m5_eval.theta_parts(spec, m["phi"], keep)), base_loss, cx.data)
    hard = []
    for name, rec in (("M5.2F", m["record"]["validation"]), ("control", m["control_record"]["validation"])):
        d = abs(float(loss[name].mean()) - rec)
        hard.append(check(f"{name}: rescored validation loss equals its fit record", d, "at most 1e-12", ok=d <= 1e-12))
    cx.hard.extend(hard)
    compare = {"raw": {f"{x} - {y}": est(mean(loss[y] - loss[x]), player) for x, y in (*PAIRS, *BASELINES) if x in loss and y in loss},
               "calibrated": {f"{x} - {y}": est(mean(loss[f"{y} (calibrated)"] - loss[f"{x} (calibrated)"]), player) for x, y in PAIRS}}
    layers = strata({k: loss[f"{k} (calibrated)"] for k in MODELS}, med, top, player)
    halves = half_splits(cx, m)
    ranks = lowrank.ranks(spec, m["phi"])
    corr = table_correlations(halves["A"]["L"], halves["B"]["L"], games_per_cell(b.layout, b.column_counts), np.flatnonzero(ranks > 0))
    structure = usable_structure(ranks, corr)
    cal_pairs = compare["calibrated"]
    decision = decide({k: gates[k]["passed"] for k in ("M5.2F", "control")}, cal_pairs,
                      layers["definitions"][QUARTILES]["bins"][0]["M5.2F - LR3"], structure)
    for k, e in cal_pairs.items():
        cx.log(f"calibrated {k}: {1e3 * e['value']:+.3f} [{1e3 * e['low']:+.3f}, {1e3 * e['high']:+.3f}] x 1e-3")
    cx.log(f"MILESTONE rule of §5.1 before the artifact gates: {decision['selected']} ({decision['why']})")
    total = cal_pairs["M5.2F - LR3"]["value"]
    fam, fam_c = st.hybrid_family(), m5_t.control_family(ct, m["cfg"].eS)
    optimism = m5_eval.optimism(st, cx.data, {"M52F": fam})
    optimism.update({"control": v for v in m5_eval.optimism(ct, cx.data, {"M52": fam_c}).values()})
    sensitivity = []
    for r in (st.record(fam, c) for c in st.done["M52F"]):
        rk = np.asarray(r["diagnostics"]["ranks"])
        sensitivity.append({"config": r["config"], "mode": r["mode"], "validation": r["validation"],
                            "against_selected": r["validation"] - m["record"]["validation"], "tables_with_L": int(np.sum(rk > 0)), "total_rank": int(rk.sum())})
    touched = {**st.touched, **{f"control:{k}": v for k, v in ct.touched.items()},
               **{f"half {side}:{k}": v for side, h in halves.items() for k, v in h["touched"].items()}}
    return m5_d._plain({
        "train_games": len(b.data.train.y), "validation_games": len(va.y), "selected": config_names(m),
        "counting_priors": {k: float(c.prior) for k, c in cmodels.items()}, "counting_skipped": skipped, "models": metrics, "paired": compare,
        "calibration_slopes": slopes, "gates": gates, "convergence": conv, "strata": layers, "thin_quartile_games": int(thin.sum()),
        "structure": {"ranks": {group_name(g): int(k) for g, k in enumerate(ranks)}, "tables_with_L": int(np.sum(ranks > 0)),
                      "correlation_between_halves": corr, "usable": structure},
        "decision": decision,
        "attribution": {"total": cal_pairs["M5.2F - LR3"], "revised_regularization": cal_pairs["control - LR3"],
                        "shared_structure": cal_pairs["M5.2F - control"],
                        "share_from_regularization": cal_pairs["control - LR3"]["value"] / total if total else None, "by_tables_raw": attribution(cx, m)},
        "tuning_gain": st.record(fam, m5_t.START)["validation"] - m["record"]["validation"], "sensitivity": sensitivity, "optimism": optimism,
        "training_log_loss": {k: m5_eval.train_loss(st.sc.s, m["theta"][k]) for k in MODELS}, "compute": m5_eval.costs(touched), "hard": hard})


# t_residuals.

def cell_row(g: int, x: int, y: int, parts: dict, n: np.ndarray, se: np.ndarray, names: list[str]) -> dict:
    row = {"table": group_name(g), "row": names[x], "col": names[y], "games": int(n[g, x, y]), "se": float(se[g, x, y])}
    for label, a in parts.items():
        row[label] = float(a[g, x, y])
    size = abs(row["L"]) + abs(row["R"])
    row["share_specific"] = abs(row["R"]) / size if size else None
    row["halves_agree"] = {p: bool(np.sign(row[f"{p}_A"]) == np.sign(row[f"{p}_B"]) == np.sign(row[p])) if row[p] else None for p in ("L", "R", "T")}
    return row


def top_cells(v: np.ndarray, n: np.ndarray, row, count: int = TOP) -> list[dict]:
    """row(g, x, y) of the cells with the largest |v| among pairs with MIN_GAMES games; a lane pair appears once, with the
    champion that v favours first."""
    found = []
    for g in range(len(GROUPS)):
        lane = lowrank.is_lane(g)
        a = np.where(n[g] >= MIN_GAMES, v[g], 0.0)
        a = np.triu(a, 1) if lane else a
        for flat in np.argsort(-np.abs(a), axis=None, kind="stable")[:count]:
            x, y = (int(i) for i in np.unravel_index(flat, a.shape))
            if a[x, y]:
                found.append((abs(a[x, y]), g, *((y, x) if lane and a[x, y] < 0 else (x, y))))
    found.sort(key=lambda t: -t[0])
    return [row(g, x, y) for _, g, x, y in found[:count]]


def support_table(flat: dict, seen: np.ndarray) -> list[dict]:
    """How large the parts are, and how often the half folds agree on their sign, by the number of games behind a pair."""
    out = []
    for lo, hi in zip(SUPPORT_EDGES[:-1], SUPPORT_EDGES[1:]):
        k = (flat["n"] >= lo) & (flat["n"] < hi) & seen
        row = {"from": lo, "to": None if hi == np.inf else hi, "cells": int(k.sum()), "games_share": float(flat["n"][k].sum() / flat["n"].sum())}
        if k.any():
            row.update({f"rms_{p}": float(np.sqrt(np.mean(flat[p][k] ** 2))) for p in ("T", "L", "R", "LR3")})
            size = np.abs(flat["L"][k]) + np.abs(flat["R"][k])
            row["specific_share_median"] = float(np.median(np.abs(flat["R"][k]) / np.maximum(size, 1e-12)))
            for p in ("L", "R", "T"):
                a, b = flat[f"{p}_A"][k], flat[f"{p}_B"][k]
                both = (a != 0) & (b != 0)
                row[f"halves_sign_agreement_{p}"] = float(np.mean(np.sign(a[both]) == np.sign(b[both]))) if both.any() else None
        out.append(row)
    return out


def variance_share(L: np.ndarray, R: np.ndarray, n: np.ndarray) -> float:
    """L's part of the game-weighted sum of squares of L and R, 0 when both are zero."""
    a, b = float((n * L * L).sum()), float((n * R * R).sum())
    return a / (a + b) if a + b > 0 else 0.0


def scales(x: np.ndarray, offset: np.ndarray, y: np.ndarray, steps: int = 50, chunk: int = 1 << 16) -> list[Stat]:
    """The coefficients of logit P(y = 1) = offset + x @ beta by Newton's method, with the logistic regression's influence
    values (evaluation.calibration for any number of columns). A right-sized part of a forecast has coefficient 1."""
    n, beta = len(y), np.zeros(x.shape[1])
    y = np.asarray(y, dtype=np.float64)

    def moments() -> tuple[np.ndarray, np.ndarray]:
        g, h = np.zeros(len(beta)), np.zeros((len(beta), len(beta)))
        for i in range(0, n, chunk):
            xi = x[i:i + chunk]
            p = sigmoid(offset[i:i + chunk] + xi @ beta)
            g += xi.T @ (y[i:i + chunk] - p)
            h += (xi * (p * (1 - p))[:, None]).T @ xi
        return g / n, h / n
    for _ in range(steps):
        g, h = moments()
        step = np.linalg.solve(h, g)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    else:
        raise RuntimeError(f"scales did not converge in {steps} steps")
    inverse, r = np.linalg.inv(moments()[1]), y - sigmoid(offset + x @ beta)
    return [Stat(float(b), (x @ inverse[j]) * r) for j, b in enumerate(beta)]


def specific_value(cx, m: dict, L: np.ndarray, R: np.ndarray, n: np.ndarray, halves: dict) -> dict:
    """What the specific part adds to the validation forecast, in the engine's gauge: the model with and without it, the same
    for the half-fold fits, the specific part added to the shared-only model for one support band of pairs at a time, and
    the multiplier that each part of each band would want, where MIN_GAMES validation games have such a pair (the other
    bands keep multiplier 1). Exploratory: §5.1 does not use it."""
    b, va, player = m["study"].sc.s.base, cx.data.validation, cx.data.player
    layout, cc, base = b.layout, b.column_counts, b.counts.alpha[va.platform]

    def draft(th: np.ndarray) -> np.ndarray:
        return tune.validation_logits(b, "LR3", th) - base

    def strengths(theta: np.ndarray) -> np.ndarray:
        th = logistic.gauge_fix(layout, theta, cc).copy()
        th[layout.strength_size:] = 0.0
        return draft(th)

    def against_shared(whole: np.ndarray, shared: np.ndarray) -> dict:
        cal = [nll(m5_eval.calibrated(base + z, base, va.y)[0], va.y) for z in (whole, shared)]
        return {"raw": est(mean(nll(base + shared, va.y) - nll(base + whole, va.y)), player), "calibrated": est(mean(cal[1] - cal[0]), player),
                "shared_only_log_loss": {"raw": float(nll(base + shared, va.y).mean()), "calibrated": float(cal[1].mean())}}
    own = strengths(m["theta"]["M5.2F"])
    bands = [(lo, hi, (n >= lo) & (n < hi)) for lo, hi in zip(SUPPORT_EDGES[:-1], SUPPORT_EDGES[1:])]
    parts = {p: [draft(with_tables(layout, np.where(k, t, 0.0))) for _, _, k in bands] for p, t in (("L", L), ("R", R))}
    shared = own + sum(parts["L"])
    whole = shared + sum(parts["R"])
    worst = float(np.abs(whole - draft(m["theta"]["M5.2F"])).max())
    cx.hard.append(check("strengths, shared and specific parts add up to the hybrid's log-odds", worst, f"at most {SCORE_LIMIT:g}", ok=worst <= SCORE_LIMIT))
    out = {"whole_against_shared_only": against_shared(whole, shared), "halves": {}, "bands": []}
    for side, h in halves.items():
        s = strengths(h["theta"]) + draft(with_tables(layout, h["L"]))
        out["halves"][side] = against_shared(s + draft(with_tables(layout, h["R"])), s)
    shared_loss = nll(base + shared, va.y)
    used = [(p, i) for p in ("L", "R") for i in range(len(bands)) if np.count_nonzero(parts[p][i]) >= MIN_GAMES]
    x = np.column_stack([np.ones(len(va.y)), own, *(parts[p][i] for p, i in used)])
    rest = sum((parts[p][i] for p in ("L", "R") for i in range(len(bands)) if (p, i) not in used), np.zeros(len(va.y)))
    fitted = dict(zip(["intercept", "strengths", *used], scales(x, base + rest, va.y)))
    for i, (lo, hi, _) in enumerate(bands):
        row = {"from": lo, "to": None if hi == np.inf else hi, "games_with_such_a_pair": int(np.count_nonzero(parts["L"][i]))}
        row["specific_added"] = est(mean(shared_loss - nll(base + shared + parts["R"][i], va.y)), player)
        for p in ("L", "R"):
            row[f"scale_{p}"] = est(fitted[p, i], player) if (p, i) in fitted else None
        out["bands"].append(row)
    out.update(scale_strengths=est(fitted["strengths"], player), intercept=est(fitted["intercept"], player))
    return out


def stage_residuals(cx) -> dict:
    m5_t.ready(cx)
    m = load_models(cx)
    st, cfg = m["study"], m["cfg"]
    b, seen_roles = st.sc.s.base, st.sc.s.seen
    names = [champion_name(c[1]) for c in dataset.codes(cx.args.root)["champion"]]
    cc, n = b.column_counts, games_per_cell(b.layout, b.column_counts)
    spec, groups = st.spec(cfg), range(len(GROUPS))
    ranks = lowrank.ranks(spec, m["phi"])
    tables = np.flatnonzero(ranks > 0)
    L, R = split(st, cfg, m["phi"], cc)
    halves = half_splits(cx, m)
    (La, Ra), (Lb, Rb) = ((halves[side]["L"], halves[side]["R"]) for side in ("A", "B"))
    lr3 = gauged(b.layout, np.stack([sp.table(b.layout, m["theta"]["LR3"], g) for g in groups]), cc)
    parts = {"T": L + R, "L": L, "R": R, "T_A": La + Ra, "T_B": Lb + Rb, "L_A": La, "L_B": Lb, "R_A": Ra, "R_B": Rb, "LR3": lr3}
    se = 1.0 / np.sqrt(n / 4 + spec.mu[:, None, None])
    half = {"L": (La, Lb), "R": (Ra, Rb), "T": (parts["T_A"], parts["T_B"])}
    corr = {p: table_correlations(*half[p], n, tables if p == "L" else groups) for p in half}
    ranks_half = {side: h["ranks"] for side, h in halves.items()}

    fam, variants = st.hybrid_family(), []
    for c in st.done["M52F"]:
        distance = sum(abs(getattr(c, f) - getattr(cfg, f)) / m5_t.STEPS[f] for f in m5_t.STEPS)
        if distance != 1:
            continue
        r = st.record(fam, c)
        Lv, Rv = split(st, c, st.sc.store.theta(r["key"]), cc)
        row = {"config": m5.config_key(c), "validation_difference": r["validation"] - m["record"]["validation"], "shared_share_of_variance": variance_share(Lv, Rv, n)}
        for p, here, there in (("L", L, Lv), ("R", R, Rv), ("T", L + R, Lv + Rv)):
            t = table_correlations(here, there, n, tables if p == "L" else groups)
            row[p] = {"pooled": t["pooled"], "median": t["median"]}
        variants.append(row)

    flat = {k: np.concatenate([upper(g, a[g]) for g in groups]) for k, a in (*parts.items(), ("n", n))}
    seen = np.concatenate([upper(g, np.outer(seen_roles[a], seen_roles[c])) for g, (a, c, _) in enumerate(GROUPS)])

    def row(g: int, x: int, y: int) -> dict:
        return cell_row(g, x, y, parts, n, se, names)

    code, role = {nm: i for i, nm in enumerate(names)}, artifact.ROLES.index
    examples = [{"label": label, **row(GROUPS.index((role(a), role(c), enemy)), code[x], code[y])}
                for label, a, c, enemy, x, y in EXAMPLES if x in code and y in code]
    mid, syndra = GROUPS.index((2, 2, True)), []
    if "Syndra" in code:
        who = code["Syndra"]
        syndra = [row(mid, who, int(y)) for y in np.argsort(-n[mid, who], kind="stable")[:SYNDRA_OPPONENTS]]
    opposed = np.sign(L) * np.sign(R) < 0
    unseen = seen & (flat["n"] == 0)
    stable = [group_name(g) for g in tables if min(corr["L"]["per_table"][g] or 0.0, corr["R"]["per_table"][g] or 0.0) >= MIN_CORRELATION]
    return m5_d._plain({
        "config": m5.config_key(cfg), "gauge": "pick-weighted gauge of the whole training fold, L and R separately",
        "tables": [{"table": group_name(g), "rank": int(ranks[g]), "rank_A": int(ranks_half["A"][g]), "rank_B": int(ranks_half["B"][g]),
                    "shared_share_of_variance": variance_share(L[g], R[g], n[g]), **{f"corr_{p}": corr[p]["per_table"][g] for p in corr}} for g in groups],
        "shared_share_of_variance": variance_share(L, R, n), "between_halves": {p: {k: corr[p][k] for k in ("pooled", "median")} for p in corr},
        "replication_of_top_cells": {p: mr.replication(*half[p], n, MIN_GAMES)["pooled"]["average"] for p in half} if (n >= MIN_GAMES).any() else None,
        "between_penalties": variants, "support": support_table(flat, seen), "examples": examples, "syndra": syndra,
        "general": top_cells(L, n, row), "exceptional": top_cells(R, n, row), "exceptional_by_z": top_cells(R / se, n, row),
        "disagreements": {"share_of_games": float(np.sum(flat["n"] * (np.sign(flat["L"]) * np.sign(flat["R"]) < 0)) / flat["n"].sum()),
                          "largest": top_cells(np.where(opposed, np.sign(L) * np.minimum(np.abs(L), np.abs(R)), 0.0), n, row)},
        "unseen_pairs": {"cells": int(unseen.sum()), "rms_L": float(np.sqrt(np.mean(flat["L"][unseen] ** 2))) if unseen.any() else None,
                         "largest_L": float(np.abs(flat["L"][unseen]).max()) if unseen.any() else None},
        "tables_whose_split_is_stable": stable, "specific_value": specific_value(cx, m, L, R, n, halves),
        "limits": ("The split into shared and specific comes from the prior, not from the game. Every number is an association in patches 16.19 "
                   "to 16.23. Duo queue, champion mains and counterpicks are not randomized, and the data has no pick order.")})


# t_export.

def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=m5_guard.REPO).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def manifest_of(cx, m: dict, name: str, evaluation: dict, slope: float) -> dict:
    """Everything the engine and a later reader need to know about one model."""
    st, ct = m["study"], m["control_study"]
    b, codes = st.sc.s.base, dataset.codes(cx.args.root)
    exps = st.sc.lr3.get("exps", m5.SELECTED)
    ridge, eS = {"LR3": (lr3_ridge(st), exps["S"]), "control": (ct.spec(m["control_cfg"]).mu, m["control_cfg"].eS),
                 "M5.2F": (st.spec(m["cfg"]).mu, m["cfg"].eS)}[name]
    alpha = np.asarray(b.counts.alpha, dtype=np.float64)
    games = np.bincount(b.data.train.platform, minlength=len(alpha)).astype(np.float64)
    met = evaluation["models"][f"{name} (calibrated)"]
    training = {"config": config_names(m)[name], "games": len(b.data.train.y), "games_sha256": st.sc.s.games_sha,
                "code_sha256": m5.code_sha(m5.FILES + m5_t.FILES), "git_commit": git_commit(), "study": "docs/research/Q1.4_M5T.md"}
    if name == "M5.2F":
        spec = st.spec(m["cfg"])
        training.update(factor_penalty=spec.gamma.tolist(), mu_eb=np.asarray(m["penalty"]["mu_eb"]).tolist(), ranks=lowrank.ranks(spec, m["phi"]).tolist())
    return {"model": {"LR3": "LR3: logistic regression on champions and pairs", "control": "LR3 with the pooled ridge estimate",
                      "M5.2F": "M5.2F: shared structure plus specific pairs"}[name], "kind": "hybrid" if name == "M5.2F" else "pairwise",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "champions": [{"code": i, "riot_id": c[0], "key": c[1], "name": champion_name(c[1])} for i, c in enumerate(codes["champion"])],
            "roles": list(artifact.ROLES), "patches": list(codes["patch"]), "servers": list(codes["platform"]),
            "role_pairs": [{"first": artifact.ROLES[a], "second": artifact.ROLES[c], "enemy": bool(e)} for a, c, e in GROUPS],
            "baseline": {"log_odds_by_server": alpha.tolist(), "unknown_server": float(alpha @ games / games.sum()),
                         "meaning": "blue's log-odds before the draft, by server; unknown_server is the game-weighted mean"},
            "calibration": {"slope": slope, "applies_to": "the draft part: strengths and pairs",
                            "fitted_on": f"{len(cx.data.validation.y)} validation games", "cross_fitted": evaluation["calibration_slopes"][name]},
            "penalties": {"strength": float(2.0 ** eS * b.pen["strength_lambda"]), "pair": np.asarray(ridge, dtype=np.float64).tolist(),
                          "use": "a cell's approximate variance is 1 / (games / 4 + penalty)"},
            "gauge": "pick-weighted: a champion's pair terms average 0 over the partners it met, a role's strengths over its picks",
            "dataset": json.loads(json.dumps(b.data.sources, default=str)), "training": training,
            "validation": {"log_loss": met["validation_log_loss"], "auc": met["auc"], "accuracy": met["accuracy"], "brier": met["brier"],
                           "calibration": met["calibration"], "delta_over_baseline": met["delta"], "note": "this model was tuned on these games"},
            "limits": "Associations in games of these patches and servers. Not the effect of making a pick, and no evidence for other patches."}


def arrays_of(m: dict, name: str) -> dict:
    st = m["study"]
    layout, cc = st.sc.s.base.layout, st.sc.s.base.column_counts
    fixed = logistic.gauge_fix(layout, m["theta"][name], cc)
    shape = (layout.patches, 5, layout.champions)
    out = {"strength": fixed[:layout.strength_size].reshape(shape), "pairs": np.stack([sp.table(layout, fixed, g) for g in range(len(GROUPS))]),
           "strength_support": np.rint(cc[:layout.strength_size]).reshape(shape), "support": np.rint(games_per_cell(layout, cc))}
    if name == "M5.2F":
        out["shared"] = split(st, m["cfg"], m["phi"], cc)[0]
    return out


def milliseconds(seconds: list) -> dict:
    ms = 1e3 * np.asarray(seconds)
    return {"median_ms": float(np.median(ms)), "p95_ms": float(np.quantile(ms, 0.95)), "max_ms": float(ms.max()), "runs": len(ms)}


def timed(times: list, fn, *a):
    t = time.perf_counter()
    out = fn(*a)
    times.append(time.perf_counter() - t)
    return out


def unplayed_pair(model: value.PairwiseModel, art: artifact.Artifact) -> dict | None:
    """What the engine says about one pair no training game had: its value, and support that names it as unseen."""
    for i, j, g, _ in model._pairs:
        x, y = np.nonzero(art.support[g] == 0)
        different = np.flatnonzero(x != y)
        if len(different):
            x, y = int(x[different[0]]), int(y[different[0]])
            picks = [None] * 10
            picks[i] = x
            s = model.support(value.Draft(tuple(picks), 0, 0), j)
            return {"table": group_name(g), "pair": [model.champions[x], model.champions[y]], "value": float(art.pairs[g, x, y]),
                    "unseen_pairs": int(s.unseen_pairs[y]), "fewest_pair_games": int(s.fewest_pair_games[y]), "se": float(s.se[y])}
    return None


def verify_artifact(cx, m: dict, name: str, folder: Path, slope: float, rows: np.ndarray) -> dict:
    """The artifact read back by the engine against the training code: parity, antisymmetry, baseline, calibration,
    incremental scores, additivity, unplayed pairs, size and speed."""
    b, va = m["study"].sc.s.base, cx.data.validation
    t0 = time.perf_counter()
    art = artifact.load(folder)
    model = value.PairwiseModel(art)
    load_seconds = time.perf_counter() - t0
    champ, patch, server = va.champ[rows], va.patch[rows], va.platform[rows]
    base = b.counts.alpha[server]
    raw = logistic.logits(b.layout, logistic.MODELS["LR3"], m["theta"][name], champ, patch, base, 1)
    mine = model.log_odds_many(champ, patch, server)
    parity = float(np.abs(sigmoid(mine) - sigmoid(base + slope * (raw - base))).max())
    swapped = model.log_odds_many(np.concatenate([champ[:, 5:], champ[:, :5]], 1), patch, server)
    swap = float(np.abs((mine - base) + (swapped - base)).max())
    rng, K = np.random.default_rng(0), len(model.champions)
    times: dict[str, list] = {"candidates": [], "log_odds": [], "terms": [], "all ten slots": []}
    worst = {"incremental": 0.0, "terms": 0.0, "single": 0.0, "baseline": 0.0}
    for i in range(min(TIMED_RUNS, len(rows))):
        d, slot = value.Draft(tuple(int(c) for c in champ[i]), int(patch[i]), int(server[i])), int(rng.integers(10))
        whole = timed(times["log_odds"], model.log_odds, d)
        change = timed(times["candidates"], model.candidates, d, slot)
        terms = timed(times["terms"], model.terms, d)
        timed(times["all ten slots"], lambda: [model.candidates(d, s) for s in range(10)])
        without = model.log_odds(d._replace(picks=tuple(None if s == slot else c for s, c in enumerate(d.picks))))
        boards = np.repeat(np.array(d.picks)[None], K, 0)
        boards[:, slot] = np.arange(K)
        legal = np.isfinite(change)
        full = model.log_odds_many(boards, np.full(K, d.patch), np.full(K, d.server))
        for key, v in (("incremental", np.abs(without + change - full)[legal].max()), ("terms", abs(sum(x.value for x in terms) - whole)),
                       ("single", abs(whole - mine[i])), ("baseline", abs(model.log_odds(value.Draft((None,) * 10, d.patch, d.server)) - b.counts.alpha[d.server]))):
            worst[key] = max(worst[key], float(v))
    mb, speed, vectors, unplayed = artifact.size_bytes(folder) / 1e6, {k: milliseconds(v) for k, v in times.items()}, value.self_check(model, art.vectors), unplayed_pair(model, art)
    slowest = speed["candidates"]["p95_ms"]

    def limit(what: str, v: float, most: float) -> dict:
        return check(f"artifact {folder.name}: {what}", v, f"at most {most:g}", ok=v <= most)

    checks = [limit(f"largest probability difference from the training code on {len(rows):,} drafts", parity, PARITY_LIMIT),
              limit("team-swap antisymmetry of the draft part", swap, SCORE_LIMIT), limit("size in MB", mb, SIZE_LIMIT_MB),
              limit("all candidates for a slot, 95th percentile in ms on one thread", slowest, SPEED_LIMIT_MS),
              limit("incremental scores against full rescoring", worst["incremental"], SCORE_LIMIT), limit("terms add up to the log-odds", worst["terms"], SCORE_LIMIT),
              limit("one draft against the batch path", worst["single"], SCORE_LIMIT), limit("an empty draft gives the server's baseline", worst["baseline"], 1e-12),
              limit("its own test vectors", vectors, PARITY_LIMIT)]
    if unplayed is not None:
        checks.append(check(f"artifact {folder.name}: an unplayed pair is reported as unseen, with 0 games",
                            [unplayed["unseen_pairs"], unplayed["fewest_pair_games"]], [1, 0]))
    held = [a for a in (model._S, model._T, model._NS, model._NT, model._shared) if a is not None]
    return {"version": model.version, "folder": str(folder), "parity": parity, "swap": swap, "worst": worst, "size_mb": mb, "load_ms": 1e3 * load_seconds,
            "speed": speed, "arrays_in_memory_mb": sum(a.nbytes for a in held) / 1e6, "unplayed_pair": unplayed, "checks": checks,
            "passed": all(c["ok"] for c in checks)}


def models_root(cx) -> Path:
    return cx.root / "models" if cx.args.smoke else Path("outputs/models")


def evaluation_record(cx) -> dict:
    """t_evaluate's record: this run's in a smoke run, the plan's t6_evaluate in a real one."""
    if cx.args.smoke:
        return json.loads((cx.root / "stages" / cx.args.name / "t_evaluate.json").read_text(encoding="utf-8"))
    return json.loads((cx.root / "t6_evaluate.json").read_text(encoding="utf-8"))["stages"]["t_evaluate"]


def stage_export(cx) -> dict:
    m5_t.ready(cx)
    m, ev = load_models(cx), evaluation_record(cx)
    b, va = m["study"].sc.s.base, cx.data.validation
    cx.hard.append(check("the evaluation describes the models exported", ev["selected"], config_names(m)))
    base = b.counts.alpha[va.platform]
    rows = np.sort(np.random.default_rng(0).choice(len(va.y), min(PARITY_DRAFTS, len(va.y)), replace=False))
    pick = rows[np.unique(np.linspace(0, len(rows) - 1, min(VECTORS, len(rows))).astype(int))]
    out, versions = {}, {}
    for name in MODELS:
        m5._poll()
        zz = tune.validation_logits(b, "LR3", m["theta"][name])
        slope = float(counting.calibrate(zz - base, base, va.y))
        manifest = manifest_of(cx, m, name, ev, slope)
        first, last = (p.replace(".", "") for p in (manifest["patches"][0], manifest["patches"][-1]))
        digest = m5.vector_sha(np.concatenate([m["theta"][name], [slope]]))[:8]
        manifest["version"] = versions[name] = f"{name.lower().replace('.', '')}-{first}-{last}-{digest}"
        vectors = {"picks": va.champ[pick].tolist(), "patch": va.patch[pick].tolist(), "server": va.platform[pick].tolist(),
                   "log_odds": (base[pick] + slope * (zz[pick] - base[pick])).tolist(),
                   "note": "calibrated log-odds for blue from the training code; picks from blue top to blue support, then red"}
        folder = artifact.save(models_root(cx), manifest, arrays_of(m, name), vectors)
        out[name] = verify_artifact(cx, m, name, folder, slope, rows)
        cx.hard.extend(out[name]["checks"])
        cx.log(f"artifact {versions[name]}: parity {out[name]['parity']:.1e}, {out[name]['size_mb']:.1f} MB, candidates "
               f"{out[name]['speed']['candidates']['median_ms']:.3f} ms, passed {out[name]['passed']}")
    gates = {k: ev["gates"][k]["passed"] and out[k]["passed"] for k in ("M5.2F", "control")}
    final = decide(gates, ev["paired"]["calibrated"], ev["strata"]["definitions"][QUARTILES]["bins"][0]["M5.2F - LR3"], ev["structure"]["usable"])
    cx.hard.append(check("the choice of model stands after the artifact and speed gates", final["selected"], ev["decision"]["selected"]))
    index = None
    if out[final["selected"]]["passed"] and out["LR3"]["passed"]:
        index = artifact.write_index(models_root(cx), versions[final["selected"]], versions["LR3"])
        cx.log(f"MILESTONE exported: the engine loads {versions[final['selected']]}, fallback {versions['LR3']}")
    return m5_d._plain({"artifacts": out, "versions": versions, "decision": final, "index": index and str(index)})
