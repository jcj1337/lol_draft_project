"""Checkpoint C's evaluation (docs/research/Q1.4_M6.md §C3): seed averages of M6-P of every size, alone and blended with the
engine, over reproducible random subsets; the comparisons; the rules of §C3. CPU only, run through scripts/q1_4/m6c.py.
Reads training and validation games, never a test-fold outcome.

Scoring is checkpoint B's (m6b_eval): every forecast gets a constant and one weight per component, fitted on the other half of
the validation games (m6_eval.blended), and every gain is against the engine scored the same way.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5_t_eval, m6_eval, m6b, m6b_eval
from src.engine import artifact, value
from src.evaluation import mean

SIZES = (1, 2, 3, 5, 10, 15, 20)
SUBSETS, SUBSET_KEY = 20, 0x4D36C
TAU, DELTA, TIE = 0.01e-3, 0.1e-3, 1e-9
H_C3_GAP = 0.07e-3
FORECAST = {"alone at 20": 0.41e-3, "blend at 20": (0.62e-3, 0.65e-3)}


def subsets(seeds: int = 20, sizes: tuple = SIZES, draws: int = SUBSETS, key: int = SUBSET_KEY) -> dict[int, list[tuple[int, ...]]]:
    """Per size, the seed sets whose averages estimate it: every single seed at size 1, the full set at size `seeds`, and
    otherwise `draws` distinct sets (or every set, when fewer exist) drawn without replacement by default_rng(key), in a fixed
    order that no score influences."""
    rng, out = np.random.default_rng(key), {}
    for n in sizes:
        if n == 1:
            out[n] = [(s,) for s in range(1, seeds + 1)]
        elif n == seeds:
            out[n] = [tuple(range(1, seeds + 1))]
        else:
            found: list[tuple[int, ...]] = []
            while len(found) < min(draws, math.comb(seeds, n)):
                q = tuple(sorted(int(x) + 1 for x in rng.choice(seeds, n, replace=False)))
                if q not in found:
                    found.append(q)
            out[n] = found
    return out


def choose_size(g_blend: dict[int, float]) -> int:
    """C3.1: the size with the largest mean blended gain, ties within TIE going to the smaller size."""
    best = max(g_blend.values())
    return min(n for n, g in g_blend.items() if g >= best - TIE)


def diminishing(g: dict[int, float]) -> dict:
    """C3.2: least squares of G(N) = G_inf - b / N over the grid's means, and the predicted gain left after 20 seeds."""
    n = np.array(sorted(g), dtype=np.float64)
    (g_inf, b), *_ = np.linalg.lstsq(np.column_stack([np.ones(len(n)), -1.0 / n]), np.array([g[int(k)] for k in n]), rcond=None)
    fitted = g_inf - b / n
    return {"g_inf": float(g_inf), "b": float(b), "left_after_20": float(b / 20), "worth_more_seeds": bool(b / 20 >= TAU),
            "residual_rms": float(np.sqrt(np.mean((fitted - np.array([g[int(k)] for k in n])) ** 2)))}


def engine_parts(data: q14.Data, smoke: bool) -> tuple[np.ndarray, np.ndarray, list]:
    """The engine's validation log-odds and the server baseline: checkpoint B's stored offsets, so B's scores reproduce exactly,
    checked against the engine's artifact; in a smoke run the artifact's alone."""
    model = value.PairwiseModel(artifact.load_selected())
    va = data.validation
    mine, base = model.log_odds_many(va.champ, va.patch, va.platform), model._baseline[va.platform.astype(np.intp)]
    if smoke:
        return mine, base, []
    z = np.load(m6b.OUT / "offsets.npz")
    engine, stored_base = z["v engine"].astype(np.float64), z["v baseline"].astype(np.float64)
    drift = float(max(np.abs(engine - mine).max(), np.abs(stored_base - base).max()))
    return engine, stored_base, [check("checkpoint B's stored engine offsets match the engine's artifact", drift, "at most 1e-6", ok=drift <= 1e-6)]


def seed_effects(out: Path, names: list[str]) -> np.ndarray:
    """(seeds, games) validation effects of the fits, in seed order, float32 as the fits stored them."""
    return np.stack([m6b_eval.effect(out, n).astype(np.float32) for n in names])


def b_component(family: str) -> np.ndarray:
    """Checkpoint B's seed average of a chosen network family, read from B's own store."""
    fam = m6b_eval.finals(m6b.OUT)[family]
    return np.mean([m6b_eval.effect(m6b.OUT, n) for n in fam["finals"][fam["chosen"]]], axis=0)


def stage_evaluate(out: Path, data: q14.Data, args) -> dict:
    seeds = json.loads((out / "seeds.json").read_text(encoding="utf-8"))["fits"]
    F = seed_effects(out, seeds)
    engine, base, hard = engine_parts(data, args.smoke)
    y, player = data.validation.y, data.player
    thin = m6_eval.thin_games(data.validation.champ)
    E = engine - base
    loss_const = nll(m6_eval.with_constant(engine, y), y)
    ref = nll(m6_eval.blended(base, [E], y), y)
    if not args.smoke:
        drift = abs(float(loss_const.mean()) - m6_eval.ENGINE_LOSS)
        hard.append(check(f"the engine model's validation loss against the recorded {m6_eval.ENGINE_LOSS}", drift, "at most 1e-6", ok=drift <= 1e-6))

    def loss(parts: list[np.ndarray]) -> np.ndarray:
        return nll(m6_eval.blended(base, parts, y), y)

    def full(parts: list[np.ndarray]) -> tuple[dict, np.ndarray]:
        row, l = m6b_eval.describe(m6_eval.blended(base, parts, y), y, player, thin, ref)
        fitted = m5_t_eval.scales(np.column_stack([np.ones(len(y)), *parts]), base, y)
        row["weights_whole_fold"] = [est(s, player) for s in fitted[1:]]
        row["constant_whole_fold"] = est(fitted[0], player)
        return row, l.astype(np.float64)

    engine_row, _ = m6b_eval.describe(m6_eval.blended(base, [E], y), y, player, thin, ref)
    engine_row["log_loss_constant_only"] = float(loss_const.mean())

    n_seeds = len(seeds)
    sizes = tuple(n for n in SIZES if n <= n_seeds) if args.smoke else SIZES
    draws = subsets(n_seeds, sizes)
    curve, nested_loss = {}, {}
    for n in sizes:
        rows, avg_gain = {"alone": [], "blend": []}, {"alone": np.zeros(len(y)), "blend": np.zeros(len(y))}
        for q in draws[n]:
            pbar = F[[s - 1 for s in q]].mean(0, dtype=np.float64)
            for form, parts in (("alone", [pbar]), ("blend", [E, pbar])):
                gain = ref - loss(parts)
                avg_gain[form] += gain / len(draws[n])
                rows[form].append({"seeds": list(q), "gain": float(gain.mean())})
        nested = F[:n].mean(0, dtype=np.float64)
        entry = {"subsets": len(draws[n])}
        for form, parts in (("alone", [nested]), ("blend", [E, nested])):
            gains = np.array([r["gain"] for r in rows[form]])
            row, nested_loss[(form, n)] = full(parts)
            entry[form] = {"mean": float(gains.mean()), "sd": float(gains.std(ddof=1)) if len(gains) > 1 else None, "min": float(gains.min()),
                           "max": float(gains.max()), "mean_interval": est(mean(avg_gain[form]), player), "subsets": rows[form], "nested": row}
        curve[n] = entry
        del avg_gain

    g_blend = {n: curve[n]["blend"]["mean"] for n in sizes}
    g_alone = {n: curve[n]["alone"]["mean"] for n in sizes}
    n_star = choose_size(g_blend)
    cand_blend, cand_alone = nested_loss[("blend", n_star)], nested_loss[("alone", n_star)]
    engine_adds = est(mean(cand_alone - cand_blend), player)
    form = "blend" if engine_adds["low"] > 0 else "alone"
    candidate = cand_blend if form == "blend" else cand_alone
    cand_row = curve[n_star][form]["nested"]

    complementary = {n: est(mean(nested_loss[("alone", n)] - nested_loss[("blend", n)]), player) for n in sizes}
    three = nested_loss[("blend", 3)] if 3 in sizes else None
    refs = {}
    if not args.smoke:
        S, R, P3 = b_component("S"), b_component("R"), F[:3].mean(0, dtype=np.float64)
        all_b = loss([E, R, S, P3])
        b_eval = json.loads((m6b.OUT / "evaluate.json").read_text(encoding="utf-8"))["ensembles"]
        for name, l in (("All components", all_b), ("Factorization + neural pairs", three)):
            drift = abs(float((ref - l).mean()) - b_eval[name]["against engine"]["value"])
            hard.append(check(f"checkpoint B's '{name}' reproduced", drift, "at most 1e-9", ok=drift <= 1e-9))
        with_s = loss([E, S, F[:n_star].mean(0, dtype=np.float64)])
        refs = {"three-seed blend (B15)": {"log_loss": float(three.mean()), "candidate minus it": est(mean(three - candidate), player)},
                "B's full ensemble": {"log_loss": float(all_b.mean()), "candidate minus it": est(mean(all_b - candidate), player),
                                      "against engine": est(mean(ref - all_b), player)},
                "candidate + B's attention": {"log_loss": float(with_s.mean()), "attention adds": est(mean(candidate - with_s), player),
                                              "against engine": est(mean(ref - with_s), player)}}
        del S, R

    single = curve[1]["alone"]["subsets"]
    seed_gains = np.array([r["gain"] for r in single])
    rules = {"C3.1 size": {"n_star": n_star, "g_blend": g_blend},
             "C3.2 diminishing returns": {"blend": diminishing(g_blend), "alone": diminishing(g_alone)} if len(sizes) >= 3 else None,
             "C3.3 blend or alone": {"engine_adds": engine_adds, "form": form},
             "C3.4 gates (statistical part)": {"passed": bool(cand_row["gates"]["passed"])},
             "C3.5 recommendation": {"against engine": cand_row["against engine"], "recommended": bool(cand_row["gates"]["passed"] and cand_row["against engine"]["low"] > 0)}}
    if refs:
        adds = refs["candidate + B's attention"]["attention adds"]
        rules["C3.6 attention gap"] = {"attention adds": adds, "priority": bool(adds["low"] >= DELTA)}
    hypotheses = {}
    if not args.smoke:
        h1 = est(mean(nested_loss[("alone", 3)] - nested_loss[("alone", 20)]), player)
        hypotheses = {"H-C1 the seed average improves with size": {"twenty minus three, alone": h1, "refuted": bool(h1["low"] <= 0)},
                      "H-C2 the engine stays complementary at 20 seeds": {"engine adds at 20": complementary[20], "refuted": bool(complementary[20]["low"] <= 0)},
                      "H-C3 more pair estimators approach B's full ensemble": {"20-seed blend minus full ensemble": est(mean(all_b - nested_loss[("blend", 20)]), player),
                                                                              "limit": -H_C3_GAP, "supported": bool(float((all_b - nested_loss[("blend", 20)]).mean()) > -H_C3_GAP)},
                      "forecast": {"alone at 20": {"forecast": FORECAST["alone at 20"], "measured": g_alone[20]},
                                   "blend at 20": {"forecast": FORECAST["blend at 20"], "measured": g_blend[20]}}}
    return {"engine": engine_row, "engine_constant_only": float(loss_const.mean()), "seeds": seeds, "sizes": list(sizes), "subset_key": hex(SUBSET_KEY),
            "curve": {str(n): v for n, v in curve.items()}, "complementary": {str(n): v for n, v in complementary.items()},
            "seed_variability": {"single_seed_gains": seed_gains.tolist(), "sd": float(seed_gains.std(ddof=1)), "min": float(seed_gains.min()),
                                 "max": float(seed_gains.max()), "blend_single_seed_gains": [r["gain"] for r in curve[1]["blend"]["subsets"]],
                                 "effect_correlation_mean": float(np.mean(np.corrcoef(F)[np.triu_indices(n_seeds, 1)]))},
            "candidate": {"n": n_star, "form": form, "seeds": list(range(1, n_star + 1)), "row": cand_row},
            "references": refs, "rules": rules, "hypotheses": hypotheses, "hard": hard}
