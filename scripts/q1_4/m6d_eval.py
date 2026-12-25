"""Checkpoint D's evaluation (docs/research/Q1.4_M6.md §D3): the seed curve through 50, the configurations at matched size,
heterogeneous against homogeneous ensembles, incremental value over checkpoint C's candidate, and the selection of §D3.6.
CPU only, run through scripts/q1_4/m6d.py. Reads training and validation games, never a test-fold outcome.

Scoring is checkpoint C's: every forecast gets a constant and one weight per component, fitted on the other half of the
validation games (m6_eval.blended), and every gain is against the engine scored the same way. Effects are read memory-mapped
and averaged in float64, so seventy members never sit in private memory at once.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

from src import splits
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5_t_eval, m6_eval, m6b, m6b_eval, m6c, m6c_eval, m6d
from scripts.q1_4.m5_eval import CALIBRATION_KEY
from src.evaluation import mean, subset_mean

SIZES = (1, 2, 3, 5, 10, 15, 20, 30, 40, 50)
SUBSETS, SUBSET_KEY = 20, 0x4D36D
DIVERSE = ("P32", "P128", "W1", "W03")
DECAYS = ("W03", "W1")
MATCHED = 5
ALPHA, MARGIN, SIMPLER = 0.05, 0.02e-3, 0.005e-3
C_CANDIDATE, C_SEEDS = 0.680713, 20


def holm(p: dict[str, float], alpha: float = ALPHA) -> dict[str, dict]:
    """Holm's step-down adjustment of one-sided p-values: adjusted p and whether each hypothesis is rejected at alpha."""
    order, m, running, out = sorted(p, key=p.get), len(p), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[k]))
        out[k] = {"p": p[k], "adjusted": running, "rejected": running < alpha}
    return out


def one_sided_p(e: dict) -> float:
    """P(Z > value / se) for an improvement estimate, normal approximation."""
    return 0.5 * math.erfc(e["value"] / e["se"] / math.sqrt(2)) if e["se"] > 0 else (0.0 if e["value"] > 0 else 1.0)


def fit_curve(g: dict[int, float]) -> dict:
    """Least squares of G(N) = G_inf - b / N over the sizes given."""
    n = np.array(sorted(g), dtype=np.float64)
    v = np.array([g[int(k)] for k in n])
    (g_inf, b), *_ = np.linalg.lstsq(np.column_stack([np.ones(len(n)), -1.0 / n]), v, rcond=None)
    return {"g_inf": float(g_inf), "b": float(b), "residual_rms": float(np.sqrt(np.mean((g_inf - b / n - v) ** 2))), "sizes": [int(k) for k in n]}


def select(rows: dict[str, dict], fits: dict[str, int], weights: dict[str, int]) -> str | None:
    """§D3.6: among the qualifying candidates, the largest improvement; within SIMPLER of it, fewer fits, then fewer weights."""
    ok = {k: r for k, r in rows.items() if r["qualifies"]}
    if not ok:
        return None
    best = max(r["improvement"]["value"] for r in ok.values())
    near = [k for k, r in ok.items() if r["improvement"]["value"] >= best - SIMPLER]
    return min(near, key=lambda k: (fits[k], weights[k], -ok[k]["improvement"]["value"]))


class Members:
    """The fits' validation effects by configuration, memory-mapped in seed order."""

    def __init__(self, out: Path, names: dict[str, list[str]]):
        self.names = names
        self.maps = {k: [np.load(out / "fits" / f"{m6b.slug(n)}.f.npy", mmap_mode="r") for n in v] for k, v in names.items()}

    def average(self, picks: list[tuple[str, int]]) -> np.ndarray:
        """Equal-weight mean of the members (configuration, index in its seed order), in float64."""
        s = np.zeros(len(self.maps[picks[0][0]][0]))
        for k, i in picks:
            s += self.maps[k][i]
        return s / len(picks)

    def spread(self, picks: list[tuple[str, int]], centre: np.ndarray) -> float:
        """Root mean square over games and members of each member's distance from the ensemble's mean (the ambiguity)."""
        return float(np.sqrt(np.mean([np.mean((self.maps[k][i] - centre) ** 2) for k, i in picks])))


def picks(config: str, indices) -> list[tuple[str, int]]:
    return [(config, i) for i in indices]


def stage_evaluate(out: Path, data: q14.Data, args, names: dict[str, list[str]] | None = None) -> dict:
    """names defaults to the fits stage's record; the exploratory reading (m6d_interim) passes the fits it found stored."""
    names = names or json.loads((out / "fits.json").read_text(encoding="utf-8"))["fits"]
    M = Members(out, names)
    diverse = tuple(k for k in DIVERSE if k in names)
    n_p, n_d = len(names["P"]), min(len(names[k]) for k in diverse)
    engine, base, hard = m6c_eval.engine_parts(data, args.smoke)
    y, player = data.validation.y, data.player
    thin = m6_eval.thin_games(data.validation.champ)
    half = splits.unit(np.arange(len(y)), CALIBRATION_KEY) < 0.5
    E = engine - base
    ref = nll(m6_eval.blended(base, [E], y), y)
    loss_const = nll(m6_eval.with_constant(engine, y), y)
    if not args.smoke:
        drift = abs(float(loss_const.mean()) - m6_eval.ENGINE_LOSS)
        hard.append(check(f"the engine model's validation loss against the recorded {m6_eval.ENGINE_LOSS}", drift, "at most 1e-6", ok=drift <= 1e-6))

    def z_of(parts):
        return m6_eval.blended(base, parts, y)

    def loss(parts) -> np.ndarray:
        return nll(z_of(parts), y)

    def gain(parts) -> float:
        return float((ref - loss(parts)).mean())

    def full(parts) -> tuple[dict, np.ndarray]:
        row, l = m6b_eval.describe(z_of(parts), y, player, thin, ref)
        row["weights_whole_fold"] = [est(s, player) for s in m5_t_eval.scales(np.column_stack([np.ones(len(y)), *parts]), base, y)[1:]]
        return row, l

    def diff(a: np.ndarray, b: np.ndarray) -> dict:
        """b's improvement over a: mean of a's loss minus b's, with its player-clustered interval."""
        return est(mean(a.astype(np.float64) - b.astype(np.float64)), player)

    def halves(a: np.ndarray, b: np.ndarray) -> list[float]:
        d = a.astype(np.float64) - b.astype(np.float64)
        return [float(d[half].mean()), float(d[~half].mean())]

    # D3.1: the seed curve.
    sizes = tuple(n for n in SIZES if n <= n_p)
    draws = m6c_eval.subsets(n_p, sizes, SUBSETS, SUBSET_KEY)
    curve, kept = {}, {}
    for n in sizes:
        rows, avg = {"alone": [], "blend": []}, {"alone": np.zeros(len(y)), "blend": np.zeros(len(y))}
        for q in draws[n]:
            pbar = M.average(picks("P", [s - 1 for s in q]))
            for form, parts in (("alone", [pbar]), ("blend", [E, pbar])):
                g = ref - loss(parts)
                avg[form] += g / len(draws[n])
                rows[form].append({"seeds": list(q), "gain": float(g.mean())})
        nested = M.average(picks("P", range(n)))
        entry = {"subsets": len(draws[n])}
        for form, parts in (("alone", [nested]), ("blend", [E, nested])):
            gains = np.array([r["gain"] for r in rows[form]])
            row, l = full(parts)
            if n in (MATCHED, C_SEEDS, n_p):
                kept[(form, n)] = l
            entry[form] = {"mean": float(gains.mean()), "sd": float(gains.std(ddof=1)) if len(gains) > 1 else None, "min": float(gains.min()),
                           "max": float(gains.max()), "mean_interval": est(mean(avg[form]), player), "subsets": rows[form], "nested": row}
        curve[n] = entry
    g_curve = {form: {n: curve[n][form]["mean"] for n in sizes} for form in ("alone", "blend")}
    c_eval = None if args.smoke else json.loads((m6c.OUT / "evaluate.json").read_text(encoding="utf-8"))
    seed_curve = {"fit": {form: fit_curve(g_curve[form]) for form in g_curve} if len(sizes) >= 3 else None}
    if c_eval is not None and n_p == SIZES[-1]:
        c_fit = c_eval["rules"]["C3.2 diminishing returns"]
        seed_curve["c_forecast"] = {form: {str(n): {"forecast": c_fit[form]["g_inf"] - c_fit[form]["b"] / n, "measured": g_curve[form][n]} for n in (30, 40, 50)}
                                    for form in ("alone", "blend")}
        seed_curve["increment_50_over_20"] = {form: {"measured": diff(kept[(form, 20)], kept[(form, n_p)]),
                                                     "forecast": c_fit[form]["b"] * (1 / 20 - 1 / 50)} for form in ("alone", "blend")}
    if c_eval is not None:
        for form in ("alone", "blend"):
            drift = abs(curve[20][form]["nested"]["against engine"]["value"] - c_eval["curve"]["20"][form]["nested"]["against engine"]["value"])
            hard.append(check(f"checkpoint C's 20-seed {form} gain reproduced", drift, "at most 1e-9", ok=drift <= 1e-9))

    # D3.2: configurations at matched size.
    configs = {"P": list(range(min(MATCHED, n_p)))} | {k: list(range(n_d)) for k in diverse}
    means, matched, rows5, losses5 = {}, {}, {}, {}
    for k, idx in configs.items():
        by_subset = {}
        for r in sorted({1, 2, 3, len(idx)} & set(range(1, len(idx) + 1))):
            for q in itertools.combinations(idx, r):
                f = M.average(picks(k, q))
                by_subset[q] = {"alone": gain([f]), "blend": gain([E, f])}
        singles = {form: [by_subset[(i,)][form] for i in idx] for form in ("alone", "blend")}
        sub = {form: {r: float(np.mean([v[form] for q, v in by_subset.items() if len(q) == r])) for r in sorted({len(q) for q in by_subset})}
               for form in ("alone", "blend")}
        means[k] = M.average(picks(k, idx))
        rows5[k] = {}
        for form, parts in (("alone", [means[k]]), ("blend", [E, means[k]])):
            row, losses5[(form, k)] = full(parts)
            rows5[k][form] = {"single_seed_gains": singles[form], "single_seed_mean": float(np.mean(singles[form])), "average": row,
                              "subset_means": sub[form], "curve": fit_curve(sub[form]) if len(idx) >= 3 else None}
        matched[k] = {form: diff(losses5[(form, "P")], losses5[(form, k)]) for form in ("alone", "blend")} if k != "P" else None
    ranks = {form: {"single seed": sorted(configs, key=lambda k: -rows5[k][form]["single_seed_mean"]),
                    "five seeds": sorted(configs, key=lambda k: -rows5[k][form]["average"]["against engine"]["value"]),
                    "extrapolated": sorted(configs, key=lambda k: -(rows5[k][form]["curve"] or {"g_inf": -1})["g_inf"])} for form in ("alone", "blend")}
    labels = list(configs)
    corr = np.corrcoef(np.stack([means[k] for k in labels]))
    rms = [[float(np.sqrt(np.mean((means[a] - means[b]) ** 2))) for b in labels] for a in labels]
    within = {}
    for k, idx in configs.items():
        cs = [float(np.corrcoef(M.maps[k][i], M.maps[k][j])[0, 1]) for i, j in itertools.combinations(idx, 2)]
        within[k] = float(np.mean(cs)) if cs else None

    # D3.3: heterogeneous against homogeneous at matched count.
    diverse_members = [m for k in diverse for m in picks(k, range(n_d))]
    mix = {min(MATCHED, n_p) + len(diverse_members): picks("P", range(min(MATCHED, n_p))) + diverse_members,
           n_p: picks("P", range(max(n_p - len(diverse_members), 1))) + diverse_members}
    counts = sorted(c for c in mix if c <= n_p)
    sets = {f"Mix{c}": mix[c] for c in counts} | {f"P{c}": picks("P", range(c)) for c in counts}
    pairs = [(f"Mix{c}", f"P{c}") for c in counts]
    mixed, mixed_loss, ambiguity, avgs = {}, {}, {}, {}
    for name, members in sets.items():
        avgs[name] = M.average(members)
        ambiguity[name] = M.spread(members, avgs[name])
        mixed[name] = {"members": len(members)}
        for form, parts in (("alone", [avgs[name]]), ("blend", [E, avgs[name]])):
            row, mixed_loss[(form, name)] = full(parts)
            mixed[name][form] = row
    hetero = {f"{h} against {p}": {form: diff(mixed_loss[(form, p)], mixed_loss[(form, h)]) for form in ("alone", "blend")}
              for h, p in pairs}

    # D3.4: incremental value over checkpoint C's candidate.
    p20 = M.average(picks("P", range(min(C_SEEDS, n_p))))
    k0 = kept[("blend", min(C_SEEDS, n_p))]
    controls = {"control: M6-P seeds 21 to 25": picks("P", range(C_SEEDS, C_SEEDS + MATCHED))} if n_p >= C_SEEDS + MATCHED else {}
    controls |= {k: picks(k, range(n_d)) for k in diverse}
    added, added_loss = {}, {}
    for name, members in controls.items():
        added_loss[name] = loss([E, p20, M.average(members)])
        added[name] = {"added gain": diff(k0, added_loss[name])}
    control = next((k for k in controls if k.startswith("control")), None)
    increments = {k: diff(added_loss[control], added_loss[k]) for k in diverse} if control else {}
    adjusted = holm({k: one_sided_p(v) for k, v in increments.items()})
    del added_loss

    # D3.5 and D3.6: candidates for export.
    all70 = M.average([m for k in names for m in picks(k, range(len(names[k])))])
    comps = {"K1": [avgs[f"P{n_p}"]], "K2": [avgs[pairs[0][0]]], "K3": [all70], "K4": [avgs[f"P{n_p}"], *(means[k] for k in diverse)]}
    fits_n = {"K1": n_p, "K2": len(sets[pairs[0][0]]), "K3": sum(len(v) for v in names.values()), "K4": n_p + len(diverse_members)}
    weights_n = {k: 1 + len(v) for k, v in comps.items()}
    refs = {}
    if not args.smoke:
        S, R = m6c_eval.b_component("S"), m6c_eval.b_component("R")
        all_b, with_s = loss([E, R, S, M.average(picks("P", range(3)))]), loss([E, S, p20])
        del R
        for name, l, key in (("B's full ensemble", all_b, "B's full ensemble"), ("C's candidate + B's attention", with_s, "candidate + B's attention")):
            drift = abs(float((ref - l).mean()) - c_eval["references"][key]["against engine"]["value"])
            hard.append(check(f"checkpoint C's reference '{name}' reproduced", drift, "at most 1e-9", ok=drift <= 1e-9))
        refs = {"B's full ensemble": all_b.astype(np.float32), "C's candidate + B's attention": with_s.astype(np.float32)}
        del all_b, with_s, S
    z0 = z_of([E, p20])
    cands = {}
    for k, parts in comps.items():
        row_b, lb = full([E, *parts])
        row_a, la = full(parts)
        zk = z_of([E, *parts])
        imp = diff(k0, lb)
        cands[k] = {"fits": fits_n[k], "weights": weights_n[k], "blend": row_b, "alone": row_a, "engine adds": diff(la, lb), "improvement": imp,
                    "halves": halves(k0, lb), "rms_logodds_from_c": float(np.sqrt(np.mean((zk - z0) ** 2))), "corr_logodds_with_c": float(np.corrcoef(zk, z0)[0, 1]),
                    "against references": {r: diff(l, lb) for r, l in refs.items()}}
        del zk, la, lb
    adj_k = holm({k: one_sided_p(c["improvement"]) for k, c in cands.items()})
    for k, c in cands.items():
        c["holm"] = adj_k[k]
        c["qualifies"] = bool(adj_k[k]["rejected"] and c["improvement"]["value"] >= MARGIN and min(c["halves"]) > 0 and c["blend"]["gates"]["passed"])
    chosen = select(cands, fits_n, weights_n)
    form = None if chosen is None else ("blend" if cands[chosen]["engine adds"]["low"] > 0 else "alone")

    # Hypotheses.
    hyp = {}
    if "increment_50_over_20" in seed_curve:
        inc = seed_curve["increment_50_over_20"]
        hyp["H-D1 the curve follows C's fit"] = {form_: {**inc[form_], "refuted": bool(not inc[form_]["measured"]["low"] <= inc[form_]["forecast"] <= inc[form_]["measured"]["high"])}
                                                 for form_ in ("alone", "blend")}
    single_best = max(("P", *DECAYS), key=lambda k: rows5[k]["alone"]["single_seed_mean"])
    weaker_win = [k for k in DECAYS if matched[k]["alone"]["low"] > 0]
    p_wins = all(matched[k]["alone"]["high"] < 0 for k in DECAYS)
    hyp["H-D2 ensembles prefer weaker decay"] = {"best single seed": single_best, "weaker decays beating 0.3 at five seeds": weaker_win,
                                                 "0.3 beats both at five seeds": p_wins,
                                                 "verdict": "supported" if weaker_win and single_best == "P" else "refuted" if p_wins else "inconclusive"}
    passed = [k for k in adjusted if adjusted[k]["rejected"]]
    hyp["H-D3 diversity adds more than seeds"] = {"supported for": passed, "verdict": ("supported" if passed else "refuted") if adjusted else "not tested: no seeds 21 to 25"}

    return {"engine_constant_only": float(loss_const.mean()), "fits": names, "sizes": list(sizes), "subset_key": hex(SUBSET_KEY),
            "curve": {str(n): v for n, v in curve.items()}, "seed_curve": seed_curve,
            "configs": {"rows": rows5, "matched_against_P": matched, "ranks": ranks, "labels": labels, "correlation": corr.tolist(), "rms_difference": rms,
                        "within_config_seed_correlation": within},
            "heterogeneous": {"sets": {k: [list(m) for m in v] for k, v in sets.items()}, "rows": mixed, "ambiguity": ambiguity, "comparisons": hetero},
            "incremental": {"added": added, "increments": increments, "holm": adjusted},
            "candidates": cands, "selection": {"chosen": chosen, "form": form, "margin": MARGIN, "alpha": ALPHA},
            "reference_losses": {"C's candidate": float(k0.mean()), **{k: float(v.mean()) for k, v in refs.items()}},
            "hypotheses": hyp, "hard": hard}
