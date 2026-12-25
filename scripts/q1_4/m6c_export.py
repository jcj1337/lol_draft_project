"""Checkpoint C's export (docs/research/Q1.4_M6.md §C4): the candidate selected by m6c_eval as one format-2 artifact in
outputs/models, beside the others, and the checks of §C3.4. CPU only, run through scripts/q1_4/m6c.py. index.json is never
written, so the engine keeps loading the selected artifact.

    strength[p] = w_E strength_E[p] + w_P mean_s strength_s[p]
    pairs[p, g] = w_E pairs_E[g]    + w_P mean_s pairs_s[p, g]          then the engine's gauge, patch by patch
    baseline    = the engine's baseline + c                             slope 1

The seeds' tables are m6b_export.tables, so the artifact is the uncompressed ensemble rewritten as sums, and the checks compare
it with the networks themselves.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from scripts.q1_3.benchmark import nll
from scripts.q1_3.splits import check
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5_t_eval, m6b_eval, m6b_export, m6c_eval, spectral
from src import logistic, lowrank, transformer
from src.engine import artifact, value
from src.evaluation import accuracy, auc, brier, sigmoid
from src.logistic import GROUPS, Layout

MODELS = Path("outputs/models")
PARITY_DRAFTS, VECTORS, TIMED_RUNS = 10_000, 200, 500
PARITY_LIMIT, SCORE_LIMIT, SPEED_LIMIT_MS, TABLE_LIMIT = 1e-6, 1e-9, 5.0, 20_000_000
STATUS = "candidate for review; not selected (outputs/models/index.json is unchanged)"


def mean_tables(networks: list[tuple[transformer.Spec, dict]]) -> tuple[np.ndarray, np.ndarray]:
    """The arithmetic mean of the seeds' float64 strength (P, 5, K) and pair (P, 25, K, K) tables."""
    S = T = None
    for spec, params in networks:
        s, t = m6b_export.tables(spec, params)
        S, T = (s, t) if S is None else (S + s, T + t)
    return S / len(networks), T / len(networks)


def counts(engine: artifact.Artifact, patch: int) -> np.ndarray:
    """gauge_fix's counts for one patch: the patch's strength counts and the pooled pair counts, as the engine's gauge uses."""
    n = engine.support.astype(np.float64)
    return np.concatenate([engine.strength_support[patch].astype(np.float64).ravel(),
                           *((np.triu(n[g], 1) if lowrank.is_lane(g) else n[g]).ravel() for g in range(len(GROUPS)))])


def gauged(S: np.ndarray, T: np.ndarray, engine: artifact.Artifact) -> tuple[np.ndarray, np.ndarray]:
    """(S, T) moved to the engine's pick-weighted gauge patch by patch; every complete draft keeps its log-odds."""
    K = S.shape[-1]
    layout = Layout(1, K)
    S2, T2 = np.empty_like(S), np.empty_like(T)
    for p in range(S.shape[0]):
        theta = np.concatenate([S[p].ravel(), *(lowrank.stored(T[p, g], lowrank.is_lane(g)).ravel() for g in range(len(GROUPS)))])
        fixed = logistic.gauge_fix(layout, theta, counts(engine, p))
        S2[p] = fixed[:layout.strength_size].reshape(S.shape[1:])
        T2[p] = np.stack([spectral.table(layout, fixed, g) for g in range(len(GROUPS))])
    return S2, T2


def blend(engine: artifact.Artifact, w_e: float, w_p: float, S_p: np.ndarray, T_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 tables of the blend, in the engine's gauge."""
    S = w_e * engine.strength.astype(np.float64) + w_p * S_p
    T = w_e * engine.pairs.astype(np.float64)[None] + w_p * T_p
    S, T = gauged(S, T, engine)
    return S.astype("<f4"), T.astype("<f4")


def uncompressed(engine_model: value.PairwiseModel, networks: list, weights: dict, champ, patch, server) -> np.ndarray:
    """The candidate's log-odds from its parts: the engine's artifact and every seed's numpy network, in float64."""
    E = engine_model.log_odds_many(champ, patch, server) - engine_model._baseline[server]
    f = np.mean([transformer.forward(spec, p, champ, patch) for spec, p in networks], axis=0) if weights["w_p"] else 0.0
    return engine_model._baseline[server] + weights["c"] + weights["w_e"] * E + weights["w_p"] * f


def load_networks(out: Path, names: list[str]) -> list[tuple[transformer.Spec, dict]]:
    found = []
    for name in names:
        rec = m6b_eval.record(out, name)
        found.append((transformer.Spec(**rec["spec"]), {k: v.astype(np.float64) for k, v in np.load(out / "fits" / f"{rec['slug']}.npz").items()}))
    return found


def manifest(engine: artifact.Artifact, version: str, weights: dict, cand: dict, seeds: list[dict], metrics: dict, cross: dict) -> dict:
    m = engine.manifest
    b = m["baseline"]
    c = weights["c"]
    return {"version": version, "model": f"the engine's model blended with the mean of {len(seeds)} M6-P networks, as per-patch pair tables",
            "kind": "pairwise", **{k: m[k] for k in ("champions", "roles", "patches", "servers", "role_pairs", "dataset", "limits")},
            "gauge": m["gauge"] + "; per patch for the pairs, with the pooled pair counts",
            "baseline": {**b, "log_odds_by_server": [x + c for x in b["log_odds_by_server"]], "unknown_server": b["unknown_server"] + c,
                         "intercept": b["intercept"] + c, "blend_constant": c,
                         "meaning": b["meaning"] + " Plus the blend's constant c, fitted with the weights."},
            "calibration": {"slope": 1.0, "intercept_in_baseline": m["calibration"]["intercept_in_baseline"] + c,
                            "applies_to": "the weights and the constant are inside the tables and the baseline; the slope is 1",
                            "blend": {**weights, "fitted_on": "all 1,146,704 validation games (in sample)", "cross_fitted_scores": cross}},
            "penalties": {**m["penalties"], "note": "the engine's penalties, which give value.Term's approximate standard errors; the networks have none"},
            "training": {"components": {"engine": {"version": m["version"], "manifest_sha256": m["manifest_sha256"]},
                                        "networks": seeds}, "candidate": cand, "git_commit": m5_t_eval.git_commit()},
            "validation": {**metrics, "note": "the exported artifact on the validation games whose outcomes also fitted its three blend numbers; "
                                              "the cross-fitted scores in calibration.blend are the ones to compare"},
            "derived_from": {"version": m["version"], "change": "strength and pairs are the blend's; the support files and penalties are the engine's"},
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": STATUS}


def verify(folder: Path, engine_model: value.PairwiseModel, networks: list, weights: dict, champ, patch, server) -> tuple[dict, list]:
    """§C3.4's checks of the artifact as the engine reads it."""
    t0 = time.perf_counter()
    art = artifact.load(folder)
    model, load_ms = value.PairwiseModel(art), 1e3 * (time.perf_counter() - t0)
    mine, ref = model.log_odds_many(champ, patch, server), uncompressed(engine_model, networks, weights, champ, patch, server)
    base = model._baseline[server]
    swapped = model.log_odds_many(np.concatenate([champ[:, 5:], champ[:, :5]], 1), patch, server)
    rng, K = np.random.default_rng(0), len(model.champions)
    times = {"candidates": [], "log_odds": [], "terms": [], "all ten slots": [], "engine candidates": []}
    worst = {"incremental": 0.0, "terms": 0.0, "partial terms": 0.0, "single": 0.0, "baseline": 0.0}
    for i in range(min(TIMED_RUNS, len(champ))):
        d, slot = value.Draft(tuple(int(c) for c in champ[i]), int(patch[i]), int(server[i])), int(rng.integers(10))
        whole = m5_t_eval.timed(times["log_odds"], model.log_odds, d)
        change = m5_t_eval.timed(times["candidates"], model.candidates, d, slot)
        m5_t_eval.timed(times["engine candidates"], engine_model.candidates, d, slot)
        terms = m5_t_eval.timed(times["terms"], model.terms, d)
        m5_t_eval.timed(times["all ten slots"], lambda: [model.candidates(d, s) for s in range(10)])
        without = model.log_odds(d._replace(picks=tuple(None if s == slot else c for s, c in enumerate(d.picks))))
        partial = d._replace(picks=tuple(c if rng.random() < 0.5 else None for c in d.picks))
        boards = np.repeat(np.array(d.picks)[None], K, 0)
        boards[:, slot] = np.arange(K)
        legal = np.isfinite(change)
        full = model.log_odds_many(boards, np.full(K, d.patch), np.full(K, d.server))
        for key, v in (("incremental", np.abs(without + change - full)[legal].max()), ("terms", abs(sum(x.value for x in terms) - whole)),
                       ("partial terms", abs(sum(x.value for x in model.terms(partial)) - model.log_odds(partial))), ("single", abs(whole - mine[i])),
                       ("baseline", abs(model.log_odds(value.Draft((None,) * 10, d.patch, d.server)) - model.baseline(d.server)))):
            worst[key] = max(worst[key], float(v))
    speed = {k: m5_t_eval.milliseconds(v) for k, v in times.items()}
    table_bytes = art.strength.nbytes + art.pairs.nbytes
    parity = float(np.abs(sigmoid(mine) - sigmoid(ref)).max())
    swap = float(np.abs((mine - base) + (swapped - base)).max())
    vectors = value.self_check(model, art.vectors)

    def limit(what: str, v: float, most: float) -> dict:
        return check(f"artifact {folder.name}: {what}", v, f"at most {most:g}", ok=v <= most)
    checks = [limit(f"largest probability difference from the uncompressed ensemble on {len(champ):,} validation drafts", parity, PARITY_LIMIT),
              limit("team-swap antisymmetry of the draft part", swap, SCORE_LIMIT), limit("strength and pair tables in bytes", table_bytes, TABLE_LIMIT),
              limit("all candidates for a slot, 95th percentile in ms on one thread", speed["candidates"]["p95_ms"], SPEED_LIMIT_MS),
              limit("incremental scores against full rescoring", worst["incremental"], SCORE_LIMIT),
              limit("terms add up to the log-odds, complete drafts", worst["terms"], SCORE_LIMIT),
              limit("terms add up to the log-odds, partial drafts", worst["partial terms"], SCORE_LIMIT),
              limit("one draft against the batch path", worst["single"], SCORE_LIMIT), limit("an empty draft gives the server's baseline", worst["baseline"], 1e-12),
              limit("its own test vectors", vectors, PARITY_LIMIT)]
    return {"version": model.version, "format": art.manifest["format"], "parity": parity, "parity_log_odds": float(np.abs(mine - ref).max()), "swap": swap,
            "worst": worst, "speed": speed, "load_ms": load_ms, "table_bytes": int(table_bytes), "folder_bytes": artifact.size_bytes(folder),
            "vectors": vectors}, checks


def network_latency(networks: list, champ: np.ndarray) -> dict:
    """The uncompressed ensemble's cost for one slot's candidates: every seed's numpy network on one CPU thread."""
    K, times = networks[0][0].champions, []
    for i in range(20):
        c = np.repeat(champ[i][None], K, 0)
        c[:, 2] = np.arange(K)
        t0 = time.perf_counter()
        for spec, p in networks:
            transformer.forward(spec, p, c, np.zeros(K, np.intp))
        times.append(time.perf_counter() - t0)
    return m5_t_eval.milliseconds(times)


def compatibility() -> tuple[list, list]:
    rows, hard = [], []
    for folder in sorted(p for p in MODELS.iterdir() if (p / "manifest.json").exists()):
        art = artifact.load(folder)
        worst = value.self_check(value.PairwiseModel(art), art.vectors)
        rows.append({"version": folder.name, "format": art.manifest["format"], "self_check": worst})
        hard.append(check(f"{folder.name} loads under the new code and matches its own test vectors", worst, f"at most {PARITY_LIMIT:g}", ok=worst <= PARITY_LIMIT))
    return rows, hard


def stage_export(out: Path, data: q14.Data, args) -> dict:
    ev = json.loads((out / "evaluate.json").read_text(encoding="utf-8"))
    cand, seeds_all = ev["candidate"], ev["seeds"]
    names = seeds_all[:cand["n"]]
    engine = artifact.load_selected()
    engine_model = value.PairwiseModel(engine)
    va = data.validation
    engine_z, base, _ = m6c_eval.engine_parts(data, args.smoke)
    E = engine_z - base
    F = np.mean([m6b_eval.effect(out, n) for n in names], axis=0)
    blend_parts = cand["form"] == "blend"
    fitted = m5_t_eval.scales(np.column_stack([np.ones(len(va.y)), *([E] if blend_parts else []), F]), base, va.y)
    weights = {"c": fitted[0].value, "w_e": fitted[1].value if blend_parts else 0.0, "w_p": fitted[-1].value}

    networks = load_networks(out, names)
    S_p, T_p = mean_tables(networks)
    S, T = blend(engine, weights["w_e"], weights["w_p"], S_p, T_p)
    S_again, T_again = blend(engine, weights["w_e"], weights["w_p"], *mean_tables(load_networks(out, names)))
    reproducible = S.tobytes() == S_again.tobytes() and T.tobytes() == T_again.tobytes()
    del S_again, T_again, S_p, T_p
    version = f"m6blend{cand['n']}-1619-1623-{m6b_export._sha(S.tobytes() + T.tobytes())[:8]}"

    rows = np.random.default_rng(0).choice(len(va.y), PARITY_DRAFTS, replace=False)
    champ, patch, server = va.champ[rows].astype(np.intp), va.patch[rows].astype(np.intp), va.platform[rows].astype(np.intp)
    vec = rows[:VECTORS]
    vectors = {"picks": va.champ[vec].astype(int).tolist(), "patch": va.patch[vec].astype(int).tolist(), "server": va.platform[vec].astype(int).tolist(),
               "log_odds": uncompressed(engine_model, networks, weights, champ[:VECTORS], patch[:VECTORS], server[:VECTORS]).tolist(),
               "note": "the candidate's log-odds for blue from its parts (the engine's artifact and every seed's numpy network, float64); "
                       "picks from blue top to blue support, then red"}

    seeds_meta = [{"name": n, "fingerprint": m6b_eval.record(out, n)["fingerprint"]} for n in names]
    cross = {"against engine": cand["row"]["against engine"], "log_loss": cand["row"]["log_loss"], "thin": cand["row"]["thin"]}
    arrays = {"strength": S, "pairs": T, "strength_support": engine.strength_support, "support": engine.support}
    draft_manifest = manifest(engine, version, weights, {"n": cand["n"], "form": cand["form"]}, seeds_meta, {}, cross)
    in_memory = value.PairwiseModel(artifact.Artifact(draft_manifest, S, T, engine.strength_support, engine.support, None, vectors))
    model_z = in_memory.log_odds_many(va.champ, va.patch, va.platform)
    q, y = sigmoid(model_z), va.y
    gpu_z = base + weights["c"] + weights["w_e"] * E + weights["w_p"] * F
    metrics = {"log_loss": float(nll(model_z, y).mean()), "accuracy": accuracy(q, y), "brier": float(brier(q, y).mean()), "auc": auc(q, y),
               "against_stored_gpu_effects": {"max_abs_log_odds": float(np.abs(model_z - gpu_z).max()), "mean_abs_log_odds": float(np.abs(model_z - gpu_z).mean()),
                                              "log_loss_from_gpu_effects": float(nll(gpu_z, y).mean())}}
    final_manifest = manifest(engine, version, weights, {"n": cand["n"], "form": cand["form"]}, seeds_meta, metrics, cross)
    root = out / "models" if args.smoke else MODELS
    folder = artifact.save(root, final_manifest, arrays, vectors)
    again = artifact.save(root, final_manifest, arrays, vectors)
    checks_info, hard = verify(folder, engine_model, networks, weights, champ, patch, server)
    hard.append(check("exporting twice gives the same tables and version, and save() returns the same folder", [reproducible, again == folder], [True, True]))
    compat, more = compatibility() if not args.smoke else ([], [])
    hard += more
    selected_after = json.loads((MODELS / "index.json").read_text(encoding="utf-8"))
    hard.append(check("outputs/models/index.json still selects the engine's model", selected_after["selected"], engine.manifest["version"],
                      ok=selected_after["selected"] == engine.manifest["version"]))
    return {"version": version, "folder": str(folder), "weights": weights, "candidate": {"n": cand["n"], "form": cand["form"], "seeds": names},
            "metrics": metrics, "checks": checks_info, "uncompressed_one_slot_ms": network_latency(networks, champ), "compatibility": compat, "hard": hard}
