"""Checkpoint D's export (docs/research/Q1.4_M6.md §D3.7): the candidate selected by §D3.6 as one format-2 artifact in
outputs/models, with checkpoint C's checks (§C3.4). CPU only, run through scripts/q1_4/m6d.py. index.json is never written.

A candidate is one or more groups of pair networks, each averaged with equal weights and given its own weight w_g (K1 to K3
have one group; K4 has one per configuration):

    strength[p] = w_E strength_E[p] + sum_g w_g mean_{s in g} strength_s[p]
    pairs[p, g] = w_E pairs_E[g]    + sum_g w_g mean_{s in g} pairs_s[p, g]      then the engine's gauge, patch by patch
    baseline    = the engine's baseline + c                                         slope 1

The weights and c are fitted on the whole validation fold, as checkpoint C's were. A smoke run with nothing selected exports K4.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.q1_3.benchmark import nll
from scripts.q1_3.splits import check
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5_t_eval, m6b_eval, m6b_export, m6c_eval, m6c_export, m6d_eval
from src import transformer
from src.engine import artifact, value
from src.evaluation import accuracy, auc, brier, sigmoid


def groups(ev: dict, k: str) -> dict[str, list[str]]:
    """Candidate k's members by group, in the order of its fitted weights (§D3.5, m6d_eval's comps)."""
    fits = ev["fits"]
    if k == "K1":
        return {"P": list(fits["P"])}
    if k == "K2":
        mix = next(n for n in ev["heterogeneous"]["sets"] if n.startswith("Mix"))
        return {mix: [fits[c][i] for c, i in ev["heterogeneous"]["sets"][mix]]}
    if k == "K3":
        return {"all": [n for v in fits.values() for n in v]}
    return {"P": list(fits["P"]), **{c: list(fits[c]) for c in m6d_eval.DIVERSE if c in fits}}


def uncompressed(engine_model: value.PairwiseModel, nets: dict[str, list], weights: dict, champ, patch, server) -> np.ndarray:
    """The candidate's log-odds from its parts: the engine's artifact and every member's numpy network, in float64."""
    E = engine_model.log_odds_many(champ, patch, server) - engine_model._baseline[server]
    f = sum(weights["w_groups"][g] * np.mean([transformer.forward(spec, p, champ, patch) for spec, p in v], axis=0) for g, v in nets.items())
    return engine_model._baseline[server] + weights["c"] + weights["w_e"] * E + f


def weighted_tables(nets: dict[str, list], w: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    S = T = None
    for g, v in nets.items():
        s, t = m6c_export.mean_tables(v)
        S, T = (w[g] * s, w[g] * t) if S is None else (S + w[g] * s, T + w[g] * t)
    return S, T


def stage_export(out: Path, data: q14.Data, args) -> dict:
    ev = json.loads((out / "evaluate.json").read_text(encoding="utf-8"))
    sel = ev["selection"]
    k, form = (sel["chosen"], sel["form"]) if sel["chosen"] else (("K4", "blend") if args.smoke else (None, None))
    if k is None:
        raise RuntimeError("§D3.6 selected no candidate: nothing to export")
    names = groups(ev, k)
    flat = [n for v in names.values() for n in v]
    engine = artifact.load_selected()
    engine_model = value.PairwiseModel(engine)
    va = data.validation
    engine_z, base, _ = m6c_eval.engine_parts(data, args.smoke)
    E = engine_z - base
    F = {g: np.mean([m6b_eval.effect(out, n) for n in v], axis=0) for g, v in names.items()}
    blend_parts = form == "blend"
    fitted = m5_t_eval.scales(np.column_stack([np.ones(len(va.y)), *([E] if blend_parts else []), *F.values()]), base, va.y)
    w_groups = {g: s.value for g, s in zip(names, fitted[-len(names):])}
    weights = {"c": fitted[0].value, "w_e": fitted[1].value if blend_parts else 0.0, "w_groups": w_groups}

    nets = {g: m6c_export.load_networks(out, v) for g, v in names.items()}
    S, T = m6c_export.blend(engine, weights["w_e"], 1.0, *weighted_tables(nets, w_groups))
    S_again, T_again = m6c_export.blend(engine, weights["w_e"], 1.0, *weighted_tables({g: m6c_export.load_networks(out, v) for g, v in names.items()}, w_groups))
    reproducible = S.tobytes() == S_again.tobytes() and T.tobytes() == T_again.tobytes()
    del S_again, T_again
    stem = "m6stack" if len(names) > 1 else "m6blendmix" if k in ("K2", "K3") else "m6blend"
    version = f"{stem}{len(flat)}-1619-1623-{m6b_export._sha(S.tobytes() + T.tobytes())[:8]}"

    rows = np.random.default_rng(0).choice(len(va.y), m6c_export.PARITY_DRAFTS, replace=False)
    champ, patch, server = va.champ[rows].astype(np.intp), va.patch[rows].astype(np.intp), va.platform[rows].astype(np.intp)
    vec, head = rows[:m6c_export.VECTORS], slice(0, m6c_export.VECTORS)
    vectors = {"picks": va.champ[vec].astype(int).tolist(), "patch": va.patch[vec].astype(int).tolist(), "server": va.platform[vec].astype(int).tolist(),
               "log_odds": uncompressed(engine_model, nets, weights, champ[head], patch[head], server[head]).tolist(),
               "note": "the candidate's log-odds for blue from its parts (the engine's artifact and every member's numpy network, float64); "
                       "picks from blue top to blue support, then red"}

    seeds_meta = [{"name": n, "group": g, "fingerprint": m6b_eval.record(out, n)["fingerprint"]} for g, v in names.items() for n in v]
    row = ev["candidates"][k][form]
    cross = {"against engine": row["against engine"], "log_loss": row["log_loss"], "thin": row["thin"], "improvement over checkpoint C's candidate": ev["candidates"][k]["improvement"]}
    cand = {"candidate": k, "n": len(flat), "form": form, "groups": {g: len(v) for g, v in names.items()}}
    arrays = {"strength": S, "pairs": T, "strength_support": engine.strength_support, "support": engine.support}

    def manifest(metrics: dict) -> dict:
        m = m6c_export.manifest(engine, version, weights, cand, seeds_meta, metrics, cross)
        m["model"] = (f"the engine's model blended with {len(names)} separately weighted averages of {len(flat)} pair networks "
                      f"({', '.join(f'{g}: {len(v)}' for g, v in names.items())}), as per-patch pair tables")
        return m
    in_memory = value.PairwiseModel(artifact.Artifact(manifest({}), S, T, engine.strength_support, engine.support, None, vectors))
    model_z = in_memory.log_odds_many(va.champ, va.patch, va.platform)
    q, y = sigmoid(model_z), va.y
    gpu_z = base + weights["c"] + weights["w_e"] * E + sum(w_groups[g] * F[g] for g in names)
    metrics = {"log_loss": float(nll(model_z, y).mean()), "accuracy": accuracy(q, y), "brier": float(brier(q, y).mean()), "auc": auc(q, y),
               "against_stored_gpu_effects": {"max_abs_log_odds": float(np.abs(model_z - gpu_z).max()), "mean_abs_log_odds": float(np.abs(model_z - gpu_z).mean()),
                                              "log_loss_from_gpu_effects": float(nll(gpu_z, y).mean())}}
    root = out / "models" if args.smoke else m6c_export.MODELS
    final = manifest(metrics)
    folder = artifact.save(root, final, arrays, vectors)
    again = artifact.save(root, final, arrays, vectors)
    # m6c_export.verify compares the artifact with m6c_export.uncompressed, an equal-weight mean of one group. m6c_export.py is in
    # checkpoint C's and D's completed plans, so changing it would outdate their records; the grouped reference stands in here.
    with mock.patch.object(m6c_export, "uncompressed", uncompressed):
        checks_info, hard = m6c_export.verify(folder, engine_model, nets, weights, champ, patch, server)
    hard.append(check("exporting twice gives the same tables and version, and save() returns the same folder", [reproducible, again == folder], [True, True]))
    compat, more = m6c_export.compatibility() if not args.smoke else ([], [])
    hard += more
    selected_after = json.loads((m6c_export.MODELS / "index.json").read_text(encoding="utf-8"))
    hard.append(check("outputs/models/index.json still selects the engine's model", selected_after["selected"], engine.manifest["version"],
                      ok=selected_after["selected"] == engine.manifest["version"]))
    flat_nets = [x for v in nets.values() for x in v]
    return {"version": version, "folder": str(folder), "weights": weights, "candidate": {**cand, "members": names}, "metrics": metrics,
            "checks": checks_info, "uncompressed_one_slot_ms": m6c_export.network_latency(flat_nets, champ), "compatibility": compat, "hard": hard}
