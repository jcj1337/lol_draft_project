"""Checkpoint B's evaluation and scoring cost (docs/research/Q1.4_M6.md §B4 to §B6). CPU only; the stages run through
scripts/q1_4/m6b.py. Reads training and validation games, never a test-fold outcome.

Every model's draft effect gets a constant and a multiplier fitted on the other half of the validation games (m6_eval.blended),
the slope-calibrated loss of M5T §5.1. M6-R keeps the engine's log-odds at weight 1 and gets a multiple of its correction. A
single deployable network is one seed; a family's gain is the mean over its seeds of the paired per-game differences.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5_t_eval, m6_eval
from src import logistic, transformer
from src.engine import artifact, value
from src.evaluation import EPSILON, accuracy, auc, brier, mean, sigmoid, subset_mean
from src.logistic import Layout
from src.transformer import Spec

DELTA = 0.1e-3
FAMILY_FILES = {"P": "networks.json", "S": "networks.json", "R": "residual.json", "P edge": "edge.json", "S edge": "edge.json"}
RULED = ("P", "S", "R")
ENSEMBLES = {"Factorization + standalone attention": (("E",), ("S",)), "Factorization + neural pairs": (("E",), ("P",)),
             "Standalone attention + neural pairs": (("S",), ("P",)), "Residual attention + neural pairs": (("E", "R"), ("P",)),
             "Residual attention + standalone attention": (("E", "R"), ("S",)), "All components": (("E",), ("R",), ("S",), ("P",))}
PROJECTION_THREADS = 4
SPEED_LIMIT_MS = 5.0


def finals(out: Path) -> dict:
    """{family: {"chosen": configuration name, "finals": {configuration name: [fit names by seed]}}} for the families trained so far."""
    found = {}
    for family, file in FAMILY_FILES.items():
        if (out / file).exists():
            r = json.loads((out / file).read_text(encoding="utf-8"))["families"]
            if family in r and r[family]["finals"]:
                found[family] = {"chosen": r[family]["chosen"], "finals": r[family]["finals"]}
    return found


def record(out: Path, name: str) -> dict:
    from scripts.q1_4.m6b import slug
    return json.loads((out / "fits" / f"{slug(name)}.json").read_text(encoding="utf-8"))


def effect(out: Path, name: str, part: str = "f") -> np.ndarray:
    from scripts.q1_4.m6b import slug
    return np.load(out / "fits" / f"{slug(name)}.{part}.npy").astype(np.float64)


def describe(z: np.ndarray, y: np.ndarray, player: np.ndarray, thin: np.ndarray, ref_loss: np.ndarray) -> tuple[dict, np.ndarray]:
    """Log loss, accuracy, Brier, AUC, the gates of M5T §5.1 and the paired gain over ref_loss, of calibrated log-odds z."""
    q, loss = sigmoid(z), nll(z, y)
    gain = ref_loss - loss
    return ({"log_loss": float(loss.mean()), "accuracy": accuracy(q, y), "brier": float(brier(q, y).mean()), "auc": auc(q, y),
             "against engine": est(mean(gain), player), "thin": est(subset_mean(gain, thin), player),
             "gates": m5_t_eval.model_gates(q, y, player, thin, [], True)}, loss.astype(np.float32))


def curves(rec: dict) -> list[dict]:
    return [{k: h[k] for k in ("epoch", "train_gain", "validation_gain", "rms_f")} for h in rec["history"]]


def projected_rest(data: q14.Data, engine: np.ndarray, known: np.ndarray, f_train: np.ndarray, f: np.ndarray) -> dict:
    """m6_eval.beyond_pairs with fewer threads for the projection, to stay inside the CPU memory policy."""
    rows, va = m6_eval.pick(data, m6_eval.SAMPLE_GAMES), data.validation
    layout = Layout(data.shape[0], data.shape[1])
    theta, rec = m6_eval.pair_projection(layout, np.concatenate([data.train.champ[rows], va.champ]), np.concatenate([data.train.patch[rows], va.patch]),
                                         np.concatenate([f_train, f]), threads=PROJECTION_THREADS)
    pairs = logistic.logits(layout, logistic.MODELS["LR3"], theta, va.champ, va.patch, np.zeros(len(va.y)), PROJECTION_THREADS)
    rest = f - pairs
    fits = m5_t_eval.scales(np.column_stack([np.ones(len(va.y)), known, pairs, rest]), engine, va.y)
    without, full = (nll(m6_eval.blended(engine, parts, va.y), va.y) for parts in ([known, pairs], [known, pairs, rest]))
    return {**rec, "share_of_variance": float(np.var(rest) / np.var(f)), "rms_rest": float(np.sqrt(np.mean(rest ** 2))),
            "multiplier_pairs": est(fits[2], data.player), "multiplier_rest": est(fits[3], data.player), "gain_of_rest": est(mean(without - full), data.player)}


def stage_evaluate(out: Path, data: q14.Data, args) -> dict:
    z = np.load(out / "offsets.npz")
    engine, folds_mean, base = (z[k].astype(np.float64) for k in ("v engine", "v mean of folds", "v baseline"))
    y, player, hard = data.validation.y, data.player, []
    thin = m6_eval.thin_games(data.validation.champ)
    E, known = engine - base, folds_mean - engine
    loss_const = nll(m6_eval.with_constant(engine, y), y)
    if not args.smoke:
        drift = abs(float(loss_const.mean()) - m6_eval.ENGINE_LOSS)
        hard.append(check(f"the engine model's validation loss against the recorded {m6_eval.ENGINE_LOSS}", drift, "at most 1e-6", ok=drift <= 1e-6))
    ref = nll(m6_eval.blended(base, [E], y), y)
    engine_row, _ = describe(m6_eval.blended(base, [E], y), y, player, thin, ref)
    engine_row |= {"log_loss_constant_only": float(loss_const.mean())}
    latency = json.loads((out / "latency.json").read_text(encoding="utf-8")) if (out / "latency.json").exists() else None
    exported = json.loads((out / "export.json").read_text(encoding="utf-8")) if (out / "export.json").exists() else None

    families, components, results = finals(out), {"E": E}, {}
    for family, x in families.items():
        residual = family == "R"
        offset = engine if residual else base
        for config, names in x["finals"].items():
            fs = [effect(out, n) for n in names]
            seeds, diffs = [], []
            for n, f in zip(names, fs):
                zc = m6_eval.blended(offset, [f], y)
                row, loss = describe(zc, y, player, thin, ref)
                const = nll(m6_eval.with_constant(offset + f, y), y)
                row |= {"name": n, "log_loss_constant_only": float(const.mean()), "against engine, constant only": est(mean(loss_const - const), player),
                        "multiplier": est(m5_t_eval.scales(np.column_stack([np.ones(len(y)), f]), offset, y)[1], player),
                        "rms_f": float(np.sqrt(np.mean(f * f))), "correlation_with_engine": float(np.corrcoef(f, E)[0, 1]), "curve": curves(record(out, n))}
                if residual:
                    with_known = nll(m6_eval.blended(engine, [known, f], y), y)
                    row["scaled beyond the folds' known part"] = est(mean(nll(m6_eval.blended(engine, [known], y), y) - with_known), player)
                seeds.append(row)
                diffs.append(ref - loss)
            avg = np.mean(fs, axis=0)
            avg_row, avg_loss = describe(m6_eval.blended(offset, [avg], y), y, player, thin, ref)
            gains = [s["against engine"]["value"] for s in seeds]
            corr = np.corrcoef(np.stack(fs)) if len(fs) > 1 else np.ones((1, 1))
            results[config] = {"family": family, "chosen": config == x["chosen"], "seeds": seeds,
                               "seed_mean": est(mean(np.mean(diffs, axis=0)), player), "seed_mean_thin": est(subset_mean(np.mean(diffs, axis=0), thin), player),
                               "seed_sd": float(np.std(gains, ddof=1)) if len(gains) > 1 else None,
                               "seed_effect_correlation": [float(corr[i, j]) for i in range(len(fs)) for j in range(i + 1, len(fs))],
                               "seed_average": avg_row, "parameters": record(out, names[0])["parameters"], "seconds": [record(out, n)["seconds"] for n in names]}
            if config == x["chosen"] and family in RULED:
                components[family] = avg
            del fs, diffs, avg, avg_loss

    rules = {}
    for config, r in results.items():
        family = r["family"]
        if family not in RULED:
            continue
        gates = all(s["gates"]["passed"] for s in r["seeds"])
        speed = None
        if latency is not None:
            ms = latency["networks"].get(config, {}).get("tables" if family == "P" else "one slot", {}).get("median_ms")
            speed = ms is not None and ms <= SPEED_LIMIT_MS
        s = r["seed_mean"]
        if family == "P":
            parity = exported is not None and all(v["parity_max_probability"] <= 1e-6 for v in exported["fits"].values())
            not_worse = s["high"] >= 0 and s["low"] > -DELTA
            rules[config] = {"rule": "M5T §5.1 against the engine (OD-66)", "gates": gates, "speed": speed, "artifact": parity, "not_worse": not_worse,
                             "prediction": s["low"] > 0, "replaces": bool(gates and speed and parity and not_worse and s["low"] > 0)}
        else:
            rules[config] = {"rule": "every gate and a seed-mean lower bound of at least epsilon (section 6)", "gates": gates, "speed": speed,
                             "lower_bound": s["low"], "replaces": bool(gates and speed and s["low"] >= EPSILON)}

    present = {k for k in components}
    ensembles, weights = {}, {}
    losses = {}
    for name, groups in ENSEMBLES.items():
        if not all(c in present for g in groups for c in g):
            continue
        parts = [sum(components[c] for c in g) for g in groups]
        zc = m6_eval.blended(base, parts, y)
        row, losses[name] = describe(zc, y, player, thin, ref)
        fitted = m5_t_eval.scales(np.column_stack([np.ones(len(y)), *parts]), base, y)
        row["weights"] = {" + ".join(g): est(s, player) for g, s in zip(groups, fitted[1:])}
        ensembles[name] = row
    singles = {}
    for c in ("S", "P"):
        if c in present:
            singles[c], losses[c] = describe(m6_eval.blended(base, [components[c]], y), y, player, thin, ref)
    if "R" in present:
        singles["R"], losses["R"] = describe(m6_eval.blended(engine, [components["R"]], y), y, player, thin, ref)
    if "All components" in losses:
        full = losses["All components"].astype(np.float64)
        order = [c for c in ("E", "R", "S", "P")]
        for c in order:
            rest = [components[k] for k in order if k != c]
            weights[f"without {c}"] = est(mean(nll(m6_eval.blended(base, rest, y), y) - full), player)
    contrasts = {}
    if {"S", "P"} <= losses.keys():
        better = "S" if losses["S"].mean() < losses["P"].mean() else "P"
        contrasts["attention - pairs, seed averages"] = est(mean(losses["P"].astype(np.float64) - losses["S"]), player)
        if "Standalone attention + neural pairs" in losses:
            sp = losses["Standalone attention + neural pairs"].astype(np.float64)
            gain = est(mean(losses[better].astype(np.float64) - sp), player)
            contrasts[f"attention + pairs - the better single ({better})"] = gain
            versus = ensembles["Standalone attention + neural pairs"]["against engine"]
            contrasts["joint training criterion"] = {"complementary": gain["low"] > 0 and gain["value"] >= DELTA, "could compete": versus["high"] >= 0,
                                                     "recommend": bool(gain["low"] > 0 and gain["value"] >= DELTA and versus["high"] >= 0)}
    names = [c for c in ("E", "R", "S", "P") if c in present]
    correlation = {f"{a}, {b}": float(np.corrcoef(components[a], components[b])[0, 1]) for i, a in enumerate(names) for b in names[i + 1:]}

    beyond = json.loads((out / "beyond.json").read_text(encoding="utf-8"))["families"] if (out / "beyond.json").exists() else None
    gain_over_baseline = float(nll(m6_eval.with_constant(base, y), y).mean() - ref.mean())
    return {"engine": engine_row, "engine_constant_only": float(loss_const.mean()), "engine_gain_over_baseline": gain_over_baseline, "engine - mean of folds": est(mean(nll(m6_eval.with_constant(folds_mean, y), y) - loss_const), player),
            "results": results, "rules": rules, "ensembles": ensembles, "singles_seed_averaged": singles, "leave_one_out": weights, "contrasts": contrasts,
            "component_correlation": correlation, "beyond pairs": beyond, "latency_available": latency is not None, "export_available": exported is not None,
            "hard": hard}


def stage_latency(out: Path, data: q14.Data, args) -> dict:
    """numpy on one CPU thread (OPENBLAS_NUM_THREADS=1), as the engine would score without torch: one slot's 173 candidates and
    all ten slots' candidates, for seed 1 of every final configuration; M6-P also as per-patch tables."""
    from scripts.q1_4 import m6b_export
    model = value.PairwiseModel(artifact.load_selected())
    K = model._S.shape[-1]
    drafts = data.validation.champ[np.random.default_rng(0).choice(len(data.validation.y), 40, replace=False)].astype(np.intp)

    def timed(fn, repeats: int = 60) -> dict:
        times = []
        for i in range(repeats):
            t0 = time.perf_counter()
            fn(drafts[i % len(drafts)])
            times.append(1e3 * (time.perf_counter() - t0))
        return {"median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, 0.95)), "runs": repeats}

    def candidates(d: np.ndarray, slots) -> np.ndarray:
        c = np.repeat(d[None], K * len(slots), 0)
        for i, s in enumerate(slots):
            c[i * K:(i + 1) * K, s] = np.arange(K)
        return c
    rows = {"the engine's pairwise model, one slot": timed(lambda d: model.candidates(value.Draft(tuple(int(x) for x in d), 0), 2))}
    networks = {}
    for family, x in finals(out).items():
        for config, names in x["finals"].items():
            rec = record(out, names[0])
            spec = Spec(**rec["spec"])
            z = np.load(out / "fits" / f"{rec['slug']}.npz")
            p = {k: z[k] for k in z.files}
            zero = np.zeros(K, np.intp)
            r = {"one slot": timed(lambda d: transformer.forward(spec, p, candidates(d, (2,)), zero)),
                 "ten slots": timed(lambda d: transformer.forward(spec, p, candidates(d, tuple(range(10))), np.zeros(10 * K, np.intp))),
                 "parameters": transformer.size(p), "parameter_bytes_float32": 4 * transformer.size(p)}
            if spec.mixer == "pairs":
                S, T = (a.astype(np.float32) for a in m6b_export.tables(spec, p))
                r["tables"] = timed(lambda d: m6b_export.score(S, T, candidates(d, (2,)), zero))
                r["table_bytes_float32"] = int(S.nbytes + T.nbytes)
                del S, T
            networks[config] = r
    return {"numpy_one_thread": rows, "networks": networks, "hard": []}


def stage_beyond(out: Path, data: q14.Data, args) -> dict:
    """The test of §6 on the seed-averaged chosen M6-S and M6-R: the multiplier validation puts on the part of each network that the
    closest sum of strengths and pairs leaves, beside the engine and the folds' known part."""
    z = np.load(out / "offsets.npz")
    engine, folds_mean = z["v engine"].astype(np.float64), z["v mean of folds"].astype(np.float64)
    families, found, hard = finals(out), {}, []
    for family in ("S", "R"):
        if family in families:
            names = families[family]["finals"][families[family]["chosen"]]
            f_train = np.mean([effect(out, n, "t") for n in names], axis=0)
            f = np.mean([effect(out, n) for n in names], axis=0)
            found[family] = projected_rest(data, engine, folds_mean - engine, f_train, f)
            hard.append(check(f"{family}: the pair projection converged", found[family]["last_decrease"], "at most 1e-7 of the sum of squares per step",
                              ok=found[family]["converged"]))
    return {"families": found, "hard": hard}
