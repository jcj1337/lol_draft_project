"""M6's statistics (docs/research/Q1.4_M6.md §4, §6 and §7): the fixed log-odds and their check, the composition probe, the part of
a network that no sum of strengths and pairs can express, and the comparison with the engine's model. CPU only. The stages run
through scripts/q1_4/m6.py. Reads training and validation games, never a test-fold outcome."""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.benchmark import est, nll
from scripts.q1_3.splits import check
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import m5_d, m5_engine, m5_t_eval, pooled, tune
from src import logistic, lowrank, splits, transformer
from src.engine import artifact
from src.evaluation import EPSILON, Stat, combine, mean, sigmoid, subset_mean
from src.logistic import GROUPS, Layout

RESIDUAL, IN_SAMPLE, STANDALONE = "out of fold", "in sample", "baseline"
CHUNK, NEWTON_CHUNK = 1 << 18, 1 << 16
SAMPLE_GAMES, MATCHED_GAMES, FULL_GAMES = 2_000_000, 500_000, 8_013_207
ENGINE_LOSS = 0.681337
GROWTH = 1.5
CURVES = {"R": ("R 500k", "R 1M", "R 2M"), "S": ("S 500k", "S 1M", "S 2M")}
FAMILIES = ("S4", "SP4", "R4")
SEEDS = {"R 2M, both seeds": ("R 2M", "R 2M, seed 2")}
CONTRASTS = (("R 1M", "P 1M"), ("R 2M", "P 2M"), ("R 2M, seed 2", "P 2M, seed 2"), ("R 2M, seed 2", "R 2M"), ("R 2M, in-sample offset", "R 2M"),
             ("R 2M, lr / 3", "R 2M"), ("R 2M, lr x 3", "R 2M"), ("R 2M, decay x 10", "R 2M"), ("S 2M, lr x 3", "S 2M"), ("S 2M, decay x 10", "S 2M"),
             ("R 1M, fp32", "R 1M"), ("S 500k, scaled", "M5.2F 500k, scaled"),
             ("S4 500k, scaled", "M5.2F 500k, scaled"), ("SP4 500k, scaled", "M5.2F 500k, scaled"), ("S4 500k", "SP4 500k"), ("S4 1M", "SP4 1M"), ("S4 2M", "SP4 2M"),
             ("SP4 500k, scaled", "Pooled counting 500k"), ("SP4 1M, scaled", "Pooled counting 1M"), ("SP4 2M, scaled", "Pooled counting 2M"),
             ("S4 2M, scaled", "Pooled counting 2M"), *((f"S4 {n}, scaled", f"SP4 {n}, scaled") for n in ("500k", "1M", "2M")), ("S4 2M, blended", "SP4 2M, blended"),
             ("M5.2F 500k, scaled", "Pooled counting 500k"))


def pick(data: q14.Data, games: int) -> np.ndarray:
    """The rows of the nested training subsample of this size, all of the training games if there are fewer."""
    return np.flatnonzero(splits.subsample(data.rowid, np.ones(len(data.rowid), bool), min(games, len(data.rowid))))


# The rules of §6, as pure functions.

def projection(smaller: Stat, larger: Stat, doublings: float, player: np.ndarray) -> dict:
    """An optimistic gain after `doublings` more doublings of the training games, from the gains at half the present size and at the
    present size. The next increase is GROWTH times the last one, the one after GROWTH times that. high is the larger upper 95%
    limit of that projection and of the present gain, so a curve that has stopped rising is not extended downwards."""
    whole, part = int(doublings), doublings - int(doublings)
    factor = sum(GROWTH ** (k + 1) for k in range(whole)) + part * GROWTH ** (whole + 1)
    projected = est(combine((1 + factor, larger), (-factor, smaller)), player)
    present = est(larger, player)
    return {"projected": projected, "high": max(projected["high"], present["high"]), "factor": factor}


def proceeds(projected: dict, multiplier: dict | None) -> bool:
    """Whether a model earns full-scale training: its optimistic projection reaches EPSILON, and for a residual the multiplier that
    validation games put on it is above zero."""
    return projected["high"] >= EPSILON and (multiplier is None or multiplier["low"] > 0)


# The fixed log-odds.

def draft_part(S: np.ndarray, T: np.ndarray, champ, patch) -> np.ndarray:
    """(n, 4) float32 contributions by block (m5_engine.BLOCKS) of strengths S and pair tables T."""
    out = np.empty((len(patch), 4), np.float32)
    for lo in range(0, len(patch), CHUNK):
        out[lo:lo + CHUNK] = m5_engine.blocks(m5_engine.parts(S, T, champ[lo:lo + CHUNK], patch[lo:lo + CHUNK]))
    return out


def parent_artifact() -> artifact.Artifact:
    return artifact.load(m5_engine.MODELS / artifact.load_selected().manifest["derived_from"]["version"])


def half_models() -> dict:
    """The strengths and shared tables of the two stored half-fold fits, in the engine's gauge, like the engine's own model."""
    parent = parent_artifact()
    layout, n = Layout(len(parent.manifest["patches"]), len(parent.manifest["champions"])), parent.support.astype(np.float64)
    cc = np.concatenate([parent.strength_support.astype(np.float64).ravel(),
                         *((np.triu(n[g], 1) if lowrank.is_lane(g) else n[g]).ravel() for g in range(len(GROUPS)))])
    key = json.loads((m5_engine.STUDY / "t3_tune.json").read_text(encoding="utf-8"))["stages"]["t_tune"]["final"]["key"]
    seen = parent.strength_support.sum(0) > 0
    return {side: m5_engine.shared_model(tune.Store(m5_engine.STUDY / "fits" / f"full_{side}"), key, layout, seen, cc) for side in "AB"}


def calibration(blocks: np.ndarray, base: np.ndarray, y: np.ndarray) -> dict:
    """Log loss, and the multipliers the games put on the draft part as a whole and on each block, each beside a constant.
    Standard errors treat games as independent."""
    x, one = blocks.astype(np.float64), np.ones(len(y))

    def fitted(columns) -> list[dict]:
        return [{"value": s.value, "se": float(np.sqrt(s.influence @ s.influence)) / len(y)} for s in m5_t_eval.scales(np.column_stack([one, *columns]), base, y)]
    whole = fitted([x.sum(1)])
    return {"games": len(y), "log_loss": float(nll(base + x.sum(1), y).mean()), "constant": whole[0], "slope": whole[1],
            "blocks": dict(zip(m5_engine.BLOCKS, fitted(x.T)[1:]))}


def added_part(blocks: np.ndarray, extra: np.ndarray, base: np.ndarray, y: np.ndarray) -> float:
    """The multiplier the games put on the engine's gain over the halves, fitted beside a constant and an out-of-fold forecast."""
    x = np.column_stack([np.ones(len(y)), blocks.sum(1, dtype=np.float64), extra.sum(1, dtype=np.float64)])
    return m5_t_eval.scales(x, base, y)[2].value


class Offsets(NamedTuple):
    """train: the fixed log-odds of every training game by kind. validation: those of the validation games for "engine", "mean of
    halves" and "baseline"."""
    train: dict
    validation: dict
    sha: str


def load_offsets(out: Path) -> Offsets:
    record, z = json.loads((out / "offsets.json").read_text(encoding="utf-8")), np.load(out / "offsets.npz")
    arrays = {k: z[k] for k in z.files}
    if record["offsets_sha256"] != sha(arrays):
        raise SystemExit("offsets.npz is not what offsets.json describes; run the offsets stage again")
    return Offsets({k: arrays[k] for k in (RESIDUAL, IN_SAMPLE, STANDALONE)}, {k[2:]: a for k, a in arrays.items() if k.startswith("v ")}, record["offsets_sha256"])


def sha(arrays: dict) -> str:
    import hashlib
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode() + arrays[k].tobytes())
    return h.hexdigest()


def stage_offsets(out: Path, data: q14.Data, args) -> dict:
    engine, halves = artifact.load_selected(), half_models()
    alpha = np.asarray(engine.manifest["baseline"]["log_odds_by_server"])
    tables = {"engine": (engine.strength.astype(np.float64), engine.pairs.astype(np.float64)), **{k: (h["S"], h["L"]) for k, h in halves.items()}}
    tr, va, some = data.train, data.validation, pick(data, SAMPLE_GAMES)
    side_a = m5_d.half_mask(data.rowid, "A")
    whole, blocks = {}, {}
    for k, t in tables.items():
        d = draft_part(*t, tr.champ, tr.patch)
        whole[k], blocks[k] = d.sum(1), d[some]
        del d
    base, base_v = alpha[tr.platform], alpha[va.platform]
    unseen = np.where(side_a[some, None], blocks["B"], blocks["A"])
    extra = blocks["engine"] - (blocks["A"] + blocks["B"]) / 2
    v = {k: draft_part(*t, va.champ, va.patch) for k, t in tables.items()}
    v_mean = (v["A"] + v["B"]) / 2
    b, y = base[some], tr.y[some]
    rows = {"engine on its own training games": calibration(blocks["engine"], b, y),
            "out of fold, training games": calibration(unseen, b, y),
            "out of fold plus the engine's gain over the halves, training games": calibration(unseen + extra, b, y),
            "engine, validation": calibration(v["engine"], base_v, va.y),
            **{f"half {k}, validation": calibration(v[k], base_v, va.y) for k in "AB"},
            **{f"half {k} plus the engine's gain over the halves, validation": calibration(v[k] + v["engine"] - v_mean, base_v, va.y) for k in "AB"},
            "mean of the halves, validation": calibration(v_mean, base_v, va.y)}
    z = {"engine": base_v + v["engine"].sum(1, dtype=np.float64), "mean of halves": base_v + v_mean.sum(1, dtype=np.float64), "baseline": base_v}
    arrays = {RESIDUAL: (base + np.where(side_a, whole["B"], whole["A"])).astype(np.float32), IN_SAMPLE: (base + whole["engine"]).astype(np.float32),
              STANDALONE: base.astype(np.float32), **{f"v {k}": a for k, a in z.items()}}
    np.savez(out / "offsets.npz", **arrays)
    extra_v = v["engine"] - v_mean
    kept_optimism = {"training games": added_part(unseen, extra, b, y), **{f"validation, half {k}": added_part(v[k], extra_v, base_v, va.y) for k in "AB"}}
    del blocks, unseen, extra, whole, b, y, v, v_mean, extra_v
    behind = est(mean(nll(z["mean of halves"], va.y) - nll(z["engine"], va.y)), data.player)
    return {"engine": engine.manifest["version"], "calibration": rows, "engine - mean of halves": behind, "multiplier on the engine's gain over the halves": kept_optimism, "offsets_sha256": sha(arrays),
            "composition": composition(data, arrays[RESIDUAL].astype(np.float64), z, engine.manifest["champions"]), "hard": []}


# The composition probe (§7).

COMPOSITION = {"damage_type": ("ad", "ap"), "range_type": ("melee",), "scaling_type": ("early", "late"),
               "subclass": ("tank", "engage", "enchanter", "assassin", "marksman", "bruiser")}
LABELS = tuple((field, label) for field, labels in COMPOSITION.items() for label in labels)
PROBE_RIDGE = 100.0


def champion_flags(champions: list[dict]) -> tuple[np.ndarray, list[str]]:
    """((labels, champions) int8 flags from the hand-written src/champion_labels.py, the names of champions it does not hold)."""
    from src.champion_labels import CHAMPION_PROFILE

    def plain(name: str) -> str:
        return "".join(ch for ch in name.lower() if ch.isalnum())
    known = {plain(k): v for k, v in CHAMPION_PROFILE.items()}
    profiles = [known.get(plain(c["key"])) or known.get(plain(c["name"])) or {} for c in champions]
    return np.array([[p.get(field) == label for p in profiles] for field, label in LABELS], dtype=np.int8), [c["name"] for c, p in zip(champions, profiles) if not p]


def composition_features(champ: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """(n, 5 x labels) int8, blue minus red: whether a team holds exactly k champions with a label, for k = 1 to 5."""
    out = np.empty((len(champ), 5 * len(flags)), np.int8)
    for i, has in enumerate(flags):
        blue, red = has[champ[:, :5]].sum(1), has[champ[:, 5:]].sum(1)
        for k in range(1, 6):
            out[:, 5 * i + k - 1] = (blue == k).astype(np.int8) - (red == k).astype(np.int8)
    return out


def pair_counts(labels: int) -> np.ndarray:
    """(5 x labels, 2 x labels) map from the indicators to each label's count and squared count. Those two are sums of strengths and
    pair effects, so what the indicators add to them is beyond pairs."""
    k = np.arange(1, 6)
    return np.kron(np.eye(labels), np.stack([k, k * k], 1))


def ridge_newton(features, offset: np.ndarray, y: np.ndarray, ridge: float, steps: int = 12) -> np.ndarray:
    """Coefficients of a logistic regression with a fixed offset and a ridge, by Newton's method. features(slice) gives the rows
    of a chunk, so the whole design matrix never exists."""
    beta = np.zeros(features(slice(0, 1)).shape[1])
    for _ in range(steps):
        g, h = -ridge * beta, ridge * np.eye(len(beta))
        for lo in range(0, len(y), NEWTON_CHUNK):
            part = slice(lo, lo + NEWTON_CHUNK)
            x = features(part).astype(np.float64)
            q = sigmoid(offset[part] + x @ beta)
            g += x.T @ (y[part] - q)
            h += (x * (q * (1 - q))[:, None]).T @ x
        step = np.linalg.solve(h, g)
        beta += step
        if np.abs(step).max() < 1e-9:
            return beta
    raise RuntimeError(f"ridge_newton did not converge in {steps} steps")


def composition(data: q14.Data, offset: np.ndarray, z: dict, champions: list[dict]) -> dict:
    """The indicators, and the counts and squared counts alone, fitted on every training game and scored on validation."""
    flags, unlabelled = champion_flags(champions)
    tr, va, reduce = data.train, data.validation, pair_counts(len(LABELS))
    maps = {"indicators": np.eye(len(reduce)), "counts and squares": reduce}
    x_v, losses, out = composition_features(va.champ, flags), {}, {"labels": len(LABELS), "ridge": PROBE_RIDGE, "unlabelled": unlabelled}
    for name, m in maps.items():
        beta = ridge_newton(lambda part: composition_features(tr.champ[part], flags) @ m, offset, tr.y, PROBE_RIDGE)
        f = x_v @ (m @ beta)
        losses[name] = nll(z["engine"] + f, va.y)
        out[name] = {"coefficients": m.shape[1], "gain": est(mean(nll(z["engine"], va.y) - losses[name]), data.player), "rms_f": float(np.sqrt(np.mean(f * f)))}
    out["beyond pairs"] = est(mean(losses["counts and squares"] - losses["indicators"]), data.player)
    return out


# What a network adds beyond strengths and pairs (§6).

def pair_projection(layout: Layout, champ: np.ndarray, patch: np.ndarray, f: np.ndarray, ridge: float = 1.0, tolerance: float = 1e-7,
                    steps: int = 600, threads: int = 6) -> tuple[np.ndarray, dict]:
    """(theta, record): the strengths and pair tables whose sum is closest to f in squared error over these drafts, by conjugate
    gradients. It reads no outcome. f minus this fit is nearly uncorrelated, over such drafts, with every sum of strengths and pair
    effects, so an error in the engine's pairs cannot pass for an effect beyond pairs. It stops when a step lowers the squared error by
    less than tolerance times f's own sum of squares. The gradient's norm is no guide here: it shrinks slowly along directions that
    move strength between a champion and its pairs without changing any forecast."""
    blocks = logistic.MODELS["LR3"]
    segments = logistic._segments(layout, blocks)

    def back(r: np.ndarray) -> np.ndarray:
        def chunk(part):
            cols, signs = logistic._encode(layout, champ[part], patch[part], blocks)
            return logistic._scatter(cols, signs, r[part], segments)
        out = np.zeros(layout.size)
        for _, parts in logistic._map(chunk, len(patch), threads):
            logistic._add(out, segments, parts)
        return out

    zero, f = np.zeros(len(patch)), np.asarray(f, dtype=np.float64)
    scale = logistic.column_counts(layout, champ, patch, threads) + ridge
    theta, r = np.zeros(layout.size), back(f)
    p = s = r / scale
    rs, total, taken, drop = r @ s, f @ f, 0, np.inf
    while drop > tolerance * total and taken < steps:
        q = back(logistic.logits(layout, blocks, p, champ, patch, zero, threads)) + ridge * p
        a = rs / (p @ q)
        theta, r = theta + a * p, r - a * q
        drop, taken = a * rs, taken + 1
        s = r / scale
        rs, old = r @ s, rs
        p = s + rs / old * p
    return theta, {"iterations": taken, "last_decrease": float(drop / total), "converged": bool(drop <= tolerance * total)}


def beyond_pairs(data: q14.Data, engine: np.ndarray, known: np.ndarray, f_train: np.ndarray, f: np.ndarray) -> dict:
    """The multipliers that validation outcomes put on the pair part of f and on the rest, fitted beside a constant and the known
    parts, and the gain of the rest. f_train holds the network's effect on the nested SAMPLE_GAMES subsample."""
    rows, va = pick(data, SAMPLE_GAMES), data.validation
    layout = Layout(data.shape[0], data.shape[1])
    theta, record = pair_projection(layout, np.concatenate([data.train.champ[rows], va.champ]), np.concatenate([data.train.patch[rows], va.patch]),
                                    np.concatenate([f_train, f]))
    pairs = logistic.logits(layout, logistic.MODELS["LR3"], theta, va.champ, va.patch, np.zeros(len(va.y)), 6)
    rest = f - pairs
    fits = m5_t_eval.scales(np.column_stack([np.ones(len(va.y)), known, pairs, rest]), engine, va.y)
    without, full = (nll(blended(engine, parts, va.y), va.y) for parts in ([known, pairs], [known, pairs, rest]))
    return {**record, "share_of_variance": float(np.var(rest) / np.var(f)), "rms_rest": float(np.sqrt(np.mean(rest ** 2))),
            "multiplier_pairs": est(fits[2], data.player), "multiplier_rest": est(fits[3], data.player), "gain_of_rest": est(mean(without - full), data.player)}


# The comparison on the validation fold.

def with_constant(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """z plus a constant fitted on the other half of the games, the treatment that gave the engine's model 0.681337."""
    return m5_engine.crossfit(z, np.zeros(len(z)), y, True, False)[0]


def blended(base: np.ndarray, parts: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """base + a constant + a multiplier times each part, all fitted on the other half of the games."""
    x, z = np.column_stack([np.ones(len(y)), *parts]), np.empty(len(y))
    half = splits.unit(np.arange(len(y)), m5_engine.CALIBRATION_KEY) < 0.5
    for m in (half, ~half):
        z[~m] = base[~m] + x[~m] @ np.array([s.value for s in m5_t_eval.scales(x[m], base[m], y[m])])
    return z


def thin_games(champ: np.ndarray) -> np.ndarray:
    """The quarter of games with the least-played pairs, as m5_engine defines it."""
    support, med = parent_artifact().support, np.empty(len(champ))
    for lo in range(0, len(med), 1 << 16):
        c = champ[lo:lo + (1 << 16)].astype(np.intp)
        med[lo:lo + (1 << 16)] = np.median(np.stack([support[g, c[:, i], c[:, j]] for i, j, g, _ in m5_engine.pair_terms()], 1), axis=1)
    return med <= np.quantile(med, 0.25)


def matched_m52f(data: q14.Data) -> np.ndarray:
    """The draft log-odds on validation of M5.2F fitted on the nested subsample of MATCHED_GAMES, from its stored fit."""
    rows, tr, va = pick(data, MATCHED_GAMES), data.train, data.validation
    layout = Layout(data.shape[0], data.shape[1])
    seen = np.zeros((logistic.ROLES, layout.champions), bool)
    for s in range(transformer.SLOTS):
        seen[s % logistic.ROLES, tr.champ[rows, s]] = True
    folder = m5_engine.STUDY / "fits" / "pilot"
    key = next(p.stem for p in sorted(folder.glob("M52F_*_tight.json")))
    m = m5_engine.shared_model(tune.Store(folder), key, layout, seen, logistic.column_counts(layout, tr.champ[rows], tr.patch[rows]))
    return draft_part(m["S"], m["T"], va.champ, va.patch).sum(1, dtype=np.float64)


def matched_counting(data: q14.Data, games: int) -> np.ndarray:
    """The pooled counting model (scripts/q1_4/pooled.py) on the nested subsample of this size, its prior chosen on validation. It is
    the reference for what the same games teach a model that only counts."""
    rows, tr, va = pick(data, games), data.train, data.validation
    counts = counting.count(tr.champ[rows], tr.patch[rows], tr.platform[rows], tr.y[rows], data.shape)
    model, _ = pooled.tune(counts, va.champ, va.patch, va.platform, va.y, q14.PRIORS)
    return pooled.draft(model, va.champ, va.patch)


def stage_evaluate(out: Path, data: q14.Data, args) -> dict:
    offsets, pilot = load_offsets(out), json.loads((out / "pilot.json").read_text(encoding="utf-8"))
    follow = json.loads((out / "followup.json").read_text(encoding="utf-8")) if (out / "followup.json").exists() else {"runs": {}, "development_gains": {}}
    chosen = {f: max(g, key=g.get) for f in FAMILIES if (g := {n: v for n, v in follow["development_gains"].items() if n.startswith(f)})}
    runs = {**pilot["runs"], **{(f"{n.split()[0]} 2M" if n in chosen.values() else n): r for n, r in follow["runs"].items()}}
    y, player, thin = data.validation.y, data.player, thin_games(data.validation.champ)
    engine, halves, base = (offsets.validation[k] for k in ("engine", "mean of halves", "baseline"))
    offsets.train.clear()
    kept = {n for pair in CONTRASTS for n in pair} | {"engine", "engine, known parts scaled"}
    d, known, one, hard, results, gains = engine - base, halves - engine, np.ones(len(y)), [], {}, {}
    loss = {k: nll(z, y).astype(np.float32) for k, z in (("engine", with_constant(engine, y)), ("engine, known parts scaled", blended(engine, [known], y)))}
    if not args.smoke:
        drift = abs(float(loss["engine"].mean(dtype=np.float64)) - ENGINE_LOSS)
        hard.append(check(f"the engine model's validation loss against the recorded {ENGINE_LOSS}", drift, "at most 1e-6", ok=drift <= 1e-6))

    def effect(name: str, part: str = "f") -> np.ndarray:
        """The network's effect on the validation games ("f") or on its projection sample ("t"), averaged over seeds."""
        return np.mean([np.load(out / "fits" / f"{runs[n]['slug']}.{part}.npy").astype(np.float64) for n in SEEDS.get(name, (name,))], axis=0)
    curves = {**CURVES, **{f: (f"{f} 500k", f"{f} 1M", f"{f} 2M") for f in ("S4", "SP4")}}
    names = [*runs, *(k for k, members in SEEDS.items() if all(n in runs for n in members))]
    for name in names:
        f, residual = effect(name), runs[SEEDS.get(name, (name,))[0]]["run"]["offset"] != STANDALONE
        z = with_constant((engine if residual else base) + f, y)
        loss[name] = nll(z, y).astype(np.float32)
        gain = mean(loss["engine"] - loss[name])
        row = {"log_loss": float(loss[name].mean(dtype=np.float64)), "against engine": est(gain, player), "thin": est(subset_mean(loss["engine"] - loss[name], thin), player),
               "rms_f": float(np.sqrt(np.mean(f ** 2))), "gates": m5_t_eval.model_gates(sigmoid(z), y, player, thin, [], True)}
        if residual:
            loss[f"{name}, scaled"] = nll(blended(engine, [known, f], y), y).astype(np.float32)
            gain = mean(loss["engine, known parts scaled"] - loss[f"{name}, scaled"])
            x = np.column_stack([one, d, known])
            row |= {"multiplier": est(m5_t_eval.scales(np.column_stack([one, known, f]), engine, y)[2], player), "scaled beyond known parts": est(gain, player),
                    "on the mean of the halves, against engine": est(mean(loss["engine"] - nll(with_constant(halves + f, y), y)), player),
                    "explained_by_known_parts": float(1 - np.var(f - x @ np.linalg.lstsq(x, f, rcond=None)[0]) / np.var(f)) if np.var(f) else None}
        else:
            loss[f"{name}, scaled"] = nll(blended(base, [f], y), y).astype(np.float32)
            loss[f"{name}, blended"] = nll(blended(base, [d, f], y), y).astype(np.float32)
            row |= {"correlation_with_engine": float(np.corrcoef(f, d)[0, 1]), "blend": est(m5_t_eval.scales(np.column_stack([one, d, f]), base, y)[2], player),
                    "blended against engine": est(mean(loss["engine"] - loss[f"{name}, blended"]), player)}
        results[name] = row
        if any(name in c for c in curves.values()):
            gains[name] = gain
        for k in loss.keys() - kept:
            del loss[k]
    if not args.smoke:
        loss["M5.2F 500k, scaled"] = nll(blended(base, [matched_m52f(data)], y), y).astype(np.float32)
        results["M5.2F 500k, scaled"] = {"log_loss": float(loss["M5.2F 500k, scaled"].mean(dtype=np.float64)), "against engine": est(mean(loss["engine"] - loss["M5.2F 500k, scaled"]), player)}
        for label, games in (("500k", 500_000), ("1M", 1_000_000), ("2M", 2_000_000)):
            name = f"Pooled counting {label}"
            loss[name] = nll(blended(base, [matched_counting(data, games)], y), y).astype(np.float32)
            results[name] = {"log_loss": float(loss[name].mean(dtype=np.float64)), "against engine": est(mean(loss["engine"] - loss[name]), player)}
    rules = {}
    for family, curve in curves.items():
        if all(n in runs for n in curve) and not args.smoke:
            p = projection(gains[curve[1]], gains[curve[2]], float(np.log2(FULL_GAMES / runs[curve[2]]["train_games"])), player)
            m = results[curve[2]].get("multiplier")
            rules[family] = {"gains": [est(gains[n], player) for n in curve], **p, "multiplier": m, "proceeds": proceeds(p, m)}
    rest = {n: beyond_pairs(data, engine, known, effect(n, "t"), effect(n)) for n in (*SEEDS, "S4 2M", "R4 2M") if n in names}
    hard += [check(f"{n}: the pair projection converged", r["last_decrease"], "at most 1e-7 of the sum of squares per step", ok=r["converged"]) for n, r in rest.items()]
    baseline_loss = float(nll(with_constant(base, y), y).mean())
    return {"baseline_log_loss": baseline_loss, "engine_log_loss": float(loss["engine"].mean()), "engine, known parts scaled": est(mean(loss["engine"] - loss["engine, known parts scaled"]), player),
            "results": results, "rules": rules, "beyond pairs": rest, "stopped": pilot.get("stopped"), "chosen": chosen, "hard": hard,
            "paired": {f"{a} - {b}": est(mean(loss[b] - loss[a]), player) for a, b in CONTRASTS if a in loss and b in loss}}
