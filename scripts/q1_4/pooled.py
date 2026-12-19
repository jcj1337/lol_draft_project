"""The pooled counting control of Q1.4 (docs/research/Q1.4.md, sections 2.4 and 5.4).

count_pairs takes one logistic step per (patch, pair cell). This control takes the same step on cells
pooled across patches, so the comparisons count_pairs -> pooled -> LR3 separate what pooling buys from
what converging to the joint optimum buys. Strengths stay per patch, as in count_pairs and LR3.

A pooled cell (x, y) of group g = (a, b) sums its per-patch counts, and each game's expectation comes
from its own patch's strengths, e_p = expected(S[p, a, x], S[p, b, y]):

    N = sum_p n_p    W = sum_p w_p    E = sum_p n_p e_p    D = sum_p n_p e_p (1 - e_p)
    R = N / (N + NOISE / tau2_g) * (W - E) / D

tau2_g is the method of moments of counting.tau2 on pooled cells, with ebar = E / N as the cell's
expectation. With one patch every quantity is count_pairs' own, so h is the same to rounding.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.counting import (GROUPS, MIN_TAU_GAMES, NOISE, ROLES, SLOT_SIGN, SLOTS, TAU_FLOOR,
                                   TERM_GROUP, TERM_I, TERM_J, TERM_SIGN, Counts)
from src.evaluation import log_loss, sigmoid

SLOT_ROLE = np.arange(SLOTS) % ROLES


class Model(NamedTuple):
    """A fitted pooled control. table (len(GROUPS), K, K) holds R before the slope."""
    counts: Counts
    prior: float
    tau2: np.ndarray
    table: np.ndarray
    slope: float


def _sums(counts: Counts, prior: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """N, W, E and D of every pooled cell, (len(GROUPS), K, K) each."""
    S = counting.strength(counts.strength_n, counts.strength_w, prior)
    E = np.empty(counts.pair_n.shape[:1] + counts.pair_n.shape[2:])
    D = np.empty_like(E)
    for g, (a, b, enemy) in enumerate(GROUPS):
        e = counting.expected(S[:, a, :, None], S[:, b, None, :], enemy)
        ne = counts.pair_n[g] * e
        E[g], D[g] = ne.sum(0), (ne * (1 - e)).sum(0)
    return counts.pair_n.sum(1), counts.pair_w.sum(1), E, D


def tau2(counts: Counts, prior: float) -> np.ndarray:
    """Each group's between-cell variance of pooled win rates around their expectation, by the method
    of moments over pooled cells with at least MIN_TAU_GAMES games."""
    N, W, E, _ = _sums(counts, prior)
    out = np.full(len(GROUPS), TAU_FLOOR)
    for g in range(len(GROUPS)):
        ok = N[g] >= MIN_TAU_GAMES
        if ok.any():
            n = N[g][ok]
            q = W[g][ok] / n
            d2 = (q - E[g][ok] / n) ** 2 - q * (1 - q) / n
            out[g] = max(float(np.sum(n * d2) / n.sum()), TAU_FLOOR)
    return out


def table(counts: Counts, prior: float, t2: np.ndarray) -> np.ndarray:
    """R, the shrunk one-step residual of every pooled cell, 0 for an empty cell."""
    N, W, E, D = _sums(counts, prior)
    shrink = N / (N + NOISE / t2[:, None, None])
    return shrink * np.divide(W - E, D, out=np.zeros_like(D), where=N > 0)


def draft(model: Model, champ: np.ndarray, patch: np.ndarray, block: int = 25_000) -> np.ndarray:
    """h, the draft part of the log-odds before the slope."""
    S = counting.strength(model.counts.strength_n, model.counts.strength_w, model.prior)
    out = np.empty(len(patch))
    for start in range(0, len(patch), block):
        c = np.asarray(champ[start:start + block]).astype(np.int64)
        p = np.asarray(patch[start:start + block]).astype(np.int64)[:, None]
        out[start:start + block] = ((S[p, SLOT_ROLE, c] * SLOT_SIGN).sum(-1)
                                    + (model.table[TERM_GROUP, c[:, TERM_I], c[:, TERM_J]] * TERM_SIGN).sum(-1))
    return out


def logit(model: Model, champ: np.ndarray, patch: np.ndarray, platform: np.ndarray) -> np.ndarray:
    """logit q = alpha[server] + s h for each game."""
    return model.counts.alpha[np.asarray(platform)] + model.slope * draft(model, champ, patch)


def fit(counts: Counts, prior: float, champ_v: np.ndarray, patch_v: np.ndarray, platform_v: np.ndarray,
        y_v: np.ndarray) -> tuple[Model, float]:
    """The control with this prior, its slope fitted on the validation games given, and its mean
    validation log loss."""
    t2 = tau2(counts, prior)
    model = Model(counts, prior, t2, table(counts, prior, t2), 1.0)
    h = draft(model, champ_v, patch_v)
    offset = counts.alpha[np.asarray(platform_v)]
    model = model._replace(slope=counting.calibrate(h, offset, y_v))
    return model, float(log_loss(sigmoid(offset + model.slope * h), y_v).mean())


def tune(counts: Counts, champ_v, patch_v, platform_v, y_v, priors) -> tuple[Model, dict]:
    """The prior with the lowest validation log loss, and every prior's loss and slope."""
    record, best = {}, None
    for m in priors:
        model, loss = fit(counts, m, champ_v, patch_v, platform_v, y_v)
        record[m] = {"validation_log_loss": loss, "slope": model.slope}
        if best is None or loss < best[1]:
            best = (model, loss)
    return best[0], record
