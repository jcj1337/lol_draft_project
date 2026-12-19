"""Logistic regression on signed draft features, the LR models of stage 1.4 (docs/research/Q1.4.md).

A game's log-odds is eta = offset + sum over the model's active terms of sign * theta[column]. A
game reads 55 terms: the strength term of each of its ten slots, then the 45 pair terms of the
count_pairs tables, in scripts/q1_3/counting.TERMS order. Every term's column is

    base + patch_stride * patch + row_stride * champion of slot i + col_stride * champion of slot j

with the four numbers set by its block (Layout.strides), so encode has one formula for all 55. A
strength term (slot s, role r) lands at (5 p + r) K + c with sign + for blue and - for red. A pair
term lands in its table's cell [c_i, c_j] with the sign of slot i's team. A lane term is stored under
(lower code, higher code), one column per unordered matchup, with sign + when blue holds the lower
code and - when red does (0 for equal codes, which no real draft has). The stored lane table is then
the upper triangle of an antisymmetric matrix A with A[blue, red] the term's value. Swapping the
teams negates every sign, so logit - offset is antisymmetric for every theta (§2.2).

The objective is the sum form of §2.3, F = summed log loss + 0.5 sum_j lambda_j theta_j^2. Passes
never store a feature matrix: each chunk of CHUNK games is encoded from the champion codes,
term-major. A game's terms are summed in term order, so a model whose extra blocks are zero gives
its predecessor's logits bit for bit. Chunk results are added in chunk order, so every pass is
bit-identical for any thread count.

gauge_fix (§4.1). These moves change no logit of any draft, seen in training or not:
    ally (a, b)        T[x, y] -= u_x + v_y,           S[:, a, x] += u_x,  S[:, b, y] += v_y
    cross-role (a, b)  T[x, y] -= u_x + v_y,           S[:, a, x] += u_x,  S[:, b, y] -= v_y
    lane r             T[x, y] -= u_x - u_y for x < y,  S[:, r, x] += u_x
    strength           S[p, r, :] -= any constant
In a cross-role table the column champion is the opponent: its shift reaches the logit with the
red team's sign, so its strength compensation has the opposite sign. gauge_fix chooses each table's
shift by pick-weighted least squares, which leaves every champion's weighted row and column mean in
the table at 0, then centres each (patch, role) of strengths by pick weight.
"""
from __future__ import annotations

import itertools
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

ROLES, SLOTS = 5, 10
CHUNK = 1 << 15
BLOCKS = ("strength", "lane", "cross_role", "ally")
MODELS = {"LR1": ("strength",), "LR2": ("strength", "ally"),
          "LR2E": ("strength", "lane", "cross_role"), "LR3": ("strength", "lane", "cross_role", "ally")}

GROUPS = tuple([(r, r, True) for r in range(ROLES)]
               + [(a, b, True) for a, b in itertools.combinations(range(ROLES), 2)]
               + [(a, b, False) for a, b in itertools.combinations(range(ROLES), 2)])
GROUP_BLOCK = tuple("lane" if a == b else "cross_role" if enemy else "ally" for a, b, enemy in GROUPS)


def _terms() -> tuple[tuple[int, int, int], ...]:
    out = []
    for g, (a, b, enemy) in enumerate(GROUPS):
        if a == b:
            out.append((a, ROLES + a, g))
        elif enemy:
            out += [(a, ROLES + b, g), (ROLES + a, b, g)]
        else:
            out += [(a, b, g), (ROLES + a, ROLES + b, g)]
    return tuple(out)


TERMS = _terms()
_TABLE = [(s, s, -1) for s in range(SLOTS)] + list(TERMS)
TERM_I = np.array([t[0] for t in _TABLE])
TERM_J = np.array([t[1] for t in _TABLE])
TERM_GROUP = np.array([t[2] for t in _TABLE])
TERM_BLOCK = np.array(["strength" if g < 0 else GROUP_BLOCK[g] for g in TERM_GROUP])
TERM_SIGN = np.where(TERM_I < ROLES, 1.0, -1.0)
TERM_LANE = TERM_BLOCK == "lane"


class Layout(NamedTuple):
    """The column space: P x ROLES x K strength cells, then one K x K table per group."""
    patches: int
    champions: int

    @property
    def cells(self) -> int:
        return self.champions * self.champions

    @property
    def strength_size(self) -> int:
        return self.patches * ROLES * self.champions

    @property
    def size(self) -> int:
        return self.strength_size + len(GROUPS) * self.cells

    def group_slice(self, g: int) -> slice:
        start = self.strength_size + g * self.cells
        return slice(start, start + self.cells)

    def strides(self) -> np.ndarray:
        """(4, 55) int64: each term's base, patch stride, row stride and column stride."""
        K, pair = self.champions, TERM_GROUP >= 0
        return np.array([np.where(pair, self.strength_size + TERM_GROUP * self.cells, TERM_I % ROLES * K),
                         np.where(pair, 0, ROLES * K), np.where(pair, K, 1), pair], dtype=np.int64)


class Problem(NamedTuple):
    """One training set and one penalty: everything F needs."""
    layout: Layout
    blocks: tuple[str, ...]
    champ: np.ndarray
    patch: np.ndarray
    offset: np.ndarray
    y: np.ndarray
    penalty: np.ndarray


def _active(blocks) -> np.ndarray:
    unknown = set(blocks) - set(BLOCKS)
    if unknown:
        raise ValueError(f"unknown blocks {sorted(unknown)}")
    return np.flatnonzero(np.isin(TERM_BLOCK, list(blocks)))


def _encode(layout: Layout, champ, patch, blocks) -> tuple[np.ndarray, np.ndarray]:
    """Term-major cols int64 (m, n) and signs float64 (m, n)."""
    t = _active(blocks)
    base, patch_stride, row_stride, col_stride = layout.strides()[:, t, None]
    c = np.ascontiguousarray(np.asarray(champ).T, dtype=np.int64)
    cols, cj = c[TERM_I[t]], c[TERM_J[t]]
    signs = np.empty(cols.shape)
    signs[:] = TERM_SIGN[t][:, None]
    lane = np.flatnonzero(TERM_LANE[t])
    blue, red = cols[lane], cj[lane]
    signs[lane] *= np.sign(red - blue)
    cols[lane], cj[lane] = np.minimum(blue, red), np.maximum(blue, red)
    # In place: page faults on fresh chunk-sized temporaries cost more than the arithmetic.
    cols *= row_stride
    cj *= col_stride
    cols += cj
    cols += np.multiply(patch_stride, np.asarray(patch, dtype=np.int64), out=cj)
    cols += base
    return cols, signs


def encode(layout: Layout, champ, patch, blocks) -> tuple[np.ndarray, np.ndarray]:
    """cols int64 (n, m) and signs float64 (n, m) of the active terms, strength terms first then
    pair terms in TERMS order."""
    cols, signs = _encode(layout, champ, patch, blocks)
    return cols.T, signs.T


def _dot(x: np.ndarray, cols: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Each game's sum of sign * x[col]. The axis-0 reduction adds term by term, in term order."""
    v = x[cols]
    v *= signs
    return v.sum(axis=0)


def _scatter(layout: Layout, cols: np.ndarray, signs: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Z^T r over one chunk."""
    return np.bincount(cols.ravel(), weights=(signs * r).ravel(), minlength=layout.size)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -z))


def _map(fn, n: int, threads: int):
    """(part, fn(part)) for consecutive slices of CHUNK games, in order. At most 2 * threads + 1
    results wait at once, which bounds memory."""
    parts = [slice(s, s + CHUNK) for s in range(0, n, CHUNK)]
    if threads <= 1:
        yield from ((part, fn(part)) for part in parts)
        return
    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for part in parts:
            pending.append((part, pool.submit(fn, part)))
            if len(pending) > 2 * threads:
                done, future = pending.popleft()
                yield done, future.result()
        while pending:
            done, future = pending.popleft()
            yield done, future.result()


def logits(layout: Layout, blocks, theta: np.ndarray, champ, patch, offset, threads: int = 1) -> np.ndarray:
    """eta = offset + sum of sign * theta[col] over the active terms, per game."""
    def chunk(part):
        cols, signs = _encode(layout, champ[part], patch[part], blocks)
        return offset[part] + _dot(theta, cols, signs)

    out = np.empty(len(patch))
    for part, eta in _map(chunk, len(patch), threads):
        out[part] = eta
    return out


def loss_grad(problem: Problem, theta: np.ndarray, threads: int = 1) -> tuple[float, np.ndarray]:
    """F(theta) and its gradient Z^T (sigmoid(eta) - y) + lambda theta."""
    pr = problem

    def chunk(part):
        cols, signs = _encode(pr.layout, pr.champ[part], pr.patch[part], pr.blocks)
        eta = pr.offset[part] + _dot(theta, cols, signs)
        y = pr.y[part]
        loss = np.logaddexp(0.0, np.where(y == 1, -eta, eta)).sum()
        return loss, _scatter(pr.layout, cols, signs, _sigmoid(eta) - y)

    loss, grad = 0.0, np.zeros(pr.layout.size)
    for _, (part_loss, part_grad) in _map(chunk, len(pr.y), threads):
        loss += part_loss
        grad += part_grad
    return float(loss + 0.5 * np.sum(pr.penalty * theta * theta)), grad + pr.penalty * theta


def curvature(problem: Problem, theta: np.ndarray, threads: int = 1) -> np.ndarray:
    """w = p (1 - p) per game at theta, computed without cancellation."""
    pr = problem
    eta = logits(pr.layout, pr.blocks, theta, pr.champ, pr.patch, pr.offset, threads)
    return np.exp(-np.logaddexp(0.0, eta) - np.logaddexp(0.0, -eta))


def hess_vec(problem: Problem, w: np.ndarray, v: np.ndarray, threads: int = 1) -> np.ndarray:
    """H v = Z^T (w * (Z v)) + lambda v, with w from curvature."""
    pr = problem

    def chunk(part):
        cols, signs = _encode(pr.layout, pr.champ[part], pr.patch[part], pr.blocks)
        return _scatter(pr.layout, cols, signs, w[part] * _dot(v, cols, signs))

    out = np.zeros(pr.layout.size)
    for _, part_hv in _map(chunk, len(pr.y), threads):
        out += part_hv
    return out + pr.penalty * v


def column_counts(layout: Layout, champ, patch, threads: int = 1) -> np.ndarray:
    """Nonzero entries per column over all four blocks, float64 (size,). That is the number of games
    with a nonzero entry when each game's ten champions are distinct, as in every real draft (P0)."""
    def chunk(part):
        cols, signs = _encode(layout, champ[part], patch[part], BLOCKS)
        return np.bincount(cols[signs != 0], minlength=layout.size)

    out = np.zeros(layout.size)
    for _, part_counts in _map(chunk, len(patch), threads):
        out += part_counts
    return out


def penalty_vector(layout: Layout, strength_lambda: float, group_lambda: np.ndarray) -> np.ndarray:
    """lambda_j per column: strength_lambda on every strength cell, group_lambda[g] on table g."""
    return np.concatenate([np.full(layout.strength_size, float(strength_lambda)),
                           np.repeat(np.asarray(group_lambda, dtype=np.float64), layout.cells)])


def _solve(M: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """A solution of the singular positive semidefinite system M x = rhs, by least squares on the
    Jacobi-scaled system, whose eigenvalues lie in [0, 2] whatever the pick counts. Unpicked
    champions have zero rows and get 0."""
    d = np.sqrt(np.diag(M))
    d[d == 0] = 1.0
    return np.linalg.lstsq(M / np.outer(d, d), rhs / d, rcond=None)[0] / d


def _pair_shift(table: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(u, v) minimizing sum n (table - u_x - v_y)^2."""
    K = len(n)
    M = np.block([[np.diag(n.sum(1)), n], [n.T, np.diag(n.sum(0))]])
    x = _solve(M, np.concatenate([(n * table).sum(1), (n * table).sum(0)]))
    return x[:K], x[K:]


def _lane_shift(table: np.ndarray, n: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """u minimizing sum over x < y of n (table - u_x + u_y)^2: a weighted graph Laplacian system."""
    N = np.where(upper, n, 0.0)
    N = N + N.T
    A = np.where(upper, table, 0.0)
    A = A - A.T
    return _solve(np.diag(N.sum(1)) - N, (N * A).sum(1))


def gauge_fix(layout: Layout, theta: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """theta moved to the pick-weighted gauge of §4.1, with the same logit on every draft. counts are
    column_counts of the training games. Exact for a model whose blocks hold every nonzero table, as
    any fit started at 0 does."""
    P, K = layout
    out = np.array(theta, dtype=np.float64)
    S = out[:layout.strength_size].reshape(P, ROLES, K)
    upper = np.triu(np.ones((K, K), bool), 1)
    for g, (a, b, enemy) in enumerate(GROUPS):
        table = out[layout.group_slice(g)].reshape(K, K)
        n = counts[layout.group_slice(g)].reshape(K, K)
        if a == b:
            u = _lane_shift(table, n, upper)
            table -= np.where(upper, u[:, None] - u, 0.0)
            S[:, a] += u
        else:
            u, v = _pair_shift(table, n)
            table -= u[:, None] + v
            S[:, a] += u
            S[:, b] += -v if enemy else v
    w = counts[:layout.strength_size].reshape(P, ROLES, K)
    total = w.sum(-1, keepdims=True)
    S -= (w * S).sum(-1, keepdims=True) / np.where(total > 0, total, 1.0)
    return out
