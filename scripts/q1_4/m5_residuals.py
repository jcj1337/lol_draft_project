"""M5.3: analysis of the residual tables of the draft models (docs/research/Q1.4_M5.md §5.7, §6.1-§6.3, C1.7).

Pure functions over arrays; the caller builds the tables from fitted models. Every array is (G, K, K) over
src.logistic.GROUPS: a residual set R (or a low-rank part L), the training games per cell n, approximate
standard errors se. In a cross-role or ally table, row x is the champion in role a and column y the
champion in role b. A lane table is the full antisymmetric matrix, and a lane pair {x, y} is one cell, read
and reported at x < y. A cell qualifies when n >= min_games.

A lane's stored orientation follows champion codes, which carry no meaning. Every statistic that mixes
signs across cells (weighted means and moments, Pearson and Spearman correlations, regressions with an
intercept) therefore enters each lane pair in both orientations at half weight. Such a statistic does not
change when champions are relabelled, and each pair still weighs as one cell.

Outputs are plain JSON: Python numbers, strings, lists, dicts, and None where no cell qualifies or a
statistic is undefined.
"""
from __future__ import annotations

import itertools

import numpy as np

from scripts.q1_4.spectral import is_lane, principal_cos2, svd
from src.logistic import GROUPS

EDGES = (1, 10, 100, 1000, 10000, np.inf)
LANES = np.array([g for g in range(len(GROUPS)) if is_lane(g)])


def qualifying(n: np.ndarray, min_games: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per group, the (rows, cols) of the cells with n >= min_games; a lane keeps only x < y."""
    out = []
    for g in range(len(n)):
        mask = n[g] >= min_games
        out.append(np.nonzero(np.triu(mask, 1) if is_lane(g) else mask))
    return out


def _num(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def _games(x) -> int:
    return int(round(float(x)))


def _orient(g, x, y) -> tuple[int, int, int, bool]:
    """A lane cell given with x > y moves to x < y; the antisymmetric tables then give its values negated."""
    g, x, y = int(g), int(x), int(y)
    flip = is_lane(g) and x > y
    return (g, y, x, True) if flip else (g, x, y, False)


def _cell(g, x, y, n, names) -> dict:
    return {"g": int(g), "x": int(x), "y": int(y), "row": str(names[x]), "col": str(names[y]), "games": _games(n[g, x, y])}


def _both_orientations(lane, w, *values):
    """Weights and values with every lane cell entered twice, as v and -v, at half weight each."""
    w = np.where(lane, w / 2, w)
    return (np.concatenate([w, w[lane]]), *(np.concatenate([v, -v[lane]]) for v in values))


def _wmean(w, x):
    return (w @ x) / w.sum()


def _central(w, x, p: int):
    return (w @ (x - _wmean(w, x)) ** p) / w.sum()


def _wcorr(w, x, y) -> float | None:
    dx, dy = x - _wmean(w, x), y - _wmean(w, y)
    den = np.sqrt((w @ dx ** 2) * (w @ dy ** 2))
    return _num((w @ (dx * dy)) / den) if den > 0 else None


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 1, tied values sharing their average rank."""
    order = np.argsort(x, kind="stable")
    xs = x[order]
    start = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    size = np.diff(np.r_[start, len(x)])
    out = np.empty(len(x))
    out[order] = np.repeat(start + (size + 1) / 2, size)
    return out


def _corr(g: int, w, x, y) -> float | None:
    """Weighted Pearson correlation over one group's cells; None below two cells."""
    if len(x) < 2:
        return None
    return _wcorr(*_both_orientations(np.full(len(x), is_lane(g)), w, x, y))


def _spearman(g: int, x, y) -> float | None:
    """Unweighted Spearman correlation over one group's cells; None below two cells."""
    if len(x) < 2:
        return None
    _, xs, ys = _both_orientations(np.full(len(x), is_lane(g)), np.ones(len(x)), x, y)
    return _wcorr(np.ones(len(xs)), _ranks(xs), _ranks(ys))


def _top(v: np.ndarray, top: int) -> np.ndarray:
    """Indices of the `top` largest |v|, ties in index order."""
    return np.argsort(-np.abs(v), kind="stable")[:top]


def _jaccard(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = set(a.tolist()), set(b.tolist())
    return len(a & b) / len(a | b) if a | b else None


def _median(values) -> float | None:
    v = [x for x in values if x is not None]
    return float(np.median(v)) if v else None


def _by_pair(keys, measure, groups: int) -> dict:
    """measure(a, b, g) for each unordered pair of keys, keyed "a|b", and each group, with the median over
    groups of every statistic but the cell count."""
    out = {}
    for a, b in itertools.combinations(keys, 2):
        per = [measure(a, b, g) for g in range(groups)]
        medians = {f"median_{k}": _median([p[k] for p in per]) for k in per[0] if k != "cells"}
        out[f"{a}|{b}"] = {"a": a, "b": b, "groups": per, **medians}
    return out


def _entry(R, se, n, names, g, x, y) -> dict:
    value, s = float(R[g, x, y]), float(se[g, x, y])
    return {**_cell(g, x, y, n, names), "value": _num(value), "se": _num(s), "z": _num(value / s)}


def top_cells(R, n, se, names, min_games=1000, top=10) -> list:
    """R1. Per group, {"positive", "negative"}: the `top` largest positive R in descending order and the `top`
    most negative R in ascending order among qualifying cells, each with champions, value, se, z = R / se and
    games. A lane pair is read at x < y, so it lands in one list only, by its sign there."""
    out = []
    for g, (rows, cols) in enumerate(qualifying(n, min_games)):
        v = R[g, rows, cols]
        sides = (("positive", np.argsort(-v, kind="stable"), 1), ("negative", np.argsort(v, kind="stable"), -1))
        out.append({side: [_entry(R, se, n, names, g, rows[i], cols[i]) for i in order[v[order] * sign > 0][:top]]
                    for side, order, sign in sides})
    return out


def shared_specific(L, R, cells) -> list:
    """R2. For each cell (g, x, y), a lane moved to x < y: L, R, beta = L + R and the share |R| / (|L| + |R|),
    None when both are 0."""
    out = []
    for c in cells:
        g, x, y, _ = _orient(*c)
        l, r = float(L[g, x, y]), float(R[g, x, y])
        den = abs(l) + abs(r)
        out.append({"g": g, "x": x, "y": y, "L": _num(l), "R": _num(r), "beta": _num(l + r),
                    "share": _num(abs(r) / den) if den else None})
    return out


def distributions(R, L, n, min_games=1) -> list:
    """R3. Per group over qualifying cells, with weights n: the standard deviations of R and L, the excess
    kurtosis of R, the cell count and the total games. A lane's moments are taken about 0 (module docstring)."""
    out = []
    for g, (rows, cols) in enumerate(qualifying(n, min_games)):
        w = n[g, rows, cols]
        row = {"cells": len(w), "games": _games(w.sum()), "sd_R": None, "sd_L": None, "excess_kurtosis_R": None}
        if len(w):
            ws, r, l = _both_orientations(np.full(len(w), is_lane(g)), w, R[g, rows, cols], L[g, rows, cols])
            m2 = _central(ws, r, 2)
            row.update(sd_R=_num(np.sqrt(m2)), sd_L=_num(np.sqrt(_central(ws, l, 2))),
                       excess_kurtosis_R=_num(_central(ws, r, 4) / m2 ** 2 - 3) if m2 > 0 else None)
        out.append(row)
    return out


def stability(variants: dict, n, min_games=1000, top=50) -> dict:
    """R4 for residuals (§5.7). For each unordered pair of variants, keyed "a|b", and each group: the
    game-weighted Pearson correlation over qualifying cells and the Jaccard overlap of the two top-`top` cell
    sets by |value|; and per pair the median over groups of each."""
    cells = qualifying(n, min_games)

    def measure(a, b, g):
        rows, cols = cells[g]
        x, y = variants[a][g, rows, cols], variants[b][g, rows, cols]
        return {"cells": len(x), "corr": _corr(g, n[g, rows, cols], x, y), "jaccard": _jaccard(_top(x, top), _top(y, top))}

    return _by_pair(list(variants), measure, len(n))


def subspace_cos2(La, Lb, rank: int, lane: bool) -> dict:
    """R4 for low-rank parts (§5.7): the mean squared principal cosine between the leading-`rank` left singular
    subspaces of La and Lb, the same for the right ones, and their average. A lane passes the full
    antisymmetric matrix, whose singular values come in equal pairs, so its rank is 2k. Singular vectors
    beyond a matrix's own rank are arbitrary, so `rank` should not exceed it."""
    if lane and rank % 2:
        raise ValueError("a lane's singular values come in pairs, so its rank must be even")
    Ua, _, Vta = svd(La)
    Ub, _, Vtb = svd(Lb)
    left = float(principal_cos2(Ua[:, :rank], Ub[:, :rank]).mean())
    right = float(principal_cos2(Vta[:rank].T, Vtb[:rank].T).mean())
    return {"rank": int(rank), "left": left, "right": right, "mean": (left + right) / 2}


def funnel(R, n, edges=EDGES) -> dict:
    """R5. Per group and pooled over groups, for each bin [edges[i], edges[i+1]) of games per cell: the cell
    count and the median and 90th percentile of |R|. Bin bounds are floats, an infinite bound None."""
    per = [(np.abs(R[g, rows, cols]), n[g, rows, cols]) for g, (rows, cols) in enumerate(qualifying(n, edges[0]))]

    def bins(a, c):
        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            v = a[(c >= lo) & (c < hi)]
            out.append({"lo": _num(lo), "hi": _num(hi), "cells": len(v),
                        "median_abs": _num(np.median(v)) if len(v) else None,
                        "p90_abs": _num(np.quantile(v, 0.9)) if len(v) else None})
        return out

    return {"groups": [bins(a, c) for a, c in per],
            "pooled": bins(np.concatenate([a for a, _ in per]), np.concatenate([c for _, c in per]))}


def disagreements(L, R, n, names, min_games=1000, top=20) -> list:
    """R9. Qualifying cells where L and R are nonzero with opposite signs: the `top` with the largest
    min(|L|, |R|) over all groups, each with its group, champions, L, R and games."""
    hits = []
    for g, (rows, cols) in enumerate(qualifying(n, min_games)):
        l, r = L[g, rows, cols], R[g, rows, cols]
        i = np.flatnonzero(np.sign(l) * np.sign(r) < 0)
        hits.append((np.full(len(i), g), rows[i], cols[i], np.minimum(np.abs(l[i]), np.abs(r[i]))))
    g, x, y, size = (np.concatenate(c) for c in zip(*hits))
    return [{**_cell(g[t], x[t], y[t], n, names), "L": _num(L[g[t], x[t], y[t]]), "R": _num(R[g[t], x[t], y[t]])}
            for t in np.argsort(-size, kind="stable")[:top]]


def _regress(x, y, lane) -> dict:
    """y on x over selected cells: OLS slope with intercept, slope through the origin, share of matching
    signs, median of y / x."""
    if not len(x):
        return dict.fromkeys(("slope", "slope_origin", "sign_agreement", "median_ratio"))
    w, xs, ys = _both_orientations(lane, np.ones(len(x)), x, y)
    dx = xs - _wmean(w, xs)
    var, sxx, nz = w @ dx ** 2, w @ xs ** 2, x != 0
    return {"slope": _num((w @ (dx * ys)) / var) if var > 0 else None,
            "slope_origin": _num((w @ (xs * ys)) / sxx) if sxx > 0 else None,
            "sign_agreement": float(np.mean(np.sign(x) == np.sign(y))),
            "median_ratio": _num(np.median(y[nz] / x[nz])) if nz.any() else None}


def _replicate(A, B, g, x, y, top) -> dict:
    a, b = A[g, x, y], B[g, x, y]
    lane = np.isin(g, LANES)
    sa, sb = _top(a, top), _top(b, top)
    ab, ba = _regress(a[sa], b[sa], lane[sa]), _regress(b[sb], a[sb], lane[sb])
    return {"cells": len(a), "selected": len(sa), "a_to_b": ab, "b_to_a": ba,
            "average": {k: None if ab[k] is None or ba[k] is None else (ab[k] + ba[k]) / 2 for k in ab},
            "jaccard": _jaccard(sa, sb)}


def replication(R_a, R_b, n, min_games=1000, top=50) -> dict:
    """R10 (§6.3). Per group and pooled over groups: select the `top` cells by |R_a| among qualifying cells and
    regress R_b on R_a ("a_to_b": OLS slope with intercept, slope through the origin, share of matching signs,
    median of R_b / R_a); the same selecting on R_b and measuring R_a ("b_to_a"); the average of the two
    directions; and the Jaccard overlap of the two top sets. The pooled selection ranks all groups' cells
    together."""
    per = [(np.full(len(rows), g), rows, cols) for g, (rows, cols) in enumerate(qualifying(n, min_games))]
    return {"groups": [_replicate(R_a, R_b, *c, top) for c in per],
            "pooled": _replicate(R_a, R_b, *(np.concatenate(c) for c in zip(*per)), top)}


def agreement(defs: dict, se: dict, n, min_games=1000, top=50) -> dict:
    """R11 step 1 (C1.7). For each unordered pair of definitions, keyed "a|b", and each group over qualifying
    cells: the game-weighted Pearson correlation of z = R / se, the unweighted Spearman correlation of R (ties
    share their average rank), and the Jaccard overlap of the two top-`top` sets by |z|; and per pair the
    median over groups of each."""
    cells = qualifying(n, min_games)

    def measure(a, b, g):
        rows, cols = cells[g]
        ra, rb = defs[a][g, rows, cols], defs[b][g, rows, cols]
        za, zb = ra / se[a][g, rows, cols], rb / se[b][g, rows, cols]
        return {"cells": len(ra), "corr_z": _corr(g, n[g, rows, cols], za, zb), "spearman": _spearman(g, ra, rb),
                "jaccard_z": _jaccard(_top(za, top), _top(zb, top))}

    return _by_pair(list(defs), measure, len(n))


def examples(defs: dict, se: dict, n, cells, names, halves=None, min_games=1000, top=50) -> list:
    """R11 step 2 (C1.7). For each named cell {"label", "g", "x", "y"} (a lane given with x > y is reported at
    x < y, its values negated, with "flipped" true) and each definition: value, se, z, the rank of |z| in its
    group among qualifying cells (1 = largest, ties sharing the best rank, None when the cell does not
    qualify) and whether that rank is within `top`. halves maps a definition to (R_A, R_B) and adds each
    half's value and whether its sign matches the full value."""
    q = qualifying(n, min_games)
    halves = halves or {}
    out = []
    for c in cells:
        g, x, y, flipped = _orient(c["g"], c["x"], c["y"])
        rows, cols = q[g]
        ok = bool(n[g, x, y] >= min_games)
        per = {}
        for name, R in defs.items():
            v, s = float(R[g, x, y]), float(se[name][g, x, y])
            z = v / s
            rank = int(np.sum(np.abs(R[g, rows, cols] / se[name][g, rows, cols]) > abs(z))) + 1 if ok else None
            entry = {"value": _num(v), "se": _num(s), "z": _num(z), "rank": rank, "in_top": rank is not None and rank <= top}
            for side, H in zip("ab", halves.get(name, ())):
                h = float(H[g, x, y])
                entry[f"half_{side}"] = _num(h)
                entry[f"half_{side}_same_sign"] = bool(np.sign(h) == np.sign(v))
            per[name] = entry
        out.append({"label": str(c["label"]), **_cell(g, x, y, n, names), "flipped": flipped, "qualifies": ok, "defs": per})
    return out


def discordant(defs: dict, se: dict, n, names, min_games=1000, z_strong=3.0, z_weak=1.0, top=20) -> list:
    """R11's counterintuitive cases: qualifying cells with |z| >= z_strong under one definition and either the
    opposite sign under another definition or |z| < z_weak under every other. A cell appears once, under its
    strongest such definition, ranked by that |z|; the `top` over all groups, each with every definition's z
    and which of the two conditions held."""
    keys = list(defs)
    if len(keys) < 2:
        raise ValueError("discordant compares definitions, so it needs at least two")
    hits = []
    for g, (rows, cols) in enumerate(qualifying(n, min_games)):
        Z = np.stack([defs[k][g, rows, cols] / se[k][g, rows, cols] for k in keys])
        best, who = np.zeros(len(rows)), np.full(len(rows), -1)
        opposite, weak = [], []
        for d in range(len(keys)):
            others = np.delete(Z, d, axis=0)
            opposite.append((Z[d] != 0) & (np.sign(others) == -np.sign(Z[d])).any(0))
            weak.append((np.abs(others) < z_weak).all(0))
            hit = (np.abs(Z[d]) >= z_strong) & (opposite[d] | weak[d]) & (np.abs(Z[d]) > best)
            best[hit], who[hit] = np.abs(Z[d][hit]), d
        for i in np.flatnonzero(who >= 0):
            d = who[i]
            hits.append((best[i], {**_cell(g, rows[i], cols[i], n, names), "strong": keys[d], "strong_z": _num(Z[d, i]),
                                   "opposite_sign": bool(opposite[d][i]), "weak_elsewhere": bool(weak[d][i]),
                                   "z": {k: _num(Z[j, i]) for j, k in enumerate(keys)}}))
    hits.sort(key=lambda h: -h[0])
    return [h for _, h in hits[:top]]
