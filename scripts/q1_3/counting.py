"""The feasibility study's counting models on the Q1.3 protocol, and their exact leave-ten-players-out
evaluation (the Q1.3 benchmark run, OD-11).

Two families, as in scripts/feasibility_audit/followups.py:

  count_strength  h = sum over blue slots of S - sum over red slots of S, where S is the log-odds of a
                  (patch, role, champion) cell, logit((w + m/2) / (n + m)), counted over both sides: a
                  red pick adds a game with 1 - y as its win. The prior m is tuned on validation.
  count_pairs     h above plus one residual per role-pair cell: 25 groups (5 lanes, 10 cross-role
                  enemy pairs, 10 ally pairs) per patch. A cell holding champions c_i and c_j expects
                  e = sigmoid(S_i - S_j) for enemies and sigmoid(S_i + S_j) for allies. Its residual is
                  shrink (w - n e) / n / (e (1 - e)), a one-step logistic fit, with shrink = n / (n +
                  NOISE / tau2) and tau2 the group's between-cell variance by the method of moments over
                  cells with at least MIN_TAU_GAMES games.

The feasibility study scored z = logit(train blue rate) + h and scaled all of z by a slope fitted on
validation. Here the context term is the side-and-server log-odds alpha of the training games, the
baseline q_0 of D-024, and only the draft part is scaled: q = sigmoid(alpha[server] + s h). Delta
then measures what the draft adds beyond side and server, and logit q - alpha is antisymmetric under
a team swap. The feasibility label "35 pair groups" counted 25 groups.

TERMS lists the 45 slot pairs a game reads, as (slot i, slot j, group). The cell is [champion of i,
champion of j] and the term enters h with + if i is a blue slot and - otherwise. Counting adds every
term of a training game with the win of i's team, and for lanes also the mirror cell [j, i] with the
other team's win, which makes each lane table antisymmetric.

Exact removal. Every fitted value a game reads is a function of the counts of its 10 strength cells
and 45 pair cells, of the prior m, of tau2, of alpha and of the slope s. removal() recomputes the 55
cells with the training games that hold any of the game's ten player ids taken out, each game once
however many of the ten ids it holds. It counts every slot of a removed game, not only the slots the
ten ids played: a removed game's other picks leave the cells too. Cells are per patch, so only
training games of the game's patch can change them. m, tau2, alpha and s stay at the full model's
values. They are global: m is a tuned setting, and tau2, alpha and s are fitted on millions of games,
of which a removal takes out a few hundred. tests/test_counting.py checks removal() against refits
from scratch on small synthetic worlds, and the benchmark run measures the effect of the fixed
global values against full refits on real games.

removal() also gives two variants for the comparison with the leave-players-out regression:
  per id     the cells without one id's games, for each of the ten ids in turn
  multiset   the cells less the sum of the ten per-id removals: a game holding two of the ids leaves
             twice. Cells clip at zero games.
"""
from __future__ import annotations

import itertools
from typing import NamedTuple

import numpy as np

from src.evaluation import baseline_rates, log_loss, sigmoid

ROLES, SLOTS = 5, 10
PRIORS = (50.0, 200.0, 1000.0)
MIN_TAU_GAMES = 50
TAU_FLOOR = 1e-6
NOISE = 0.25
CLASSES = ("lane", "cross_role", "ally")

GROUPS = tuple([(r, r, True) for r in range(ROLES)]
               + [(a, b, True) for a, b in itertools.combinations(range(ROLES), 2)]
               + [(a, b, False) for a, b in itertools.combinations(range(ROLES), 2)])
GROUP_CLASS = np.array([0 if a == b else 1 if enemy else 2 for a, b, enemy in GROUPS])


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
TERM_I = np.array([t[0] for t in TERMS])
TERM_J = np.array([t[1] for t in TERMS])
TERM_GROUP = np.array([t[2] for t in TERMS])
TERM_ENEMY = np.array([GROUPS[g][2] for g in TERM_GROUP])
TERM_SIGN = np.where(TERM_I < ROLES, 1.0, -1.0)
TERM_CLASS = GROUP_CLASS[TERM_GROUP]
SLOT_SIGN = np.where(np.arange(SLOTS) < ROLES, 1.0, -1.0)
N_TERMS = len(TERMS)


class Counts(NamedTuple):
    """The counting families' sufficient statistics on one training set, and its side-and-server
    log-odds. strength_* (P, ROLES, K) and pair_* (len(GROUPS), P, K, K) hold games and wins of the
    first champion's team, float64."""
    strength_n: np.ndarray
    strength_w: np.ndarray
    pair_n: np.ndarray
    pair_w: np.ndarray
    alpha: np.ndarray


class Cells(NamedTuple):
    """The counts of the cells each game reads: sn, sw (..., SLOTS) and pn, pw (..., N_TERMS)."""
    sn: np.ndarray
    sw: np.ndarray
    pn: np.ndarray
    pw: np.ndarray


class Model(NamedTuple):
    """A fitted counting model. tau2 is None for count_strength."""
    counts: Counts
    prior: float
    tau2: np.ndarray | None
    slope: float


def count(champ: np.ndarray, patch: np.ndarray, platform: np.ndarray, y: np.ndarray,
          shape: tuple[int, int, int], block: int = 1_000_000) -> Counts:
    """Counts over the games given. shape is (patches, champion codes, servers)."""
    P, K, n_platform = shape
    sn = np.zeros(P * ROLES * K)
    sw = np.zeros(P * ROLES * K)
    pn = np.zeros((len(GROUPS), P * K * K))
    pw = np.zeros((len(GROUPS), P * K * K))
    for start in range(0, len(y), block):
        c = np.asarray(champ[start:start + block]).astype(np.int64)
        p = np.asarray(patch[start:start + block]).astype(np.int64)
        yb = np.asarray(y[start:start + block]).astype(np.float64)
        win = (yb, 1.0 - yb)
        for s in range(SLOTS):
            idx = (p * ROLES + s % ROLES) * K + c[:, s]
            sn += np.bincount(idx, minlength=sn.size)
            sw += np.bincount(idx, weights=win[s // ROLES], minlength=sw.size)
        for i, j, g in TERMS:
            lane = GROUPS[g][0] == GROUPS[g][1]
            for a, b, w in ((i, j, win[i // ROLES]), (j, i, win[j // ROLES]))[:2 if lane else 1]:
                idx = (p * K + c[:, a]) * K + c[:, b]
                pn[g] += np.bincount(idx, minlength=pn.shape[1])
                pw[g] += np.bincount(idx, weights=w, minlength=pw.shape[1])
    rates = baseline_rates(np.asarray(platform), np.asarray(y), n_platform)
    alpha = np.log(rates) - np.log1p(-rates)
    return Counts(sn.reshape(P, ROLES, K), sw.reshape(P, ROLES, K),
                  pn.reshape(len(GROUPS), P, K, K), pw.reshape(len(GROUPS), P, K, K), alpha)


def strength(n: np.ndarray, w: np.ndarray, prior: float) -> np.ndarray:
    """logit((w + m/2) / (n + m))."""
    return np.log(w + prior / 2) - np.log(n - w + prior / 2)


def expected(si: np.ndarray, sj: np.ndarray, enemy) -> np.ndarray:
    return sigmoid(si + np.where(enemy, -1.0, 1.0) * sj)


def residual(n: np.ndarray, w: np.ndarray, e: np.ndarray, tau2) -> np.ndarray:
    """The shrunk one-step logistic residual of a pair cell, 0 for an empty cell."""
    shrink = n / (n + NOISE / tau2)
    return shrink * (w - n * e) / np.maximum(n, 1) / (e * (1 - e))


def tau2(counts: Counts, prior: float) -> np.ndarray:
    """Each group's between-cell variance of win rates around the strength expectation, in
    probability units, by the method of moments over cells with at least MIN_TAU_GAMES games."""
    S = strength(counts.strength_n, counts.strength_w, prior)
    out = np.empty(len(GROUPS))
    for g, (a, b, enemy) in enumerate(GROUPS):
        n, w = counts.pair_n[g], counts.pair_w[g]
        e = expected(S[:, a, :, None], S[:, b, None, :], enemy)
        ok = n >= MIN_TAU_GAMES
        q = w[ok] / n[ok]
        d2 = (q - e[ok]) ** 2 - q * (1 - q) / n[ok]
        out[g] = max(float(np.sum(n[ok] * d2) / n[ok].sum()), TAU_FLOOR) if ok.any() else TAU_FLOOR
    return out


def gather(counts: Counts, champ: np.ndarray, patch: np.ndarray) -> Cells:
    """The counts of the cells each of these games reads."""
    c = np.asarray(champ).astype(np.int64)
    p = np.asarray(patch).astype(np.int64)[:, None]
    role = np.arange(SLOTS) % ROLES
    K = counts.strength_n.shape[2]
    s_idx = (p * ROLES + role) * K + c
    p_idx = (TERM_GROUP * counts.pair_n.shape[1] + p) * K * K + c[:, TERM_I] * K + c[:, TERM_J]
    return Cells(counts.strength_n.ravel()[s_idx], counts.strength_w.ravel()[s_idx],
                 counts.pair_n.ravel()[p_idx], counts.pair_w.ravel()[p_idx])


class Parts(NamedTuple):
    """h split into its signed terms: strength (..., SLOTS) and pairs (..., N_TERMS), or None."""
    strength: np.ndarray
    pairs: np.ndarray | None

    def total(self) -> np.ndarray:
        return self.strength.sum(axis=-1) + (0.0 if self.pairs is None else self.pairs.sum(axis=-1))


def parts(cells: Cells, prior: float, t2: np.ndarray | None) -> Parts:
    S = strength(cells.sn, cells.sw, prior)
    if t2 is None:
        return Parts(S * SLOT_SIGN, None)
    e = expected(S[..., TERM_I], S[..., TERM_J], TERM_ENEMY)
    return Parts(S * SLOT_SIGN, TERM_SIGN * residual(cells.pn, cells.pw, e, t2[TERM_GROUP]))


def draft(cells: Cells, model: Model) -> np.ndarray:
    """h, the draft part of the log-odds before the slope."""
    return parts(cells, model.prior, model.tau2).total()


def calibrate(h: np.ndarray, offset: np.ndarray, y: np.ndarray, max_steps: int = 50) -> float:
    """The slope s that maximizes the likelihood of sigmoid(offset + s h), by Newton's method."""
    s = 1.0
    y = np.asarray(y, dtype=np.float64)
    for _ in range(max_steps):
        p = sigmoid(offset + s * h)
        step = float(np.sum((p - y) * h)) / float(np.sum(p * (1 - p) * h * h))
        s -= step
        if abs(step) < 1e-12:
            break
    return s


def fit(counts: Counts, prior: float, pairs: bool, champ_v: np.ndarray, patch_v: np.ndarray,
        platform_v: np.ndarray, y_v: np.ndarray) -> tuple[Model, float]:
    """The model with this prior, its slope fitted on the validation games given, and its mean
    validation log loss."""
    t2 = tau2(counts, prior) if pairs else None
    model = Model(counts, prior, t2, 1.0)
    h = draft_chunked(model, champ_v, patch_v)
    offset = counts.alpha[np.asarray(platform_v)]
    model = model._replace(slope=calibrate(h, offset, y_v))
    return model, float(log_loss(sigmoid(offset + model.slope * h), y_v).mean())


def tune(counts: Counts, pairs: bool, champ_v, patch_v, platform_v, y_v, priors=PRIORS) -> tuple[Model, dict]:
    """The prior with the lowest validation log loss, and every prior's loss and slope."""
    record, best = {}, None
    for m in priors:
        model, loss = fit(counts, m, pairs, champ_v, patch_v, platform_v, y_v)
        record[m] = {"validation_log_loss": loss, "slope": model.slope}
        if best is None or loss < best[1]:
            best = (model, loss)
    return best[0], record


def draft_chunked(model: Model, champ: np.ndarray, patch: np.ndarray, block: int = 25_000) -> np.ndarray:
    out = np.empty(len(patch))
    for start in range(0, len(patch), block):
        stop = start + block
        out[start:stop] = draft(gather(model.counts, champ[start:stop], patch[start:stop]), model)
    return out


def logit(model: Model, champ: np.ndarray, patch: np.ndarray, platform: np.ndarray) -> np.ndarray:
    """logit q = alpha[server] + s h for each game."""
    return model.counts.alpha[np.asarray(platform)] + model.slope * draft_chunked(model, champ, patch)


class Removed(NamedTuple):
    """Cell changes for a chunk of evaluation games, int32 counts to subtract.

    per_id: Cells (c, SLOTS, ...) without each id's games in turn. duplicate: Cells (c, ...) of the
    games removed more than once by the per-id removals, so exact = sum over ids - duplicate.
    games (c,) the number of distinct games removed. shared (c, 4) the repeat incidences of a game
    shared with an earlier slot's id, by relation: teammates in this game and in the removed one,
    teammates here and opponents there, opponents here and there, opponents here and teammates there.
    """
    per_id: Cells
    duplicate: Cells
    games: np.ndarray
    shared: np.ndarray


def csr(player: np.ndarray, n_players: int) -> tuple[np.ndarray, np.ndarray]:
    """For each player id, the rows of player that hold it: rows[offsets[p]:offsets[p + 1]]."""
    flat = np.asarray(player).ravel()
    order = np.argsort(flat, kind="stable")
    order //= SLOTS
    rows = order.astype(np.int32)
    del order
    offsets = np.zeros(n_players + 1, np.int32)
    np.cumsum(np.bincount(flat, minlength=n_players), out=offsets[1:])
    return rows, offsets


def removal(champ_tr: np.ndarray, y_tr: np.ndarray, player_tr: np.ndarray, index: tuple[np.ndarray, np.ndarray],
            champ_ev: np.ndarray, player_ev: np.ndarray) -> Removed:
    """The cell changes of each evaluation game when its ids' training games leave. All games share
    one patch. index is csr(player_tr)."""
    rows, offsets = index
    c = len(champ_ev)
    player_ev = np.asarray(player_ev, dtype=np.int64)
    starts = offsets[player_ev].ravel()
    lens = offsets[player_ev + 1].ravel() - starts
    total = int(lens.sum())
    gj = np.repeat(np.arange(c * SLOTS, dtype=np.int32), lens)
    h = rows[np.repeat(starts - np.cumsum(lens) + lens, lens) + np.arange(total)]
    g = gj // SLOTS
    key = g.astype(np.int64) << 32 | h.astype(np.int64)
    order = np.argsort(key, kind="stable")
    key_sorted = key[order]
    first_sorted = np.ones(total, bool)
    first_sorted[1:] = key_sorted[1:] != key_sorted[:-1]
    run_start = np.maximum.accumulate(np.where(first_sorted, np.arange(total), 0))
    first = np.empty(total, bool)
    first[order] = first_sorted
    j_first = np.empty(total, np.int32)
    j_first[order] = (gj % SLOTS)[order][run_start]
    del key, key_sorted, order, run_start, first_sorted

    hc = champ_tr[h]
    blue = np.zeros(total, np.uint16)
    red = np.zeros(total, np.uint16)
    matches = np.zeros(total, np.uint8)
    for s in range(SLOTS):
        target = champ_ev[g, s]
        b = hc[:, s % ROLES] == target
        r = hc[:, ROLES + s % ROLES] == target
        blue |= b.astype(np.uint16) << s
        red |= r.astype(np.uint16) << s
        matches += b
        matches += r
    del hc
    yh = y_tr[h].astype(np.int32)

    def accumulate(sel: np.ndarray, at: np.ndarray, length: int) -> Cells:
        bl, rd, yy, at = blue[sel], red[sel], yh[sel], at[sel]
        sn, sw = np.zeros((length, SLOTS), np.int32), np.zeros((length, SLOTS), np.int32)
        for s in range(SLOTS):
            b, r = (bl >> s) & 1, (rd >> s) & 1
            sn[:, s] = np.bincount(at, weights=b | r, minlength=length)
            sw[:, s] = np.bincount(at, weights=b * yy + r * (1 - yy), minlength=length)
        two = matches[sel] >= 2
        bl, rd, yy, at = bl[two], rd[two], yy[two], at[two]
        pn, pw = np.zeros((length, N_TERMS), np.int32), np.zeros((length, N_TERMS), np.int32)
        for t, (i, j, grp) in enumerate(TERMS):
            bi, ri, bj, rj = (bl >> i) & 1, (rd >> i) & 1, (bl >> j) & 1, (rd >> j) & 1
            hit = (bi & rj) | (ri & bj) if GROUPS[grp][2] else (bi & bj) | (ri & rj)
            pn[:, t] = np.bincount(at, weights=hit, minlength=length)
            pw[:, t] = np.bincount(at, weights=hit * (bi * yy + ri * (1 - yy)), minlength=length)
        return Cells(sn, sw, pn, pw)

    every = np.ones(total, bool)
    per_id = accumulate(every, gj, c * SLOTS)
    per_id = Cells(*(a.reshape(c, SLOTS, -1) for a in per_id))
    repeat = ~first
    duplicate = accumulate(repeat, g, c)

    j = gj[repeat] % SLOTS
    jf = j_first[repeat]
    team_here = (j // ROLES) == (jf // ROLES)
    removed_players = player_tr[h[repeat]]
    ids = player_ev[g[repeat]]
    side_a = np.argmax(removed_players == ids[np.arange(len(j)), jf][:, None], axis=1) // ROLES
    side_b = np.argmax(removed_players == ids[np.arange(len(j)), j][:, None], axis=1) // ROLES
    team_there = side_a == side_b
    kind = np.where(team_here, np.where(team_there, 0, 1), np.where(team_there, 3, 2))
    shared = np.bincount(g[repeat] * 4 + kind, minlength=c * 4).reshape(c, 4)
    return Removed(per_id, duplicate, np.bincount(g[first], minlength=c), shared)


class Shifts(NamedTuple):
    """Changes to logit q of each evaluation game when its players' training games leave, float64
    unless noted. exact: each removed game once. multiset: a game holding two of the ids leaves twice.
    per_id (n, SLOTS) float32: one id at a time. classes (n, 4) for count_pairs: only the strength
    terms, or only one pair class's terms, take their exact values. clipped (n,) bool: the multiset
    removal emptied a cell below zero games and was clipped."""
    exact: np.ndarray
    multiset: np.ndarray
    per_id: np.ndarray
    classes: np.ndarray | None
    clipped: np.ndarray


def _minus(cells: Cells, delta: Cells) -> Cells:
    return Cells(*(a - d for a, d in zip(cells, delta)))


def _clip(cells: Cells) -> tuple[Cells, np.ndarray]:
    sn, pn = np.maximum(cells.sn, 0), np.maximum(cells.pn, 0)
    sw, pw = np.clip(cells.sw, 0, sn), np.clip(cells.pw, 0, pn)
    clipped = (cells.sn < 0).any(-1) | (cells.pn < 0).any(-1) | (sw != cells.sw).any(-1) | (pw != cells.pw).any(-1)
    return Cells(sn, sw, pn, pw), clipped


def shifts(model: Model, base: Cells, removed: Removed) -> Shifts:
    """Every removal variant's change to logit q for these games."""
    p0 = parts(base, model.prior, model.tau2)
    h0 = p0.total()
    per_id = Cells(*(a.astype(np.float64) for a in removed.per_id))
    summed = Cells(*(a.sum(axis=1) for a in per_id))
    exact_cells = _minus(base, _minus(summed, Cells(*(a.astype(np.float64) for a in removed.duplicate))))
    p1 = parts(exact_cells, model.prior, model.tau2)
    multi_cells, clipped = _clip(_minus(base, summed))
    c = len(h0)
    expand = Cells(*(np.repeat(a[:, None, :], SLOTS, axis=1) for a in base))
    one = parts(_minus(expand, per_id), model.prior, model.tau2).total()
    classes = None
    if model.tau2 is not None:
        classes = np.empty((c, 4))
        classes[:, 0] = p1.strength.sum(-1) - p0.strength.sum(-1)
        for k in range(len(CLASSES)):
            m = TERM_CLASS == k
            classes[:, 1 + k] = p1.pairs[:, m].sum(-1) - p0.pairs[:, m].sum(-1)
        classes *= model.slope
    s = model.slope
    return Shifts(s * (p1.total() - h0), s * (draft(multi_cells, model) - h0),
                  (s * (one - h0[:, None])).astype(np.float32), classes, clipped)


def chunk_shifts(models: dict[str, Model], champ_tr, y_tr, player_tr, index, champ_ev, player_ev, patch_ev) -> tuple[dict[str, Shifts], Removed]:
    """Removal shifts of a chunk of evaluation games of one patch, for models sharing one training set.
    The training arrays hold that patch's training games and index is csr() of their players."""
    removed = removal(champ_tr, y_tr, player_tr, index, champ_ev, player_ev)
    base = gather(next(iter(models.values())).counts, champ_ev, patch_ev)
    return {name: shifts(m, base, removed) for name, m in models.items()}, removed


def exact_pass(models: dict[str, Model], champ_tr, y_tr, player_tr, patch_tr, champ_ev, player_ev, patch_ev,
               n_players: int, chunk: int = 4_000) -> tuple[dict[str, Shifts], dict[str, np.ndarray]]:
    """Removal shifts of every evaluation game for each model, which all share one training set.
    Inputs are the design's training games and the evaluation games, in memory. Returns the shifts in
    evaluation order and the diagnostics: games removed and shared incidences by relation."""
    n = len(patch_ev)
    out = {name: Shifts(np.empty(n), np.empty(n), np.empty((n, SLOTS), np.float32),
                        np.empty((n, 4)) if m.tau2 is not None else None, np.empty(n, bool))
           for name, m in models.items()}
    games, shared = np.empty(n, np.int32), np.empty((n, 4), np.int32)
    for p in np.unique(patch_ev):
        tr = np.flatnonzero(patch_tr == p)
        ev = np.flatnonzero(patch_ev == p)
        whole = len(tr) == len(patch_tr)
        c_tr, y_p, pl_tr = (champ_tr, y_tr, player_tr) if whole else (champ_tr[tr], y_tr[tr], player_tr[tr])
        index = csr(pl_tr, n_players)
        for start in range(0, len(ev), chunk):
            at = ev[start:start + chunk]
            sh, removed = chunk_shifts(models, c_tr, y_p, pl_tr, index, champ_ev[at], player_ev[at], patch_ev[at])
            games[at], shared[at] = removed.games, removed.shared
            for name, s in sh.items():
                for field, value in zip(Shifts._fields, s):
                    if value is not None:
                        getattr(out[name], field)[at] = value
        del index, c_tr, y_p, pl_tr
    return out, {"games": games, "shared": shared}
