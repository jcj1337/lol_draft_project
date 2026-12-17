"""Validate Q1.3's leave-players-out regression on synthetic worlds whose leak is known (stage 1.3).

    set OPENBLAS_NUM_THREADS=1
    python -m scripts.q1_3.synthetic                 # outputs/q1_3/synthetic.json and synthetic.md
    python -m scripts.q1_3.synthetic --fast          # small worlds, one seed, a few seconds
    python -m scripts.q1_3.synthetic --seeds 18 --out <dir>   # more worlds per scenario

Q1.3 §4.2 measures the leak L, the part of a model's Delta that comes from having seen the test
games' players, by a paired comparison. M is fitted on the train fold, M- on the train-fold games
with no reserved player id, and the slope lambda of d_g = loss(M-) - loss(M) on k_g, the number of
reserved ids in game g, is measured directly. L = 10 lambda / rho extrapolates to ten unseen players.
It assumes that leaks add across players and that shrinkage rises with cell size and is concave, so
that rho lies in rho_range(f). The real data can check neither, because no game there has ten
players the model has never seen.

Here every game's true win probability is known, so the leak is known too. A world has champion
strengths, antisymmetric lane interactions, bot-lane ally interactions, players with a heavy-tailed
activity (lognormal, capped), a pool of one to three champions and a personal edge on each, and
in some scenarios a personal edge per lane matchup or duos with a shared synergy. Toy counting
models stand in for stage 1.4's models. The split, the designs, the losses, the slope, the
clustered intervals and the bracket all come from src/splits.py and src/evaluation.py, the code
stage 1.5 will run.

  A. The game-level readout: lambda, the bracket for L_pair and R, the linearity of d in k, against
     the true leak, per scenario and world seed, and over f = 2%, 5% and 10%.
  B. The term-level readout per pair class, against the true leak of each class.
  C. The leakage safeguards of Q1.3 §7, each with a planted leak it must catch. These are the hard
     checks: the script exits with status 1 if one fails.

The true leak is computed without outcome noise, from expected log losses under the true
probability, in three ways:

  twin   L = mean[(p - p_new)((z_M - side_M) - (z_T - side_T))] over the test fold. p_new is the
         probability of the same draft when its ten players' edges and synergies are drawn afresh,
         and T is M's family fitted to the same training drafts with outcomes drawn from p_new, a
         twin that cannot have learned anyone. This is this world's leak, without the chance term
         below. It still holds products of different players' edges in a shared cell, which have
         mean zero over worlds and which no single-player removal can see, so the slope targets
         its mean over worlds rather than its value in one world.
  same   Delta on the test fold under p minus Delta on the same drafts under p_new. It adds a chance
         term: a finite world's players have a nonzero mean edge on each champion, which moves the
         baseline's loss as well as the model's. Its mean over worlds is zero.
  fresh  Delta on the test fold minus Delta on games of a second world of new players. It adds the
         chance term, the shift in champion mix between two finite worlds and sampling noise.

Given the fitted models and the reserved ids, the expected slope over test outcomes is lambda*, the
slope of expected d under the true p, so (lambda - lambda*) / SE checks the clustered SE directly.
A synthetic world needs far more leverage than the real data to make leaks measurable, and the
report sets the two side by side. Results describe these toy worlds, not the real data.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.p0.build import REPO, code_version, peak_memory_mb, sha256
from src.evaluation import (EPSILON, Estimate, Stat, bonferroni_z, combine, estimate, gain, leak_bracket, log_loss,
                            mean, permuted, ratio, relabelled, rho_range, sigmoid, slope, subset_mean, term_contribution)
from src.splits import RESERVE_KEY, RESERVE_SHARE, TEST, Split, designs, folds, reserved_count, reserved_ids

ROLES, SLOTS, CHAMPIONS, POOL = 5, 10, 24, 3
ADC, SUPPORT = 3, 4
CODES = {"platform": ["EUW1", "KR", "NA1", "VN2", "SYN"], "crawled_from": ["diamond_plus", "emerald"]}
SIDE = 0.04
STRENGTH_SD, LANE_SD, ALLY_SD = 0.15, 0.10, 0.10
ZIPF = 1.0
MAIN_SHARE = (0.55, 0.90)
# Pseudo-counts 4 / sd^2: the posterior-mean shrinkage n / (n + n0) for an effect of that SD, at a
# quarter nat of Fisher information per game.
N0_STRENGTH, N0_PAIR = 4 / STRENGTH_SD**2, 4 / LANE_SD**2
SHARES = (0.02, 0.05, 0.10)
FAMILIES = {"S": False, "SP": True}
CLASSES = {"lane": tuple((r, ROLES + r) for r in range(ROLES)),
           "ally": ((ADC, SUPPORT), (ROLES + ADC, ROLES + SUPPORT))}
K_BINS = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3+", 3, SLOTS))
TRUTHS = ("twin", "same", "fresh")
REAL_LEVERAGE = {"strength": 1.8e-4, "lane": 2.3e-4, "ally": 6.6e-4}  # per-patch means, Q1.3 §2.3
NODES = np.polynomial.hermite.hermgauss(24)
RELABEL_KEY, PERMUTE_KEY = 0x7E57, 0x9E4A
DRAW_KEYS = tuple(range(RESERVE_KEY + 1, RESERVE_KEY + 13))
DRAW_SCENARIOS = ("moderate", "strong")
LEVERAGE_GAMES = 100_000


class Scenario(NamedTuple):
    """One kind of world. Edges and synergies are in log-odds."""
    tau: float           # SD of a player's personal edge on each champion of their pool
    matchup_sd: float    # SD of a player's extra edge on a pool champion against one enemy laner's champion
    one_trick: float     # share of players whose pool is a single champion
    activity_sd: float   # SD of the log of a player's activity weight
    activity_cap: float  # activity weights are capped at this multiple of the median
    duo_share: float     # share of ADC players who always queue with one support
    duo_sd: float        # SD of a duo's synergy


BASE = Scenario(tau=0.3, matchup_sd=0.0, one_trick=0.3, activity_sd=2.0, activity_cap=30.0, duo_share=0.0, duo_sd=0.0)
SCENARIOS = {
    "null": BASE._replace(tau=0.0),
    "moderate": BASE,
    "strong": BASE._replace(tau=0.6, one_trick=0.7, activity_sd=2.5, activity_cap=50.0),
    "matchups": BASE._replace(matchup_sd=0.3),
    "duos": BASE._replace(duo_share=0.4, duo_sd=0.6),
}
SWEEP = ("moderate", "matchups")


class Size(NamedTuple):
    games: int    # games per world, before the 70/10/20 split
    fresh: int    # games of a second world of new players
    players: int  # player ids per role
    seeds: int


FULL = Size(games=1_200_000, fresh=240_000, players=20_000, seeds=6)
FAST = Size(games=100_000, fresh=10_000, players=3_000, seeds=1)


class Champions(NamedTuple):
    strength: np.ndarray    # (ROLES, CHAMPIONS)
    lane: np.ndarray        # (ROLES, CHAMPIONS, CHAMPIONS) blue's edge with a against b; lane[r, a, b] = -lane[r, b, a]
    ally: np.ndarray        # (CHAMPIONS, CHAMPIONS) a team's edge with this (ADC, support) pair
    popularity: np.ndarray  # (ROLES, CHAMPIONS) Zipf weights, each row summing to 1


class Population(NamedTuple):
    cdf: np.ndarray      # (ROLES, players) cumulative activity; a duo's support has none of their own
    pool: np.ndarray     # (ROLES, players, POOL) uint8 champions, main first
    pick: np.ndarray     # (ROLES, players, POOL) cumulative pick probabilities over the pool
    edge: np.ndarray     # (ROLES, players, POOL) personal edge on each pool champion
    matchup: np.ndarray | None  # (ROLES, players, POOL, CHAMPIONS) extra edge against each enemy laner's champion
    partner: np.ndarray  # (players,) the support each ADC always queues with, -1 for none
    synergy: np.ndarray  # (players,) the synergy of each ADC's duo, 0 for none


class Games(NamedTuple):
    """player (n, 10) int32 ids, role r at slots r (blue) and 5 + r (red), dense over the world.
    champ (n, 10) uint8. y (n,) int8 blue's result. p (n,) the true P(blue wins). p_new (n,) the same
    for the same draft with ten players never seen, edges and synergies integrated out. y_unseen (n,)
    int8 an outcome drawn from p_new."""
    player: np.ndarray
    champ: np.ndarray
    y: np.ndarray
    p: np.ndarray
    p_new: np.ndarray
    y_unseen: np.ndarray


class World(NamedTuple):
    games: Games
    fresh: Games
    player_hash: np.ndarray  # (5 * players,) uint64
    rowid: np.ndarray
    platform: np.ndarray
    source: np.ndarray


class Fit(NamedTuple):
    """A toy counting model. side is a log-odds; the tables are shrunk log-odds."""
    side: float
    strength: np.ndarray          # (ROLES, CHAMPIONS)
    lane: np.ndarray | None       # (ROLES, CHAMPIONS, CHAMPIONS), antisymmetric
    ally: np.ndarray | None       # (CHAMPIONS, CHAMPIONS)


def champions(rng: np.random.Generator) -> Champions:
    z = rng.normal(0, LANE_SD, (ROLES, CHAMPIONS, CHAMPIONS))
    rank = rng.permuted(np.tile(np.arange(1.0, CHAMPIONS + 1), (ROLES, 1)), axis=1)
    popularity = rank**-ZIPF
    return Champions(strength=rng.normal(0, STRENGTH_SD, (ROLES, CHAMPIONS)),
                     lane=(z - z.transpose(0, 2, 1)) / np.sqrt(2),
                     ally=rng.normal(0, ALLY_SD, (CHAMPIONS, CHAMPIONS)),
                     popularity=popularity / popularity.sum(axis=1, keepdims=True))


def population(rng: np.random.Generator, s: Scenario, champs: Champions, players: int) -> Population:
    activity = np.exp(rng.normal(0, s.activity_sd, (ROLES, players)))
    activity = np.minimum(activity, s.activity_cap * np.median(activity, axis=1, keepdims=True))
    pool = np.empty((ROLES, players, POOL), np.uint8)
    for r in range(ROLES):
        keys = np.log(champs.popularity[r]) + rng.gumbel(size=(players, CHAMPIONS))
        pool[r] = np.argsort(-keys, axis=1)[:, :POOL]
    size = 1 + rng.choice(POOL, size=(ROLES, players), p=[s.one_trick, (1 - s.one_trick) / 2, (1 - s.one_trick) / 2])
    main = rng.uniform(*MAIN_SHARE, (ROLES, players))
    pick = np.stack([np.where(size == 1, 1.0, main), np.where(size == 3, (1 + main) / 2, 1.0), np.ones_like(main)], axis=-1)
    edge = rng.normal(0, s.tau, (ROLES, players, POOL))
    matchup = rng.normal(0, s.matchup_sd, (ROLES, players, POOL, CHAMPIONS)).astype(np.float32) if s.matchup_sd else None
    duo = rng.random(players) < s.duo_share
    partner = np.full(players, -1, np.int64)
    partner[duo] = rng.choice(players, int(duo.sum()), replace=False)
    activity[SUPPORT, partner[duo]] = 0.0
    synergy = np.where(duo, rng.normal(0, s.duo_sd, players), 0.0)
    return Population(np.cumsum(activity, axis=1), pool, pick, edge, matchup, partner, synergy)


def draw(rng: np.random.Generator, cdf: np.ndarray, n: int) -> np.ndarray:
    return np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1], side="right"), len(cdf) - 1)


def opponents(rng: np.random.Generator, cdf: np.ndarray, n: int, blue: np.ndarray | None = None,
              red: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Two distinct players per game, drawn by activity unless given."""
    blue = draw(rng, cdf, n) if blue is None else blue
    red = draw(rng, cdf, n) if red is None else red
    while (same := blue == red).any():
        red[same] = draw(rng, cdf, int(same.sum()))
    return blue, red


def unseen(eta: np.ndarray, var: np.ndarray) -> np.ndarray:
    """E sigmoid(eta + sqrt(var) Z) for standard normal Z, by Gauss-Hermite quadrature."""
    sd = np.sqrt(2 * var)
    out = np.zeros_like(eta)
    for x, w in zip(*NODES):
        out += w * sigmoid(eta + sd * x)
    return np.where(var > 0, out / np.sqrt(np.pi), sigmoid(eta))


def play(rng: np.random.Generator, pop: Population, champs: Champions, s: Scenario, n: int) -> Games:
    players = pop.cdf.shape[1]
    player = np.empty((n, SLOTS), np.int32)
    champ = np.empty((n, SLOTS), np.uint8)
    eta = np.full(n, SIDE)
    personal = np.zeros(n)
    for r in range(ROLES):
        if r == SUPPORT:
            # A duo's support plays every game of their ADC and no other; solo supports are drawn by activity.
            given = [np.where(pop.partner[a] >= 0, pop.partner[a], draw(rng, pop.cdf[r], n)) for a in adc]
            ids = opponents(rng, pop.cdf[r], n, *given)
        else:
            ids = opponents(rng, pop.cdf[r], n)
        if r == ADC:
            adc = ids
        picks = []
        for team, i in enumerate(ids):
            u = rng.random(n)
            k = (u >= pop.pick[r, i, 0]).astype(np.intp) + (u >= pop.pick[r, i, 1])
            c = pop.pool[r, i, k]
            player[:, team * ROLES + r] = r * players + i
            champ[:, team * ROLES + r] = c
            picks.append((i, k, c))
        (ib, kb, cb), (ir, kr, cr) = picks
        eta += champs.strength[r, cb] - champs.strength[r, cr] + champs.lane[r, cb, cr]
        personal += pop.edge[r, ib, kb] - pop.edge[r, ir, kr]
        if pop.matchup is not None:
            personal += pop.matchup[r, ib, kb, cr] - pop.matchup[r, ir, kr, cb]
    eta += champs.ally[champ[:, ADC], champ[:, SUPPORT]] - champs.ally[champ[:, ROLES + ADC], champ[:, ROLES + SUPPORT]]
    personal += pop.synergy[adc[0]] - pop.synergy[adc[1]]
    duos = (pop.partner[adc[0]] >= 0).astype(np.float64) + (pop.partner[adc[1]] >= 0)
    p = sigmoid(eta + personal)
    p_new = unseen(eta, SLOTS * (s.tau**2 + s.matchup_sd**2) + duos * s.duo_sd**2)
    return Games(player, champ, (rng.random(n) < p).astype(np.int8), p, p_new, (rng.random(n) < p_new).astype(np.int8))


def world(s: Scenario, seed: int, size: Size) -> World:
    rng = np.random.default_rng(seed)
    champs = champions(rng)
    games = play(rng, population(rng, s, champs, size.players), champs, s, size.games)
    fresh = play(rng, population(rng, s, champs, size.players), champs, s, size.fresh)
    return World(games, fresh,
                 player_hash=rng.integers(0, 2**63, ROLES * size.players, dtype=np.uint64),
                 rowid=np.arange(size.games, dtype=np.int64) + seed * 10**9,
                 platform=rng.integers(0, len(CODES["platform"]), size.games).astype(np.uint8),
                 source=rng.integers(0, len(CODES["crawled_from"]), size.games).astype(np.uint8))


def split_at(w: World, share: float, key: int = RESERVE_KEY) -> tuple[Split, np.ndarray]:
    reserved = reserved_ids(w.player_hash, share, key)
    return Split(fold=folds(w.rowid), reserved=reserved_count(w.games.player, reserved), rowid=w.rowid,
                 platform=w.platform, source=w.source), reserved


def fit(champ: np.ndarray, y: np.ndarray, pairs: bool) -> Fit:
    """side: logit of blue's rate. strength: each (role, champion) cell's team win rate, shrunk to
    1/2 with a pseudo-count, as log-odds. With pairs: one Newton step per pair cell on the strength
    model's residuals, shrunk by W / (W + N0_PAIR / 4), W the cell's Fisher information. Lane cells
    pool both sides' view, so the table is antisymmetric. Ally cells are (ADC, support) per team."""
    y = y.astype(np.float64)
    side = float(np.log(y.mean() / (1 - y.mean())))
    strength = np.empty((ROLES, CHAMPIONS))
    for r in range(ROLES):
        blue, red = champ[:, r], champ[:, ROLES + r]
        n = np.bincount(blue, minlength=CHAMPIONS) + np.bincount(red, minlength=CHAMPIONS)
        wins = np.bincount(blue, weights=y, minlength=CHAMPIONS) + np.bincount(red, weights=1 - y, minlength=CHAMPIONS)
        rate = (wins + N0_STRENGTH / 2) / (n + N0_STRENGTH)
        strength[r] = np.log(rate / (1 - rate))
    model = Fit(side, strength, None, None)
    if not pairs:
        return model
    q = sigmoid(forecast(model, champ))
    e, info = y - q, q * (1 - q)
    del q, y
    cells = CHAMPIONS * CHAMPIONS

    def table(plus: np.ndarray, minus: np.ndarray) -> np.ndarray:
        num = np.bincount(plus, weights=e, minlength=cells) - np.bincount(minus, weights=e, minlength=cells)
        den = np.bincount(plus, weights=info, minlength=cells) + np.bincount(minus, weights=info, minlength=cells)
        return (num / (den + N0_PAIR / 4)).reshape(CHAMPIONS, CHAMPIONS)

    def key(a: int, b: int) -> np.ndarray:
        return champ[:, a].astype(np.intp) * CHAMPIONS + champ[:, b]

    lane = np.stack([table(key(r, ROLES + r), key(ROLES + r, r)) for r in range(ROLES)])
    return model._replace(lane=lane, ally=table(key(ADC, SUPPORT), key(ROLES + ADC, ROLES + SUPPORT)))


def columns(m: Fit, champ: np.ndarray):
    """Each game's additive log-odds terms after the side, as (class, values): the strength terms
    summed over slots, then each pair term, positions in CLASSES order."""
    yield "strength", sum(m.strength[r, champ[:, r]] - m.strength[r, champ[:, ROLES + r]] for r in range(ROLES))
    if m.lane is not None:
        for a, b in CLASSES["lane"]:
            yield "lane", m.lane[a, champ[:, a], champ[:, b]]
        yield "ally", m.ally[champ[:, ADC], champ[:, SUPPORT]]
        yield "ally", -m.ally[champ[:, ROLES + ADC], champ[:, ROLES + SUPPORT]]


def terms(m: Fit, champ: np.ndarray) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {}
    for cls, values in columns(m, champ):
        out.setdefault(cls, []).append(values)
    return out


def forecast(m: Fit, champ: np.ndarray) -> np.ndarray:
    """Log-odds of blue's win."""
    z = np.full(len(champ), m.side)
    for _, values in columns(m, champ):
        z += values
    return z


def expected_loss(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-game log loss of forecast q, averaged over the outcome when blue wins with probability p."""
    return -(p * np.log(q) + (1 - p) * np.log1p(-q))


def summary(e: Estimate) -> dict:
    lo, hi = e.interval()
    return {"value": e.value, "se": e.se, "se_independent": e.se_independent, "inflation": e.inflation, "low": lo, "high": hi}


def iid(x: np.ndarray) -> dict:
    return {"value": float(x.mean()), "se": float(x.std() / np.sqrt(len(x)))}


def inside(x: float, lo: float, hi: float) -> bool:
    return min(lo, hi) <= x <= max(lo, hi)


def leverage(g: Games, train: np.ndarray, test: np.ndarray) -> dict:
    """Each test appearance's id's share of the training games in its strength cell (role, champion),
    its lane cell (role, own champion, enemy champion) and, for ADC and support, its ally cell (ADC
    champion, support champion), both sides counted. Over the first LEVERAGE_GAMES test games."""
    tr, te = np.flatnonzero(train), np.flatnonzero(test)[:LEVERAGE_GAMES]
    C = CHAMPIONS

    def shares(slots: list[tuple[int, ...]], cell_of) -> np.ndarray:
        def keys(idx):
            ids = np.concatenate([g.player[idx, s[0]].astype(np.int64) for s in slots])
            cell = np.concatenate([cell_of(idx, s) for s in slots])
            return ids * C * C + cell, cell
        train_keys, train_cells = keys(tr)
        train_keys.sort()
        cell_games = np.bincount(train_cells, minlength=C * C)
        test_keys, test_cells = keys(te)
        own = np.searchsorted(train_keys, test_keys, side="right") - np.searchsorted(train_keys, test_keys, side="left")
        return own / np.maximum(cell_games[test_cells], 1)

    out = {"strength": [], "lane": [], "ally": []}
    for r in range(ROLES):
        sides = [(r, ROLES + r), (ROLES + r, r)]
        out["strength"].append(shares(sides, lambda idx, s: g.champ[idx, s[0]].astype(np.int64)))
        out["lane"].append(shares(sides, lambda idx, s: g.champ[idx, s[0]].astype(np.int64) * C + g.champ[idx, s[1]]))
    bot = [(slot, a, b) for a, b in CLASSES["ally"] for slot in (a, b)]
    out["ally"].append(shares(bot, lambda idx, s: g.champ[idx, s[1]].astype(np.int64) * C + g.champ[idx, s[2]]))
    res = {}
    for name, parts in out.items():
        w = np.concatenate(parts)
        res[name] = {"mean": float(w.mean()), "median": float(np.median(w)), "p99": float(np.quantile(w, 0.99)),
                     "above_1pct": float((w > 0.01).mean()), "real_mean": REAL_LEVERAGE[name],
                     "ratio_to_real": float(w.mean() / REAL_LEVERAGE[name])}
    return res


def truths(models: dict, twins: dict, z: dict, tg: Games, fresh: Games) -> dict:
    """The true leak of each family, of the pair gain and of each pair class, by the three
    definitions in the module docstring, from expected losses. Family leaks come with an
    independent-games standard error, for scale."""
    out = {}
    gap = tg.p - tg.p_new
    gain_seen, gain_new = {}, {}
    for fam, m in models.items():
        q0 = sigmoid(m.side)
        delta_seen = expected_loss(q0, tg.p) - expected_loss(sigmoid(z[fam]), tg.p)
        zf = forecast(m, fresh.champ)
        delta_fresh = expected_loss(q0, fresh.p) - expected_loss(sigmoid(zf), fresh.p)
        zt = forecast(twins[fam], tg.champ)
        out[fam] = {"delta_seen": iid(delta_seen), "delta_fresh": iid(delta_fresh),
                    "twin": iid(gap * ((z[fam] - m.side) - (zt - twins[fam].side))),
                    "same": iid(gap * (z[fam] - m.side))}
        out[fam]["fresh"] = {"value": out[fam]["delta_seen"]["value"] - out[fam]["delta_fresh"]["value"],
                             "se": float(np.hypot(out[fam]["delta_seen"]["se"], out[fam]["delta_fresh"]["se"]))}
        gain_seen[fam], gain_new[fam] = delta_seen, delta_fresh
    g_seen = gain_seen["SP"] - gain_seen["S"]
    out["pair"] = {"gain_seen": iid(g_seen), "gain_fresh": iid(gain_new["SP"] - gain_new["S"])}
    for t in TRUTHS:
        leak = out["SP"][t]["value"] - out["S"][t]["value"]
        out["pair"][t] = {"leak": leak, "r": 1 - leak / out["pair"]["gain_seen"]["value"]}
    m, z_sp = models["SP"], z["SP"]
    zf = forecast(m, fresh.champ)
    tm, tt, tf = terms(m, tg.champ), terms(twins["SP"], tg.champ), terms(m, fresh.champ)
    out["terms"] = {}
    for cls, positions in CLASSES.items():
        seen = sum(float((expected_loss(sigmoid(z_sp - tm[cls][j]), tg.p) - expected_loss(sigmoid(z_sp), tg.p)).mean())
                   for j in range(len(positions)))
        new = sum(float((expected_loss(sigmoid(zf - tf[cls][j]), fresh.p) - expected_loss(sigmoid(zf), fresh.p)).mean())
                  for j in range(len(positions)))
        # E_p c_t - E_p_new c_t = (p - p_new) t exactly, since expected log loss is linear in p.
        same = sum(float((gap * tm[cls][j]).mean()) for j in range(len(positions)))
        twin = sum(float((gap * (tm[cls][j] - tt[cls][j])).mean()) for j in range(len(positions)))
        out["terms"][cls] = {"leak_twin": twin, "leak_same": same, "contribution_seen": seen, "contribution_fresh": new,
                             "r": {"twin": 1 - twin / seen, "same": 1 - same / seen, "fresh": new / seen}}
    return out


def by_k(d: np.ndarray, k: np.ndarray, a: Stat, lam: Stat, player: np.ndarray) -> list[dict]:
    """Mean d in each bin of k, and its departure from the fitted line at the bin's mean k."""
    rows = []
    for label, lo, hi in K_BINS:
        m = (k >= lo) & (k <= hi)
        if not m.any():
            rows.append({"k": label, "games": 0})
            continue
        kbar = float(k[m].mean())
        sm = subset_mean(d, m)
        dev = estimate(combine((1.0, sm), (-1.0, a), (-kbar, lam)), player)
        rows.append({"k": label, "games": int(m.sum()), "mean_k": kbar, "mean_d": summary(estimate(sm, player)),
                     "departure": summary(dev), "z": dev.value / dev.se})
    return rows


def linear(rows: list[dict]) -> bool:
    """No departure from the line at k = 2 or 3+ beyond Bonferroni-corrected 95% intervals."""
    z = bonferroni_z(2)
    return all(abs(r["z"]) < z for r in rows if r["k"] in ("2", "3+") and r["games"])


def family_leak(lam: Estimate, truth: float, share: float) -> dict:
    """The per-family extrapolation 10 lambda / rho over rho_range(share), against the truth."""
    lo, hi = rho_range(share)
    point = sorted([10 * lam.value / hi, 10 * lam.value / lo])
    a, b = lam.interval()
    corners = [10 * x / r for x in (a, b) for r in (lo, hi)]
    return {"point": point, "widened": [min(corners), max(corners)],
            "rho_true": 10 * lam.value / truth if truth else float("nan"),
            "in_point": inside(truth, *point), "in_widened": inside(truth, min(corners), max(corners))}


class Fold(NamedTuple):
    """One world's test fold and the primary fits scored on it."""
    world: World
    train: np.ndarray    # M's training games, a mask over the world's games
    test: np.ndarray     # indices of the test-fold games
    games: Games         # the test-fold games
    cluster: np.ndarray  # (n, 10) the test games' player ids renumbered densely, column-major, for estimate()
    models: dict         # family -> M
    twins: dict          # family -> M's people-blind twin
    z: dict              # family -> M's log-odds on the test fold
    truth: dict


def readout(c: Fold, reserved: np.ndarray, minus: Fit, zm: np.ndarray, share: float) -> dict:
    """Q1.3 §4.2's term-level readout per pair class, for the pair family, with each class's truth."""
    lo, hi = rho_range(share)
    tg, m, z = c.games, c.models["SP"], c.z["SP"]
    tm, tmm = terms(m, tg.champ), terms(minus, tg.champ)
    out = {}
    for cls, positions in CLASSES.items():
        status = [(reserved[tg.player[:, a]], reserved[tg.player[:, b]]) for a, b in positions]
        counts = [int((ra & rb).sum()) for ra, rb in status]
        if min(counts) == 0:
            out[cls] = {"both_reserved_terms": sum(counts), "estimable": False}
            continue
        diffs, diffs_oracle, denoms = [], [], []
        for j, (ra, rb) in enumerate(status):
            both, none = ra & rb, ~ra & ~rb
            contribution = term_contribution(z, tm[cls][j], tg.y)
            dc = contribution - term_contribution(zm, tmm[cls][j], tg.y)
            ce = expected_loss(sigmoid(z - tm[cls][j]), tg.p) - expected_loss(sigmoid(z), tg.p)
            dce = ce - (expected_loss(sigmoid(zm - tmm[cls][j]), tg.p) - expected_loss(sigmoid(zm), tg.p))
            diffs += [(1.0, subset_mean(dc, both)), (-1.0, subset_mean(dc, none))]
            diffs_oracle += [(1.0, subset_mean(dce, both)), (-1.0, subset_mean(dce, none))]
            denoms.append((1.0, mean(contribution)))
        leak, denom = combine(*diffs), combine(*denoms)
        r = estimate(combine((-1.0, ratio(leak, denom)), constant=1.0), c.cluster)
        corners = [1 - x / rr for x in (1 - r.interval()[0], 1 - r.interval()[1]) for rr in (lo, hi)]
        point = sorted(1 - (1 - r.value) / rr for rr in (lo, hi))
        truth = c.truth["terms"][cls]
        r_true = truth["r"]
        out[cls] = {"both_reserved_terms": sum(counts), "estimable": True, "terms": len(positions) * len(tg.y),
                    "leak": summary(estimate(leak, c.cluster)), "leak_oracle": summary(estimate(combine(*diffs_oracle), c.cluster)),
                    "sum_contribution": summary(estimate(denom, c.cluster)), "r": summary(r),
                    "r_point": point, "r_widened": [min(corners), max(corners)],
                    "truth": truth,
                    "in_point": {t: inside(r_true[t], *point) for t in TRUTHS},
                    "in_widened": {t: inside(r_true[t], min(corners), max(corners)) for t in TRUTHS}}
    return out


def overlap(c: Fold, share: float, split: Split, reserved: np.ndarray, primary, plo) -> dict:
    """Experiments A and B at one reserved share. primary and plo are designs()' primary and
    leave_players_out at this share."""
    w, tg, truth = c.world, c.games, c.truth
    if not (np.array_equal(primary.train, c.train) and np.array_equal(np.flatnonzero(primary.test), c.test)
            and np.array_equal(plo.test, primary.test)):
        raise AssertionError("M must keep its fitting set, and M and M- must be scored on the same test fold")
    k = split.reserved[c.test]
    out = {"share": share, "rho_range": rho_range(share), "m_minus_share": float(plo.train.sum() / primary.train.sum()),
           "var_k": float(k.var()), "families": {}}
    slopes, zm, minus = {}, {}, {}
    for fam, pairs in FAMILIES.items():
        minus[fam] = fit(w.games.champ[plo.train], w.games.y[plo.train], pairs)
        zm[fam] = forecast(minus[fam], tg.champ)
        q, qm = sigmoid(c.z[fam]), sigmoid(zm[fam])
        dg = log_loss(qm, tg.y) - log_loss(q, tg.y)
        de = expected_loss(qm, tg.p) - expected_loss(q, tg.p)
        a, lam = slope(dg, k)
        ao, lamo = slope(de, k)
        slopes[fam] = lam
        lam_e = estimate(lam, c.cluster)
        rows, rows_o = by_k(dg, k, a, lam, c.cluster), by_k(de, k, ao, lamo, c.cluster)
        out["families"][fam] = {
            "lambda": summary(lam_e), "intercept": summary(estimate(a, c.cluster)),
            "lambda_oracle": summary(estimate(lamo, c.cluster)), "intercept_oracle": summary(estimate(ao, c.cluster)),
            "by_k": rows, "by_k_oracle": rows_o, "linear": linear(rows), "linear_oracle": linear(rows_o),
            "leak": {t: family_leak(lam_e, truth[fam][t]["value"], share) for t in TRUTHS},
            "rho_true_oracle": {t: 10 * lamo.value / truth[fam][t]["value"] if truth[fam][t]["value"] else float("nan")
                                for t in TRUTHS}}
    g_pair = gain(sigmoid(c.z["SP"]), sigmoid(c.z["S"]), tg.y)
    b = leak_bracket(slopes["SP"], slopes["S"], g_pair, share)
    ll, lh, rl, rh = (estimate(b[name], c.cluster) for name in ("leak_low", "leak_high", "r_low", "r_high"))
    leak_widened = [min(ll.interval()[0], lh.interval()[0]), max(ll.interval()[1], lh.interval()[1])]
    r_widened = [min(rl.interval()[0], rh.interval()[0]), max(rl.interval()[1], rh.interval()[1])]
    out["pair"] = {"gain": summary(estimate(g_pair, c.cluster)), "leak_low": summary(ll), "leak_high": summary(lh),
                   "r_low": summary(rl), "r_high": summary(rh), "leak_widened": leak_widened, "r_widened": r_widened,
                   "ordered": ll.value <= lh.value,
                   "leak_in_point": {t: inside(truth["pair"][t]["leak"], ll.value, lh.value) for t in TRUTHS},
                   "leak_in_widened": {t: inside(truth["pair"][t]["leak"], *leak_widened) for t in TRUTHS},
                   "r_in_point": {t: inside(truth["pair"][t]["r"], rl.value, rh.value) for t in TRUTHS},
                   "r_in_widened": {t: inside(truth["pair"][t]["r"], *r_widened) for t in TRUTHS}}
    out["terms"] = readout(c, reserved, minus["SP"], zm["SP"], share)
    return out


def study(name: str, s: Scenario, seed: int, size: Size, shares: tuple[float, ...] = (RESERVE_SHARE,),
          with_leverage: bool = True) -> dict:
    """Experiments A and B on one world."""
    t0 = time.time()
    w = world(s, seed, size)
    c, out = None, {}
    for share in shares:
        split, reserved = split_at(w, share)
        d = designs(split, CODES)
        primary, plo = d["primary"], d["leave_players_out"]
        del d
        if c is None:
            c = primary_fold(w, primary)
            lev = leverage(w.games, primary.train, primary.test) if with_leverage else None
        out[str(share)] = overlap(c, share, split, reserved, primary, plo)
    return {"scenario": name, "seed": seed, "games": size.games, "test_games": len(c.test), "fresh_games": size.fresh,
            "leverage": lev, "truth": c.truth, "shares": out, "seconds": round(time.time() - t0, 1)}


def primary_fold(w: World, primary) -> Fold:
    """M and its twin for each family, fitted on designs()' primary training games, and the truth."""
    g = w.games
    test = np.flatnonzero(primary.test)
    tg = Games(*(a[test] for a in g))
    models = {fam: fit(g.champ[primary.train], g.y[primary.train], pairs) for fam, pairs in FAMILIES.items()}
    twins = {fam: fit(g.champ[primary.train], g.y_unseen[primary.train], pairs) for fam, pairs in FAMILIES.items()}
    z = {fam: forecast(m, tg.champ) for fam, m in models.items()}
    cluster = np.asfortranarray(np.unique(tg.player, return_inverse=True)[1].reshape(tg.player.shape).astype(np.intp))
    return Fold(w, primary.train, test, tg, cluster, models, twins, z, truths(models, twins, z, tg, w.fresh))


def spread_of(x: np.ndarray) -> dict:
    return {"mean": float(x.mean()), "se_of_mean": float(x.std(ddof=1) / np.sqrt(len(x))), "median": float(np.median(x)),
            "p10": float(np.quantile(x, 0.1)), "p90": float(np.quantile(x, 0.9))}


def draws(name: str, s: Scenario, seed: int, size: Size, keys: tuple[int, ...] = DRAW_KEYS) -> dict:
    """Experiment A2: one world, its reservation redrawn under other keys. A real analysis has one
    key, and the clustered SE holds which ids it reserved fixed. This shows how far that choice
    moves the slope, and whether the mean over keys lands where rho_range says."""
    w = world(s, seed, size)
    split, _ = split_at(w, RESERVE_SHARE)
    c = primary_fold(w, designs(split, CODES)["primary"])
    got = {fam: {"lambda": [], "se": [], "oracle": []} for fam in FAMILIES}
    for key in keys:
        split, _ = split_at(w, RESERVE_SHARE, key)
        plo = designs(split, CODES)["leave_players_out"]
        k = split.reserved[c.test]
        for fam, pairs in FAMILIES.items():
            qm = sigmoid(forecast(fit(w.games.champ[plo.train], w.games.y[plo.train], pairs), c.games.champ))
            q = sigmoid(c.z[fam])
            lam = slope(log_loss(qm, c.games.y) - log_loss(q, c.games.y), k)[1]
            got[fam]["lambda"].append(lam.value)
            got[fam]["se"].append(estimate(lam, c.cluster).se)
            got[fam]["oracle"].append(slope(expected_loss(qm, c.games.p) - expected_loss(q, c.games.p), k)[1].value)
    out = {"scenario": name, "seed": seed, "keys": len(keys), "families": {}}
    for fam, x in got.items():
        leak = c.truth[fam]["twin"]["value"]
        lam, se, oracle = (np.array(x[n]) for n in ("lambda", "se", "oracle"))
        out["families"][fam] = {"leak_twin": leak, "rho": spread_of(10 * lam / leak), "rho_oracle": spread_of(10 * oracle / leak),
                                "lambda_sd_across_keys": float(lam.std(ddof=1)), "lambda_se_mean": float(se.mean()),
                                "oracle_sd_across_keys": float(oracle.std(ddof=1))}
    return out


def safeguards(s: Scenario, seed: int, size: Size) -> dict:
    """Experiment C: test-label invariance and the permutation test, each with a planted leak."""
    w = world(s, seed, size)
    g = w.games
    split, _ = split_at(w, RESERVE_SHARE)
    d = designs(split, CODES)
    test = split.fold == TEST
    relabel = relabelled(g.y, test, split.rowid, RELABEL_KEY)

    def side_from_all_games(m: Fit, y: np.ndarray) -> Fit:
        return m._replace(side=float(np.log(y.mean() / (1 - y.mean()))))

    invariance = []
    for name in ("primary", "leave_players_out"):
        tr = d[name].train
        for planted in (False, True):
            def fitted(y):
                m = fit(g.champ[tr], y[tr], pairs=True)
                return forecast(side_from_all_games(m, y) if planted else m, g.champ)
            before, after = fitted(g.y), fitted(relabel)
            invariance.append({"design": name, "planted_leak": planted, "identical": bool(np.array_equal(before, after)),
                               "games_changed": int((before != after).sum()), "max_abs_change": float(np.abs(before - after).max())})
    yp = permuted(g.y, split.platform, split.rowid, PERMUTE_KEY)
    tr, te = d["primary"].train, d["primary"].test
    permutation = []
    for fam, pairs in FAMILIES.items():
        for labels, y in (("permuted", yp), ("real", g.y)):
            m = fit(g.champ[tr], y[tr], pairs)
            for scored, mask in (("test", te), ("train (planted bug)", tr)):
                if labels == "real" and mask is tr:
                    continue
                e = estimate(gain(sigmoid(forecast(m, g.champ[mask])), sigmoid(m.side), y[mask]), g.player[mask])
                upper = e.interval()[1]
                permutation.append({"family": fam, "labels": labels, "scored_on": scored, "games": int(mask.sum()),
                                    "delta": summary(e), "upper": upper, "passes": upper < EPSILON / 10})
    checks = [
        ("test-label invariance holds for every clean fit", all(r["identical"] for r in invariance if not r["planted_leak"])),
        ("the planted leak (side rate over all games) changes every planted fit", all(not r["identical"] for r in invariance if r["planted_leak"])),
        ("the permutation test passes on the test fold", all(r["passes"] for r in permutation if r["labels"] == "permuted" and r["scored_on"] == "test")),
        ("the planted bug (scoring training games) fails the permutation test", all(not r["passes"] for r in permutation if r["scored_on"] != "test")),
    ]
    return {"scenario": "moderate", "seed": seed, "games": size.games, "epsilon": EPSILON, "bound": EPSILON / 10,
            "invariance": invariance, "permutation": permutation,
            "hard": [{"check": c, "ok": ok} for c, ok in checks]}


def pooled_ratio(num: list[float], den: list[float]) -> dict:
    """10 mean(num) / mean(den) over seeds, with its delta-method SE across seeds."""
    a, b = np.array(num, dtype=np.float64), np.array(den, dtype=np.float64)
    r = 10 * a.mean() / b.mean() if b.mean() else float("nan")
    if len(a) < 2 or not np.isfinite(r):
        return {"value": r, "se": float("nan")}
    c = np.cov(a, b)
    var = r**2 * (c[0, 0] / a.mean()**2 + c[1, 1] / b.mean()**2 - 2 * c[0, 1] / (a.mean() * b.mean())) / len(a)
    return {"value": float(r), "se": float(np.sqrt(max(var, 0.0)))}


def aggregate(results: list[dict]) -> dict:
    """Per scenario and share, over seeds: means, spreads, pooled ratios and how often each check holds."""
    out = {}
    for name in SCENARIOS:
        for share in SHARES:
            rows = [r for r in results if r["scenario"] == name and str(share) in r["shares"]]
            if not rows:
                continue
            ov = [r["shares"][str(share)] for r in rows]
            n = len(rows)

            def spread(values) -> dict:
                v = np.array(list(values), dtype=np.float64)
                sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
                return {"mean": float(v.mean()), "sd": sd, "se_of_mean": sd / np.sqrt(len(v))}

            def hits(flags) -> str:
                flags = [bool(x) for x in flags]
                return f"{sum(flags)}/{len(flags)}"

            fams = {}
            for fam in FAMILIES:
                f = [o["families"][fam] for o in ov]
                truth = {t: spread(r["truth"][fam][t]["value"] for r in rows) for t in TRUTHS}
                lam, lam_o = spread(x["lambda"]["value"] for x in f), spread(x["lambda_oracle"]["value"] for x in f)
                fams[fam] = {
                    "lambda": lam, "lambda_se": spread(x["lambda"]["se"] for x in f), "lambda_oracle": lam_o,
                    "inflation": spread(x["lambda"]["inflation"] for x in f),
                    "significant": hits(x["lambda"]["low"] > 0 for x in f),
                    "linear": hits(x["linear"] for x in f), "linear_oracle": hits(x["linear_oracle"] for x in f),
                    "truth": truth,
                    "rho_pooled": {t: pooled_ratio([x["lambda"]["value"] for x in f], [r["truth"][fam][t]["value"] for r in rows])
                                   for t in TRUTHS},
                    "rho_pooled_oracle": {t: pooled_ratio([x["lambda_oracle"]["value"] for x in f],
                                                          [r["truth"][fam][t]["value"] for r in rows]) for t in TRUTHS},
                    "se_check": {"mean_z2": float(np.mean([((x["lambda"]["value"] - x["lambda_oracle"]["value"]) / x["lambda"]["se"])**2 for x in f])),
                                 "covered": hits(abs(x["lambda"]["value"] - x["lambda_oracle"]["value"]) < 1.96 * x["lambda"]["se"] for x in f)},
                    "in_point": {t: hits(x["leak"][t]["in_point"] for x in f) for t in TRUTHS},
                    "in_widened": {t: hits(x["leak"][t]["in_widened"] for x in f) for t in TRUTHS}}
            pr = [o["pair"] for o in ov]
            pair = {
                "gain": spread(x["gain"]["value"] for x in pr),
                **{key: spread(x[key]["value"] for x in pr) for key in ("leak_low", "leak_high", "r_low", "r_high")},
                "leak_widened": [float(np.mean([x["leak_widened"][i] for x in pr])) for i in (0, 1)],
                "r_widened": [float(np.mean([x["r_widened"][i] for x in pr])) for i in (0, 1)],
                "truth_leak": {t: spread(r["truth"]["pair"][t]["leak"] for r in rows) for t in TRUTHS},
                "truth_r": {t: spread(r["truth"]["pair"][t]["r"] for r in rows) for t in TRUTHS},
                "ordered": hits(x["ordered"] for x in pr),
                **{key: {t: hits(x[key][t] for x in pr) for t in TRUTHS}
                   for key in ("leak_in_point", "leak_in_widened", "r_in_point", "r_in_widened")}}
            entry = {"seeds": n, "families": fams, "pair": pair, "terms": {}}
            for cls in CLASSES:
                t = [o["terms"][cls] for o in ov if o["terms"][cls]["estimable"]]
                if not t:
                    continue
                se = np.array([x["r"]["se"] for x in t])
                leak_se = np.array([x["leak"]["se"] for x in t])
                entry["terms"][cls] = {
                    "seeds": len(t), "both_reserved_terms": spread(x["both_reserved_terms"] for x in t),
                    "leak": spread(x["leak"]["value"] for x in t), "leak_se_pooled": float(np.sqrt((leak_se**2).sum()) / len(t)),
                    "leak_oracle": spread(x["leak_oracle"]["value"] for x in t),
                    "truth_leak_twin": spread(x["truth"]["leak_twin"] for x in t),
                    "contribution": spread(x["sum_contribution"]["value"] for x in t),
                    "r": spread(x["r"]["value"] for x in t), "r_se_pooled": float(np.sqrt((se**2).sum()) / len(t)),
                    "truth_r": {k: spread(x["truth"]["r"][k] for x in t) for k in TRUTHS},
                    "in_point": {k: hits(x["in_point"][k] for x in t) for k in TRUTHS},
                    "in_widened": {k: hits(x["in_widened"][k] for x in t) for k in TRUTHS}}
            out[f"{name} f={share}"] = entry
    return out


def run(size: Size, label: str) -> dict:
    t0 = time.time()
    results = []
    for name, s in SCENARIOS.items():
        for seed in range(size.seeds):
            results.append(study(name, s, seed, size, SHARES if name in SWEEP else (RESERVE_SHARE,), with_leverage=seed == 0))
            print(f"  {name} seed {seed}: {results[-1]['seconds']} s, peak {peak_memory_mb()}", flush=True)
    redrawn = [draws(name, SCENARIOS[name], 0, size) for name in DRAW_SCENARIOS]
    print(f"  reservation draws done, peak {peak_memory_mb()}", flush=True)
    guards = safeguards(SCENARIOS["moderate"], 0, size)
    files = ("scripts/q1_3/synthetic.py", "src/splits.py", "src/evaluation.py")
    return {"label": label, "size": size._asdict(), "scenarios": {k: v._asdict() for k, v in SCENARIOS.items()},
            "constants": {"champions_per_role": CHAMPIONS, "side": SIDE, "strength_sd": STRENGTH_SD, "lane_sd": LANE_SD,
                          "ally_sd": ALLY_SD, "zipf": ZIPF, "main_share": MAIN_SHARE, "n0_strength": N0_STRENGTH,
                          "n0_pair": N0_PAIR, "shares": SHARES, "sweep": SWEEP},
            "worlds": results, "summary": aggregate(results), "draws": redrawn, "safeguards": guards, "hard": guards["hard"],
            "run": {"seconds": round(time.time() - t0, 1), "memory": peak_memory_mb(),
                    "environment": {"python": sys.version.split()[0], "numpy": np.__version__},
                    "code": {**code_version(), "files": {f: sha256(REPO / f) for f in files}}}}


def e3(x: float, digits: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 1e3:.{digits}f}"


def num(x: float, digits: int = 3) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def pm(x: dict, scale=e3) -> str:
    """mean (SD over seeds)"""
    return f"{scale(x['mean'])} ({scale(x['sd'])})"


def oracle(fam: dict) -> str:
    x = fam["rho_pooled_oracle"]["twin"]
    return f"{num(x['value'], 2)} ± {num(x['se'], 2)}"


def rho(fam: dict) -> str:
    """Pooled rho_true from the measured slope, then from the oracle slope, each ± its SE across seeds."""
    x = fam["rho_pooled"]["twin"]
    return f"{num(x['value'], 2)} ± {num(x['se'], 2)} / {oracle(fam)}"


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def render(r: dict) -> str:
    run_, size, guards, sm = r["run"], r["size"], r["safeguards"], r["summary"]
    dirty = " with uncommitted changes" if run_["code"]["git_dirty"] else ""
    lo, hi = rho_range(RESERVE_SHARE)
    at = f"f={RESERVE_SHARE}"
    lines = [
        "# Q1.3 synthetic validation of the leave-players-out readout",
        "",
        f"Generated by `python -m scripts.q1_3.synthetic{' --fast' if r['label'] == 'fast' else ''}` at git "
        f"`{(run_['code']['git_head'] or '?')[:10]}`{dirty}, in {run_['seconds']} s, peak memory {run_['memory']}. "
        f"Python {run_['environment']['python']}, numpy {run_['environment']['numpy']}.",
        "",
        "Every number describes toy worlds built by this script, not the real data. Leaks, slopes and gains are in "
        "nats × 10⁻³. Cells written `a (b)` give the mean over seeds and, in brackets, the SD across seeds.",
        "",
        "## Hard checks (experiment C)",
        "",
        table(["Check", "OK"], [[h["check"], "yes" if h["ok"] else "NO"] for h in r["hard"]]),
        "",
        "## Worlds",
        "",
        f"{size['games']:,} games per world, folds by `src.splits.folds` (70/10/20), {size['fresh']:,} games of a second world of new "
        f"players, {size['players']:,} player ids per role, {size['seeds']} seeds per scenario, {CHAMPIONS} champions per role, "
        f"pools of 1 to {POOL} champions with the main played {MAIN_SHARE[0]:.0%} to {MAIN_SHARE[1]:.0%} of the time. "
        f"Champion strength SD {STRENGTH_SD}, lane interaction SD {LANE_SD} (antisymmetric), ally interaction SD {ALLY_SD}, side {SIDE}. "
        f"Toy models: shrinkage pseudo-counts {N0_STRENGTH:.0f} (strength) and {N0_PAIR:.0f} (pairs).",
        "",
        table(["Scenario", "τ, edge SD", "Matchup edge SD", "One-trick share", "Activity log-SD", "Activity cap", "Duo share of ADCs", "Duo synergy SD"],
              [[k, v["tau"], v["matchup_sd"], v["one_trick"], v["activity_sd"], f"{v['activity_cap']:.0f}× median", v["duo_share"], v["duo_sd"]]
               for k, v in r["scenarios"].items()]),
        "",
        "**Leverage.** A test player's id's share of the training games in its cell, seed 0 of each scenario, against the real data's "
        "per-patch mean (Q1.3 §2.3). These worlds carry 10 to 20 times the real leverage, because at real leverage no leak would be "
        "measurable in a world this small.",
        "",
        table(["Scenario", "Strength mean", "× real", "Strength p99", "Lane mean", "× real", "Lane p99", "Ally mean", "× real", "Ally p99"],
              [[w["scenario"]] + [x for cell in ("strength", "lane", "ally") for x in (
                  f"{w['leverage'][cell]['mean']:.2e}", f"{w['leverage'][cell]['ratio_to_real']:.0f}", f"{w['leverage'][cell]['p99']:.2e}")]
               for w in r["worlds"] if w["leverage"]]),
        "",
        "## The true leak",
        "",
        "Three definitions, all from expected losses under the true p (script docstring). `twin` is the systematic leak: M against a "
        "twin fitted to the same drafts with outcomes from p_new, read on the test fold through (p − p_new). `same` and `fresh` are "
        "Δ_seen − Δ_new with Δ_new on the same drafts under p_new, or on a second world. Both add a chance term with mean zero over "
        "worlds: a finite world's players have a nonzero mean edge on each champion, which shifts the baseline's loss too. `fresh` also "
        "adds the second world's champion mix and its sampling noise. `iid SE` is the per-world standard error of the truth itself.",
        "",
        table(["Scenario", "L_S twin", "L_S same", "L_S fresh", "L_SP twin", "L_SP same", "L_SP fresh", "L_pair twin", "L_pair same",
               "L_pair fresh", "G_pair seen", "iid SE of L_S: twin / same / fresh"],
              [[name] + [pm(sm[f"{name} {at}"]["families"][fam]["truth"][t]) for fam in FAMILIES for t in TRUTHS]
               + [pm(sm[f"{name} {at}"]["pair"]["truth_leak"][t]) for t in TRUTHS] + [pm(sm[f"{name} {at}"]["pair"]["gain"])]
               + [" / ".join(e3(np.mean([w["truth"]["S"][t]["se"] for w in r["worlds"] if w["scenario"] == name])) for t in TRUTHS)]
               for name in SCENARIOS]),
        "",
        "## A. Game-level readout",
        "",
        f"At f = {RESERVE_SHARE:.0%}, ρ in [{lo:.3f}, {hi:.3f}]. λ is the measured slope with its player-clustered SE. λ* is the same "
        "slope from expected losses under the true p, an oracle without test-outcome noise. Pooled ρ_true = 10 × mean λ / mean L_twin "
        "over seeds, ± its delta-method SE across seeds; the brief's range assumes ρ lies in the interval above. 'Widened' extends a "
        "bracket by the 95% intervals of its ends.",
        "",
        table(["Scenario", "λ_S", "SE", "λ_SP", "SE", "Inflation SP", "ρ_true S: λ / λ*", "ρ_true SP: λ / λ*", "L_pair twin", "Mean bracket",
               "R twin", "Mean [R_low, R_high]", "λ_S, λ_SP > 0", "L_S in widened", "L_SP in widened", "L_pair in point / widened",
               "R in point / widened", "Linear SP: λ / λ*"],
              [[name, pm(a["families"]["S"]["lambda"]), e3(a["families"]["S"]["lambda_se"]["mean"]),
                pm(a["families"]["SP"]["lambda"]), e3(a["families"]["SP"]["lambda_se"]["mean"]), num(a["families"]["SP"]["inflation"]["mean"], 2),
                rho(a["families"]["S"]), rho(a["families"]["SP"]),
                pm(a["pair"]["truth_leak"]["twin"]), f"[{e3(a['pair']['leak_low']['mean'])}, {e3(a['pair']['leak_high']['mean'])}]",
                pm(a["pair"]["truth_r"]["twin"], num), f"[{num(a['pair']['r_low']['mean'])}, {num(a['pair']['r_high']['mean'])}]",
                f"{a['families']['S']['significant']}, {a['families']['SP']['significant']}",
                a["families"]["S"]["in_widened"]["twin"], a["families"]["SP"]["in_widened"]["twin"],
                f"{a['pair']['leak_in_point']['twin']} / {a['pair']['leak_in_widened']['twin']}",
                f"{a['pair']['r_in_point']['twin']} / {a['pair']['r_in_widened']['twin']}",
                f"{a['families']['SP']['linear']} / {a['families']['SP']['linear_oracle']}"]
               for name in SCENARIOS if (a := sm[f"{name} {at}"])]),
        "",
        "**The clustered SE of λ.** Given the fitted models and the reserved ids, the expected slope over test outcomes is λ*, so "
        "(λ − λ*) / SE should be standard normal if the SE is right. It covers test-outcome noise only: which ids were reserved, and "
        "the training noise of M and M−, stay outside it, as do the world-level terms between L_twin and λ*.",
        "",
        table(["Scenario", "f", "S: mean z²", "S: share within 1.96 SE", "SP: mean z²", "SP: share within 1.96 SE", "Bracket ends ordered"],
              [[key.split(" f=")[0], key.split(" f=")[1], num(a["families"]["S"]["se_check"]["mean_z2"], 2), a["families"]["S"]["se_check"]["covered"],
                num(a["families"]["SP"]["se_check"]["mean_z2"], 2), a["families"]["SP"]["se_check"]["covered"], a["pair"]["ordered"]]
               for key, a in sm.items()]),
        "",
        "Hit rates against the other two truths:",
        "",
        table(["Scenario", "Truth", "L_S in widened", "L_SP in widened", "L_pair in point", "L_pair in widened", "R in point", "R in widened"],
              [[name, t, a["families"]["S"]["in_widened"][t], a["families"]["SP"]["in_widened"][t], a["pair"]["leak_in_point"][t],
                a["pair"]["leak_in_widened"][t], a["pair"]["r_in_point"][t], a["pair"]["r_in_widened"][t]]
               for name in SCENARIOS for t in ("same", "fresh") if (a := sm[f"{name} {at}"])]),
        "",
    ]
    for name in SCENARIOS:
        ws = [w for w in r["worlds"] if w["scenario"] == name]
        rows = []
        for w in ws:
            o, t = w["shares"][str(RESERVE_SHARE)], w["truth"]
            fam, pr = o["families"], o["pair"]
            rows.append([w["seed"],
                         f"{e3(fam['S']['lambda']['value'], 4)} ± {e3(fam['S']['lambda']['se'], 4)}",
                         f"{e3(fam['SP']['lambda']['value'], 4)} ± {e3(fam['SP']['lambda']['se'], 4)}",
                         f"{e3(fam['S']['lambda_oracle']['value'], 4)} / {e3(fam['SP']['lambda_oracle']['value'], 4)}",
                         f"{e3(t['S']['twin']['value'])} / {e3(t['SP']['twin']['value'])}",
                         f"{num(fam['S']['leak']['twin']['rho_true'], 2)} / {num(fam['SP']['leak']['twin']['rho_true'], 2)}",
                         f"{num(fam['S']['rho_true_oracle']['twin'], 2)} / {num(fam['SP']['rho_true_oracle']['twin'], 2)}",
                         f"{e3(t['pair']['twin']['leak'])} ({e3(t['pair']['same']['leak'])}, {e3(t['pair']['fresh']['leak'])})",
                         f"[{e3(pr['leak_low']['value'])}, {e3(pr['leak_high']['value'])}]",
                         f"[{e3(pr['leak_widened'][0])}, {e3(pr['leak_widened'][1])}]",
                         f"{num(t['pair']['twin']['r'])} ({num(t['pair']['fresh']['r'])})",
                         f"[{num(pr['r_low']['value'])}, {num(pr['r_high']['value'])}]",
                         f"[{num(pr['r_widened'][0])}, {num(pr['r_widened'][1])}]",
                         f"{'yes' if fam['SP']['linear'] else 'no'} / {'yes' if fam['SP']['linear_oracle'] else 'no'}"])
        lines += [f"### {name}, per seed", "",
                  table(["Seed", "λ_S ± SE", "λ_SP ± SE", "λ* S / SP", "L_twin S / SP", "ρ_true S / SP", "ρ*_true S / SP",
                         "L_pair: twin (same, fresh)", "Bracket", "Widened", "R: twin (fresh)", "[R_low, R_high]", "Widened", "Linear SP: λ / λ*"], rows),
                  ""]
        by = [w["shares"][str(RESERVE_SHARE)]["families"]["SP"] for w in ws]
        k_rows = []
        for i, (label, _, _) in enumerate(K_BINS):
            got = [b for b in by if b["by_k"][i]["games"]]
            if not got:
                continue
            k_rows.append([label, int(np.mean([b["by_k"][i]["games"] for b in got])),
                           e3(np.mean([b["by_k"][i]["mean_d"]["value"] for b in got])), e3(np.mean([b["by_k"][i]["mean_d"]["se"] for b in got])),
                           num(np.mean([b["by_k"][i]["z"] for b in got]), 2),
                           e3(np.mean([b["by_k_oracle"][i]["mean_d"]["value"] for b in got])), num(np.mean([b["by_k_oracle"][i]["z"] for b in got]), 2)])
        lines += [f"Mean d by k for SP, averaged over seeds (departure z from each seed's fitted line, averaged):", "",
                  table(["k", "Games per seed", "Mean d", "Mean SE", "Mean z", "Oracle mean d", "Oracle mean z"], k_rows), ""]

    draw_rows = [[d["scenario"], d["seed"], fam, d["keys"], e3(x["leak_twin"]),
                  f"{num(x['rho_oracle']['mean'], 2)} ± {num(x['rho_oracle']['se_of_mean'], 2)}", num(x["rho_oracle"]["median"], 2),
                  f"{num(x['rho_oracle']['p10'], 2)} to {num(x['rho_oracle']['p90'], 2)}",
                  f"{num(x['rho']['mean'], 2)} ± {num(x['rho']['se_of_mean'], 2)}", f"{num(x['rho']['p10'], 2)} to {num(x['rho']['p90'], 2)}",
                  e3(x["oracle_sd_across_keys"], 4), e3(x["lambda_sd_across_keys"], 4), e3(x["lambda_se_mean"], 4)]
                 for d in r["draws"] for fam, x in d["families"].items()]
    lines += ["### A2. The same world under other reservation keys", "",
              f"At f = {RESERVE_SHARE:.0%}, ρ in [{lo:.3f}, {hi:.3f}]. One world per scenario, its reservation redrawn with {len(DRAW_KEYS)} other keys; "
              "M, the test fold and its outcomes stay fixed. ρ = 10 λ / L_twin for each key. A real analysis sees one key, and its "
              "clustered SE holds the reserved ids fixed.", "",
              table(["Scenario", "Seed", "Family", "Keys", "L_twin", "ρ*: mean ± SE", "ρ*: median", "ρ*: p10 to p90", "ρ: mean ± SE",
                     "ρ: p10 to p90", "SD of λ* across keys", "SD of λ across keys", "Mean clustered SE of λ"], draw_rows), ""]

    sweep_rows = []
    for name in SWEEP:
        for share in SHARES:
            a = sm.get(f"{name} f={share}")
            if not a:
                continue
            ws = [w for w in r["worlds"] if w["scenario"] == name]
            sweep_rows.append([name, f"{share:.0%}", f"{rho_range(share)[0]:.3f} to {rho_range(share)[1]:.3f}",
                               num(np.mean([w["shares"][str(share)]["m_minus_share"] for w in ws])),
                               num(np.mean([w["shares"][str(share)]["var_k"] for w in ws])),
                               f"{e3(a['families']['S']['lambda']['mean'], 4)} ± {e3(a['families']['S']['lambda_se']['mean'], 4)}",
                               f"{e3(a['families']['SP']['lambda']['mean'], 4)} ± {e3(a['families']['SP']['lambda_se']['mean'], 4)}",
                               f"{oracle(a['families']['S'])} / {oracle(a['families']['SP'])}",
                               pm(a["pair"]["truth_leak"]["twin"]), f"[{e3(a['pair']['leak_low']['mean'])}, {e3(a['pair']['leak_high']['mean'])}]",
                               f"{a['families']['S']['in_widened']['twin']} / {a['families']['SP']['in_widened']['twin']}",
                               f"{a['pair']['leak_in_point']['twin']} / {a['pair']['leak_in_widened']['twin']}",
                               f"{a['pair']['r_in_point']['twin']} / {a['pair']['r_in_widened']['twin']}"])
    lines += ["### Reserved share sweep", "",
              "λ ± its mean clustered SE. ρ*_true pooled from the oracle slope. 'matchups' is 'moderate' plus matchup edges, so it carries "
              "the same strength leak and adds a lane leak the pair bracket can be tested on.", "",
              table(["Scenario", "f", "ρ range", "M−'s share of train", "Var(k)", "λ_S", "λ_SP", "ρ*_true S / SP", "L_pair twin",
                     "Mean bracket", "L_S / L_SP in widened", "L_pair in point / widened", "R in point / widened"], sweep_rows), ""]

    term_rows = []
    for key, a in sm.items():
        for cls, x in a["terms"].items():
            term_rows.append([key, cls, int(x["both_reserved_terms"]["mean"]), f"{e3(x['leak']['mean'])} ± {e3(x['leak_se_pooled'])}",
                              e3(x["leak_oracle"]["mean"]), e3(x["truth_leak_twin"]["mean"]), e3(x["contribution"]["mean"]),
                              f"{num(x['r']['mean'])} ± {num(x['r_se_pooled'])}", num(x["r_se_pooled"] * np.sqrt(x["seeds"])),
                              num(x["truth_r"]["twin"]["mean"]), num(x["truth_r"]["fresh"]["mean"]),
                              x["in_point"]["twin"], x["in_widened"]["twin"]])
    lines += ["## B. Term-level readout", "",
              "leak_class sums, over the class's positions, the mean Δc_t over terms with both players reserved minus the mean over terms "
              "with neither. R_class = 1 − leak_class / Σ mean c_t(M), bracketed by dividing the leak by ρ. Pooled over seeds: the mean, "
              "± the SE of the mean from the per-seed clustered SEs. 'One world' is the SE of a single world. The oracle uses expected Δc_t "
              "under the true p.", "",
              table(["Scenario", "Class", "Both-reserved terms per seed", "leak_class", "Oracle leak", "True leak (twin)", "Σ mean c_t(M)",
                     "R_class", "SE, one world", "R_true twin", "R_true fresh", "Twin in point", "Twin in widened"], term_rows), ""]

    lines += ["## C. Leakage safeguards", "",
              f"One {guards['scenario']} world of {guards['games']:,} games, seed {guards['seed']}.", "",
              "**Test-label invariance.** Every test-fold outcome replaced by `relabelled`, the pair model refitted on the design's training "
              "games, predictions on all games compared bit for bit. The planted leak takes the side rate from all games, test fold included.", "",
              table(["Design", "Planted leak", "Bit-identical", "Games changed", "Largest change in log-odds"],
                    [[x["design"], "yes" if x["planted_leak"] else "no", "yes" if x["identical"] else "NO", f"{x['games_changed']:,}",
                      f"{x['max_abs_change']:.3g}"] for x in guards["invariance"]]),
              "",
              f"**Permutation test.** Outcomes shuffled within server over all games by `permuted`, fitted on the train fold, Δ against the "
              f"side baseline with its clustered SE. Passes if the 95% upper bound is below ε / 10 = {e3(guards['bound'])}. The planted bug "
              "scores the training games. 'real' rows fit and score the unshuffled outcomes, for scale.", "",
              table(["Family", "Labels", "Scored on", "Games", "Δ ± SE", "95% upper", "Passes"],
                    [[x["family"], x["labels"], x["scored_on"], f"{x['games']:,}", f"{e3(x['delta']['value'])} ± {e3(x['delta']['se'])}",
                      e3(x["upper"]), "yes" if x["passes"] else "no"] for x in guards["permutation"]]),
              ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="small worlds and one seed, to check the script runs")
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_3"))
    ap.add_argument("--seeds", type=int, help="world seeds per scenario, overriding the size's default")
    args = ap.parse_args()
    size = FAST if args.fast else FULL
    r = run(size._replace(seeds=args.seeds) if args.seeds else size, "fast" if args.fast else "full")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "synthetic.json").write_text(json.dumps(r, indent=1, default=lambda o: o.item()), encoding="utf-8")
    (args.out / "synthetic.md").write_text(render(r), encoding="utf-8")
    failed = [h["check"] for h in r["hard"] if not h["ok"]]
    print(f"wrote {args.out / 'synthetic.md'} in {r['run']['seconds']} s; hard checks failed: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
