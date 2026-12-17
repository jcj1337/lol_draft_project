"""Check the player-clustered variance of src/evaluation.py on synthetic games (stage 1.3, decision 5).

    python -m scripts.q1_3.variance_check            # outputs/q1_3/variance_check.json and .md
    python -m scripts.q1_3.variance_check --fast     # a reduced run, a few seconds

A world is a fixed set of games, each with ten distinct player ids drawn from a pool whose activity
is heavy-tailed, so some ids hold hundreds of games. Slots 0 to 4 are blue and 5 to 9 red. Every
replicate redraws what the players bring, a binary marker m and a skill effect alpha ~ N(0, tau^2)
per id, then each outcome from

    logit P(blue wins) = BETA D + (sum of blue alpha) - (sum of red alpha),    D = m_blue - m_red,

where m_blue counts blue's marked players. The statistic of a game is x = (2y - 1) D, which behaves
like a fixed forecast's gain. A marked id adds 1 to E[D^2], and so raises E[x], in every game it
plays, and its skill effect moves x the same way in all of them, so games that share an id are
positively correlated. Redrawing the markers with the effects keeps every game's
own distribution that of an independent game, so the truth is a population value: the statistic
over a separate Monte Carlo of independent games, each with ten fresh players, scored by its
expected value given its draft and effects. Scenarios:

    a  no player effects: markers are drawn per appearance and tau = 0, so games are independent
    b  player effects: markers are per id and tau > 0
    c  as b, with duos: pairs of ids that always share a team, so pairs of games share two ids
    d  as b, for the ratio mean(x) / mean(D^2), through evaluation.ratio
    e  as b, for the least-squares slope of x on K = m_blue + m_red, through evaluation.slope

Each scenario reports the coverage of nominal 95% intervals from the clustered and the
independent-games standard errors, the mean estimated variance against the variance of the
estimates across replicates, and the mean variance inflation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scripts.p0.audit import table
from scripts.p0.build import REPO, code_version, peak_memory_mb, sha256
from src import evaluation
from src.evaluation import SLOTS, Z95

SIDE = np.repeat([1.0, -1.0], SLOTS // 2)
BETA = 0.6
MARKER_SHARE = 0.25
TAU = 0.4
ACTIVITY_SIGMA = 1.2
DUO_TEAM_SHARE = 0.3
DUO_PAIRS_PER_ID = 0.1
TRUTH_CHUNK = 250_000
TRUTH_BATCHES = 20
NOMINAL = 0.95


class Config(NamedTuple):
    """other_worlds reruns scenario b on that many further worlds, with half the replicates each, to
    show how much coverage depends on the one world drawn."""
    games: int
    players: int
    replicates: int
    truth_games: int
    other_worlds: int
    seed: int = 20261216


FULL = Config(games=20_000, players=20_000, replicates=4_000, truth_games=20_000_000, other_worlds=5)
FAST = Config(games=4_000, players=4_000, replicates=400, truth_games=1_000_000, other_worlds=0)


class Scenario(NamedTuple):
    name: str
    title: str
    statistic: str
    tau: float
    per_id: bool
    duos: bool


SCENARIOS = (
    Scenario("a", "no player effects", "mean", 0.0, False, False),
    Scenario("b", "player effects", "mean", TAU, True, False),
    Scenario("c", "player effects and duos", "mean", TAU, True, True),
    Scenario("d", "ratio", "ratio", TAU, True, False),
    Scenario("e", "regression slope", "slope", TAU, True, False),
)


class World(NamedTuple):
    player: np.ndarray
    ids: int
    duo_pairs: int


def distinct_rows(rng: np.random.Generator, p: np.ndarray, rows: int, k: int) -> np.ndarray:
    """rows draws of k distinct indices, each row with probability proportional to the product of p."""
    out = np.empty((rows, k), dtype=np.int64)
    todo = np.arange(rows)
    while len(todo):
        draw = rng.choice(len(p), size=(len(todo), k), p=p)
        s = np.sort(draw, axis=1)
        ok = (s[:, 1:] != s[:, :-1]).all(axis=1)
        out[todo[ok]] = draw[ok]
        todo = todo[~ok]
    return out


def world(games: int, players: int, duos: bool, rng: np.random.Generator) -> World:
    activity = rng.lognormal(0.0, ACTIVITY_SIGMA, players)
    player = distinct_rows(rng, activity / activity.sum(), games, SLOTS)
    if not duos:
        return World(player, players, 0)
    pairs = int(players * DUO_PAIRS_PER_ID)
    activity = rng.lognormal(0.0, ACTIVITY_SIGMA, pairs)
    pair = distinct_rows(rng, activity / activity.sum(), games, 2)
    for side in range(2):
        rows = rng.random(games) < DUO_TEAM_SHARE
        first = side * SLOTS // 2
        player[rows, first] = players + 2 * pair[rows, side]
        player[rows, first + 1] = players + 2 * pair[rows, side] + 1
    return World(player, players + 2 * pairs, pairs)


def describe(w: World) -> dict:
    games = np.bincount(w.player.ravel(), minlength=w.ids).astype(np.float64)
    duo_games = games[w.ids - 2 * w.duo_pairs::2] if w.duo_pairs else np.zeros(0)
    return {"games": len(w.player), "ids": w.ids, "max_games_per_id": int(games.max()),
            "ids_with_100_games": int((games >= 100).sum()),
            "effective_ids": round(float((games ** 2).sum() ** 2 / (games ** 4).sum()), 1),
            "duo_pairs": w.duo_pairs, "game_pairs_sharing_a_duo": int((duo_games * (duo_games - 1) / 2).sum())}


def statistic(name: str, x: np.ndarray, d: np.ndarray, k: np.ndarray) -> evaluation.Stat:
    if name == "mean":
        return evaluation.mean(x)
    if name == "ratio":
        return evaluation.ratio(evaluation.mean(x), evaluation.mean(d * d))
    return evaluation.slope(x, k)[1]


def truth(tau: float, games: int, rng: np.random.Generator) -> dict[str, tuple[float, float]]:
    """Each statistic in a population of independent games, with its Monte Carlo SE by batch means.

    A game's x is replaced by its expectation given the draft and effects, D (2 sigma(eta) - 1),
    which has the same mean and less noise. The slope is Cov(x, K) / Var(K) and the ratio
    E[x] / E[D^2], the limits of the least-squares slope and of the ratio of means."""
    sums = []
    chunk = min(TRUTH_CHUNK, -(-games // TRUTH_BATCHES))
    for start in range(0, games, chunk):
        m = min(chunk, games - start)
        marker = rng.random((m, SLOTS)) < MARKER_SHARE
        d, k = marker @ SIDE, marker.sum(axis=1).astype(np.float64)
        eta = BETA * d + rng.normal(0.0, tau, (m, SLOTS)) @ SIDE
        t = d * (2 * evaluation.sigmoid(eta) - 1)
        sums.append([m, t.sum(), (d * d).sum(), (t * k).sum(), k.sum(), (k * k).sum()])
    sums = np.array(sums)

    def values(s: np.ndarray) -> dict[str, float]:
        n, t, dd, tk, k, kk = s
        return {"mean": t / n, "ratio": t / dd, "slope": (tk / n - t / n * k / n) / (kk / n - (k / n) ** 2)}

    batches = [values(b.sum(axis=0)) for b in np.array_split(sums, TRUTH_BATCHES)]
    return {name: (float(v), float(np.std([b[name] for b in batches], ddof=1) / np.sqrt(TRUTH_BATCHES)))
            for name, v in values(sums.sum(axis=0)).items()}


def scenario(s: Scenario, w: World, true: tuple[float, float], replicates: int, rng: np.random.Generator) -> dict:
    n = len(w.player)
    value, se, se_ind, inflation = (np.empty(replicates) for _ in range(4))
    for r in range(replicates):
        marker = (rng.random(w.ids) < MARKER_SHARE)[w.player] if s.per_id else rng.random(w.player.shape) < MARKER_SHARE
        d = marker @ SIDE
        eta = BETA * d + (rng.normal(0.0, s.tau, w.ids)[w.player] @ SIDE if s.tau else 0.0)
        y = rng.random(n) < evaluation.sigmoid(eta)
        e = evaluation.estimate(statistic(s.statistic, (2.0 * y - 1) * d, d, marker.sum(axis=1)), w.player)
        value[r], se[r], se_ind[r], inflation[r] = e.value, e.se, e.se_independent, e.inflation
    theta, theta_se = true
    empirical = float(value.var(ddof=1))

    def coverage(s_e: np.ndarray) -> dict:
        c = float(np.mean(np.abs(value - theta) <= Z95 * s_e))
        return {"coverage": round(c, 4), "coverage_se": round(math.sqrt(c * (1 - c) / replicates), 4),
                "mean_variance": float(np.mean(s_e ** 2)), "variance_ratio": round(float(np.mean(s_e ** 2)) / empirical, 3)}

    return {"name": s.name, "title": s.title, "statistic": s.statistic, "tau": s.tau, "markers": "per id" if s.per_id else "per appearance",
            "duos": s.duos, "replicates": replicates, "truth": theta, "truth_mc_se": theta_se,
            "truth_mc_se_in_sd": round(theta_se / math.sqrt(empirical), 4), "mean_estimate": float(value.mean()),
            "bias_in_sd": round(float(value.mean() - theta) / math.sqrt(empirical), 3), "empirical_variance": empirical,
            "design_effect": round(empirical / float(np.mean(se_ind ** 2)), 3), "mean_inflation": round(float(inflation.mean()), 3),
            "clustered": coverage(se), "independent": coverage(se_ind)}


def run(c: Config = FULL) -> dict:
    """The experiment, deterministic given c. Each world, truth and scenario has its own generator."""
    worlds = {duos: world(c.games, c.players, duos, np.random.default_rng([c.seed, 0, int(duos)])) for duos in (False, True)}
    taus = sorted({s.tau for s in SCENARIOS})
    truths = {tau: truth(tau, c.truth_games, np.random.default_rng([c.seed, 1, i])) for i, tau in enumerate(taus)}
    b = SCENARIOS[1]
    other = []
    for i in range(c.other_worlds):
        w = world(c.games, c.players, False, np.random.default_rng([c.seed, 3, i]))
        other.append({"world": describe(w), **scenario(b, w, truths[b.tau][b.statistic], c.replicates // 2,
                                                         np.random.default_rng([c.seed, 4, i]))})
    return {
        "config": c._asdict(),
        "parameters": {"beta": BETA, "marker_share": MARKER_SHARE, "tau": TAU, "activity_sigma": ACTIVITY_SIGMA,
                       "duo_team_share": DUO_TEAM_SHARE, "duo_pairs_per_id": DUO_PAIRS_PER_ID, "nominal": NOMINAL},
        "worlds": {"solo": describe(worlds[False]), "duo": describe(worlds[True])},
        "scenarios": [scenario(s, worlds[s.duos], truths[s.tau][s.statistic], c.replicates, np.random.default_rng([c.seed, 2, i]))
                      for i, s in enumerate(SCENARIOS)],
        "other_worlds": other,
    }


def render(r: dict) -> str:
    c, p, rows = r["config"], r["parameters"], r["scenarios"]
    code = r["run"]["code"]
    dirty = " with uncommitted changes" if code["git_dirty"] else ""

    def cov(x: dict) -> str:
        return f"{x['coverage']:.3f} ± {x['coverage_se']:.3f}"

    lines = [
        "# Q1.3 variance check",
        "",
        f"Generated by `python -m scripts.q1_3.variance_check{' --fast' if r['fast'] else ''}` at git "
        f"`{(code['git_head'] or '?')[:10]}`{dirty}. Seed {c['seed']}. Synthetic data only: no array or database is read.",
        "",
        "It checks `evaluation.estimate()`, the multiway player-clustered variance of docs/research/Q1.3.md §9.2, on "
        "synthetic worlds where games share player ids. The script's docstring defines the model, the statistic and the "
        "scenarios. Each row is "
        f"{c['replicates']:,} replicates on one fixed world of {c['games']:,} games. The truth comes from "
        f"{c['truth_games']:,} independent games, never from the replicates scored.",
        "",
        f"Parameters: beta {p['beta']}, marker share {p['marker_share']}, tau {p['tau']}, activity log-SD {p['activity_sigma']}, "
        f"duo team share {p['duo_team_share']}.",
        "",
        "## Worlds",
        "",
        table(["World", "Games", "Ids", "Most games of one id", "Ids with 100+ games", "Effective ids", "Duo pairs",
               "Game pairs sharing a duo"],
              [[name, w["games"], w["ids"], w["max_games_per_id"], w["ids_with_100_games"], w["effective_ids"], w["duo_pairs"],
                w["game_pairs_sharing_a_duo"]] for name, w in r["worlds"].items()]),
        "",
        "Effective ids is (sum of n_p^2)^2 / sum of n_p^4 over ids with n_p games, the number of equal clusters with the same "
        "spread of cluster weights when a player's variance grows as n_p^2.",
        "",
        "## Coverage of nominal 95% intervals",
        "",
        table(["Scenario", "Statistic", "Design effect", "Mean inflation", "Clustered coverage", "Independent coverage",
               "Clustered variance / empirical", "Independent variance / empirical", "Bias (SD)", "Truth MC SE (SD)"],
              [[f"{x['name']}. {x['title']}", x["statistic"], f"{x['design_effect']:.2f}", f"{x['mean_inflation']:.2f}",
                cov(x["clustered"]), cov(x["independent"]), f"{x['clustered']['variance_ratio']:.3f}",
                f"{x['independent']['variance_ratio']:.3f}", f"{x['bias_in_sd']:+.3f}", f"{x['truth_mc_se_in_sd']:.3f}"]
               for x in rows]),
        "",
        "Coverage is the share of replicates whose interval, estimate ± 1.96 SE, holds the truth, ± its binomial SE. The design "
        "effect is the variance of the estimates across replicates over the mean independent-games variance. Mean inflation is "
        "the mean of `Estimate.inflation`, the unfloored clustered variance over the independent one. The variance ratios are "
        "the mean estimated variance over the variance of the estimates across replicates, so 1 is unbiased. Bias and the "
        "truth's Monte Carlo SE are in units of that spread.",
        "",
        "What each scenario should show if the estimator is right: in a, both intervals cover about 95%, the clustered one "
        "slightly more because it is floored at the independent one; in b, d and e, the clustered interval covers about 95% "
        "and the independent one less, by as much as the design effect implies; in c, the clustered interval covers at least "
        "95%, because a pair of games that shares a duo is counted once per shared id (Q1.3 §9.2).",
        "",
        *([f"## Scenario b on {len(r['other_worlds'])} other worlds",
           "",
           f"Each with {r['other_worlds'][0]['replicates']:,} replicates, a new world drawn the same way, and the same truth.",
           "",
           table(["World", "Most games of one id", "Effective ids", "Design effect", "Clustered coverage", "Independent coverage",
                  "Clustered variance / empirical"],
                 [[i + 1, x["world"]["max_games_per_id"], x["world"]["effective_ids"], f"{x['design_effect']:.2f}",
                   cov(x["clustered"]), cov(x["independent"]), f"{x['clustered']['variance_ratio']:.3f}"]
                  for i, x in enumerate(r["other_worlds"])]),
           "",
           f"Mean clustered coverage over these worlds: {np.mean([x['clustered']['coverage'] for x in r['other_worlds']]):.4f}.",
           ""] if r["other_worlds"] else []),
        "## Truths",
        "",
        table(["Scenario", "Truth", "Monte Carlo SE", "Mean estimate", "Empirical SD"],
              [[x["name"], f"{x['truth']:.6f}", f"{x['truth_mc_se']:.2e}", f"{x['mean_estimate']:.6f}",
                f"{math.sqrt(x['empirical_variance']):.2e}"] for x in rows]),
        "",
        f"The run took {r['run']['seconds']} s. Peak memory: {r['run']['memory']}. Python {r['run']['environment']['python']}, "
        f"numpy {r['run']['environment']['numpy']}.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="the reduced configuration the tests run")
    ap.add_argument("--out", type=Path, default=Path("outputs/q1_3"))
    args = ap.parse_args()
    t0 = time.time()
    r = run(FAST if args.fast else FULL)
    files = ("src/evaluation.py", "scripts/q1_3/variance_check.py")
    r["fast"] = args.fast
    r["run"] = {"seconds": round(time.time() - t0, 1), "memory": peak_memory_mb(),
                "environment": {"python": sys.version.split()[0], "numpy": np.__version__},
                "code": {**code_version(), "files": {f: sha256(REPO / f) for f in files}}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "variance_check.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    (args.out / "variance_check.md").write_text(render(r), encoding="utf-8")
    print(f"wrote {args.out / 'variance_check.md'}")


if __name__ == "__main__":
    main()
