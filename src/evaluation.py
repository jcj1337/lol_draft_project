"""Q1's evaluation protocol (stage 1.3): per-game losses, the estimates built from them, their
player-clustered intervals, calibration and spread, leakage checks and the test log.

Every Q1 estimate is a mean of per-game values over a fixed set of evaluation games, or a smooth
function of a few such means. A Stat carries the estimate and each game's influence value e_g on
it, so one variance formula gives every interval (docs/research/Q1.3.md §9.2):

    Var = (sum_p S_p^2 - 9 sum_g e_g^2) / n^2,    S_p = sum of e_g over the games of player id p.

Each game has ten distinct ids, so sum_p S_p^2 counts each game with itself ten times and every
pair of games once per id they share. Subtracting 9 sum_g e_g^2 leaves each game once. The formula
assumes that games sharing no id are independent. It is floored at the independent-games variance
sum_g e_g^2 / n^2, and the unfloored ratio of the two is reported as the variance inflation.

Influence values compose: a mean has e_g = x_g - mean, a sum of Stats adds them, and a ratio or a
regression slope follows the delta method. Combine Stats only when they are over the same games
in the same order.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import NamedTuple

import numpy as np

from src.splits import RESERVE_SHARE, unit

Z95 = NormalDist().inv_cdf(0.975)
EPSILON = 0.2e-3
SLOTS = 10
TAILS = (0.55, 0.60, 0.65, 0.70)
MIN_SERVER_GAMES = 1_000
LOG_FIELDS = ("plan_id", "config_sha256", "code", "manifests", "result")


class Stat(NamedTuple):
    """An estimate and its per-game influence values, float64 (n,), over the evaluation games."""
    value: float
    influence: np.ndarray


class Estimate(NamedTuple):
    """An estimate with its player-clustered standard error.

    se is the clustered standard error floored at se_independent. inflation is the unfloored ratio
    of the clustered variance to the independent-games variance.
    """
    value: float
    se: float
    se_independent: float
    inflation: float
    n: int

    def interval(self, z: float = Z95) -> tuple[float, float]:
        return self.value - z * self.se, self.value + z * self.se


def log_loss(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-game log loss in nats of forecasting blue's win at q. A forecast of exactly 0 or 1 that
    misses costs infinity: a model that emits one has a bug, and the loss shows it."""
    q = np.asarray(q, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return -np.where(np.asarray(y) == 1, np.log(q), np.log1p(-q))


def brier(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(q, dtype=np.float64) - y) ** 2


def term_contribution(logit: np.ndarray, term: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-game rise in log loss when one additive term is removed from a forecast's log-odds."""
    return log_loss(sigmoid(logit - term), y) - log_loss(sigmoid(logit), y)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def logit(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.log(q) - np.log1p(-q)


def mean(x: np.ndarray) -> Stat:
    x = np.asarray(x, dtype=np.float64)
    m = float(x.mean())
    return Stat(m, x - m)


def subset_mean(x: np.ndarray, mask: np.ndarray) -> Stat:
    """The mean of x over the games in mask, with influence values over all games, so it combines
    with other Stats on the same games. Games outside mask get influence 0."""
    return ratio(mean(np.where(mask, x, 0.0)), mean(mask))


def ratio(a: Stat, b: Stat) -> Stat:
    r = a.value / b.value
    return Stat(r, (a.influence - r * b.influence) / b.value)


def combine(*terms: tuple[float, Stat], constant: float = 0.0) -> Stat:
    """constant + sum of c * s over (c, s) in terms."""
    return Stat(constant + sum(c * s.value for c, s in terms), sum(c * s.influence for c, s in terms))


def slope(d: np.ndarray, k: np.ndarray) -> tuple[Stat, Stat]:
    """Least-squares intercept and slope of d on k, d = a + lambda k + noise (Q1.3 §4.2)."""
    d, k = np.asarray(d, dtype=np.float64), np.asarray(k, dtype=np.float64)
    kc = k - k.mean()
    skk = float(kc @ kc) / len(k)
    lam = float(kc @ (d - d.mean())) / len(k) / skk
    a = float(d.mean()) - lam * float(k.mean())
    e_lam = kc * (d - a - lam * k) / skk
    return Stat(a, d - a - lam * k - k.mean() * e_lam), Stat(lam, e_lam)


def estimate(s: Stat, player: np.ndarray) -> Estimate:
    """The clustered standard error of s. player (n, 10) holds the ids of the evaluation games."""
    e = s.influence
    n = len(e)
    if player.shape != (n, SLOTS):
        raise ValueError(f"player has shape {player.shape}, expected {(n, SLOTS)}")
    ss = float(e @ e)
    sums = np.zeros(int(player.max()) + 1)
    for j in range(SLOTS):
        sums += np.bincount(player[:, j], weights=e, minlength=len(sums))
    clustered = float(sums @ sums) - (SLOTS - 1) * ss
    return Estimate(float(s.value), float(np.sqrt(max(clustered, ss))) / n, float(np.sqrt(ss)) / n,
                    clustered / ss if ss > 0 else float("nan"), n)


def gain(q: np.ndarray, q_ref: np.ndarray, y: np.ndarray) -> Stat:
    """Mean log-loss improvement of q over q_ref on the same games: Delta against a baseline, or a
    paired difference between two models."""
    return mean(log_loss(q_ref, y) - log_loss(q, y))


def baseline_rates(platform: np.ndarray, y: np.ndarray, n_platforms: int, min_games: int = MIN_SERVER_GAMES) -> np.ndarray:
    """Blue's win rate per server code over the training games given, the side-and-server baseline
    q_0 (D-024). A server with fewer than min_games gets the pooled rate (Q1.3 §8)."""
    games = np.bincount(platform, minlength=n_platforms)
    wins = np.bincount(platform, weights=y, minlength=n_platforms)
    pooled = wins.sum() / games.sum()
    return np.where(games >= min_games, wins / np.maximum(games, 1), pooled)


def calibration(q: np.ndarray, y: np.ndarray, max_steps: int = 50) -> tuple[Stat, Stat]:
    """Intercept a and slope b of logit P(y = 1) = a + b logit q, by Newton's method, with the
    logistic regression's influence values. A calibrated forecast has a = 0 and b = 1."""
    x = np.column_stack([np.ones(len(q)), logit(q)])
    y = np.asarray(y, dtype=np.float64)
    beta = np.array([0.0, 1.0])
    for _ in range(max_steps):
        p = sigmoid(x @ beta)
        h = (x * (p * (1 - p))[:, None]).T @ x / len(y)
        step = np.linalg.solve(h, x.T @ (y - p) / len(y))
        beta += step
        if np.abs(step).max() < 1e-12:
            break
    p = sigmoid(x @ beta)
    h = (x * (p * (1 - p))[:, None]).T @ x / len(y)
    infl = np.linalg.solve(h, (x * (y - p)[:, None]).T).T
    return Stat(float(beta[0]), infl[:, 0]), Stat(float(beta[1]), infl[:, 1])


def wilson(wins: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def reliability(q: np.ndarray, y: np.ndarray, bins: int = 20) -> list[dict]:
    """Observed blue win rate in bins of equal size by q, with Wilson intervals, which treat games
    as independent."""
    out = []
    for idx in np.array_split(np.argsort(q, kind="stable"), bins):
        wins = int(np.asarray(y)[idx].sum())
        out.append({"games": len(idx), "mean_q": float(np.mean(q[idx])) if len(idx) else float("nan"),
                    "win_rate": wins / len(idx) if len(idx) else float("nan"), "wilson": wilson(wins, len(idx))})
    return out


def spread(q: np.ndarray, y: np.ndarray, tails: tuple[float, ...] = TAILS) -> dict:
    """sigma_q, A_q and F_t (Q1.1 §4.3). F_t is the share of games whose favourite has probability
    at least t. Each band from one t to the next, the last open above, has the favourite's observed
    win rate and its Wilson interval."""
    q = np.asarray(q, dtype=np.float64)
    fav = np.maximum(q, 1 - q)
    fav_won = np.where(q >= 0.5, y == 1, y == 0)
    bands = []
    for lo, hi in zip(tails, tails[1:] + (np.inf,)):
        m = (fav >= lo) & (fav < hi)
        wins, n = int(fav_won[m].sum()), int(m.sum())
        bands.append({"from": lo, "to": None if hi == np.inf else hi, "games": n,
                      "mean_favourite": float(fav[m].mean()) if n else float("nan"),
                      "favourite_win_rate": wins / n if n else float("nan"), "wilson": wilson(wins, n)})
    return {"sigma_q": float(q.std()), "a_q": float(np.abs(q - 0.5).mean()),
            "f_t": {t: float((fav >= t).mean()) for t in tails}, "bands": bands}


def accuracy(q: np.ndarray, y: np.ndarray) -> float:
    """Share of games the favourite wins. A forecast of exactly 1/2 counts half."""
    q = np.asarray(q, dtype=np.float64)
    return float(np.where(q == 0.5, 0.5, (q > 0.5) == (np.asarray(y) == 1)).mean())


def auc(q: np.ndarray, y: np.ndarray) -> float:
    """Probability that a random blue win has a higher forecast than a random blue loss, ties
    counting half (the Mann-Whitney statistic, with average ranks)."""
    _, inverse, counts = np.unique(q, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inverse]
    pos = np.asarray(y) == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bonferroni_z(m: int, alpha: float = 0.05) -> float:
    """z for m simultaneous two-sided intervals at familywise level alpha."""
    return NormalDist().inv_cdf(1 - alpha / (2 * m))


def rho_range(share: float = RESERVE_SHARE) -> tuple[float, float]:
    """The range of the correction factor rho, (1 - f)^9 to 1 / (1 - f) (Q1.3 §4.2)."""
    return (1 - share) ** 9, 1 / (1 - share)


def leak_bracket(slope_pair: Stat, slope_strength: Stat, gain_pair: Stat, share: float = RESERVE_SHARE) -> dict:
    """Exploratory extrapolation from the measured slopes to ten unseen players (D-040).

    Assumes that leaks add across a game's ten players and that shrinkage rises with cell size and
    is concave, which places rho_SP and rho_S in rho_range(share). The data checks neither. The pair
    leak L = 10 (lambda_SP / rho_SP - lambda_S / rho_S) is extreme at a corner of that square, so
    leak_low and leak_high are the smallest and largest corner, whatever the slopes' signs. R =
    1 - L / G_pair follows for a positive pair gain. All are Stats on the same games as the inputs.
    The ends move only with rho: an interval needs each end widened by its own standard error.
    """
    lo, hi = rho_range(share)
    corners = sorted((combine((10 / a, slope_pair), (-10 / b, slope_strength)) for a in (lo, hi) for b in (lo, hi)),
                     key=lambda s: s.value)
    leak_low, leak_high = corners[0], corners[-1]
    return {"label": "extrapolated", "share": share, "rho_min": lo, "rho_max": hi,
            "leak_low": leak_low, "leak_high": leak_high,
            "r_low": combine((-1.0, ratio(leak_high, gain_pair)), constant=1.0),
            "r_high": combine((-1.0, ratio(leak_low, gain_pair)), constant=1.0)}


def relabelled(y: np.ndarray, mask: np.ndarray, rowid: np.ndarray, key: int) -> np.ndarray:
    """y with every outcome in mask replaced by a keyed coin flip, for the test-label invariance
    check: a model fitted without the masked games must not change at all (Q1.3 §7)."""
    return np.where(mask, (unit(rowid, key) < 0.5).astype(np.int8), y).astype(np.int8)


def permuted(y: np.ndarray, groups: np.ndarray, rowid: np.ndarray, key: int) -> np.ndarray:
    """y shuffled within each group by a keyed order, for the permutation test (Q1.3 §7)."""
    by_group = np.argsort(groups, kind="stable")
    shuffled = np.lexsort((unit(rowid, key), groups))
    out = np.empty_like(y)
    out[by_group] = y[shuffled]
    return out


def swap_violation(logit_q: np.ndarray, logit_q_swapped: np.ndarray, context: np.ndarray) -> float:
    """Largest departure from team-swap antisymmetry, logit q(swap d) - alpha = -(logit q(d) - alpha),
    where alpha is the context term of each game's log-odds."""
    return float(np.abs((logit_q_swapped - context) + (logit_q - context)).max())


def _line_sha(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def read_test_log(path: Path, anchors: dict | None = None) -> list[dict]:
    """Every record of the append-only test log, after checking it.

    Each record names the SHA-256 of the line before it, so an edit, removal or reordering of any
    line that has a later line breaks the chain. The last line has no later line, so the chain
    cannot protect it. anchors, {index: SHA-256 of that line} as head() returned them and result
    rows stored them, protect the lines they name. Raises ValueError on any break.
    """
    path = Path(path)
    lines = path.read_bytes().splitlines() if path.exists() else []
    records, prev = [], "0" * 64
    for i, line in enumerate(lines):
        r = json.loads(line)
        if r.get("prev") != prev or r.get("index") != i:
            raise ValueError(f"test log {path} is broken at line {i + 1}")
        records.append(r)
        prev = _line_sha(line)
    for i, sha in (anchors or {}).items():
        if int(i) >= len(lines) or _line_sha(lines[int(i)]) != sha:
            raise ValueError(f"test log {path} no longer holds anchored line {int(i) + 1}")
    return records


def head(path: Path) -> dict:
    """The anchor of the log's last line, {index: SHA-256 of the line}. Store it in the result row of
    the evaluation just logged, outside the log."""
    lines = Path(path).read_bytes().splitlines() if Path(path).exists() else []
    return {len(lines) - 1: _line_sha(lines[-1])} if lines else {}


def log_test_evaluation(path: Path, plan: Path, **entry) -> dict:
    """Append one evaluation on the test fold to the log at path and return its record.

    entry needs plan_id, config_sha256, code, manifests and result. An evaluation whose plan_id is
    not in the test plan is recorded as exploratory.
    """
    missing = [f for f in LOG_FIELDS if f not in entry]
    if missing:
        raise ValueError(f"a test log entry needs {missing}")
    path = Path(path)
    records = read_test_log(path)
    planned = {e["id"] for e in json.loads(Path(plan).read_text(encoding="utf-8"))["evaluations"]}
    prev = _line_sha(path.read_bytes().splitlines()[-1]) if records else "0" * 64
    record = {"index": len(records), "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "planned": entry["plan_id"] in planned, **entry, "prev": prev}
    with path.open("ab") as f:
        f.write(json.dumps(record, sort_keys=True, default=float).encode("utf-8") + b"\n")
    return record
