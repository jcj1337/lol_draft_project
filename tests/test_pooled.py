"""The pooled counting control (scripts/q1_4/pooled.py) on small synthetic worlds.

Reference rebuilds every pooled cell with plain loops over games, straight from the definition in
docs/research/Q1.4.md section 5.4. OnePatch checks that the control is count_pairs when there is
nothing to pool."""
import math
import unittest

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_4 import pooled
from tests.test_counting import SHAPE_K, SHAPE_P, SHAPE_SERVERS, world

PRIORS = (5.0, 50.0, 1000.0)
SHAPE = (SHAPE_P, SHAPE_K, SHAPE_SERVERS)


def setUpModule():
    global CHAMP, PATCH, PLATFORM, Y
    CHAMP, PATCH, PLATFORM, Y, _ = world(8_000, 1_000, seed=3)


def brute(champ, patch, y, prior):
    """tau2 (25,), R (25, K, K) and h of every game, from loops over games."""
    P, K = SHAPE_P, SHAPE_K
    games = list(zip(champ.tolist(), patch.tolist(), y.tolist()))
    n, w = np.zeros((P, 5, K)), np.zeros((P, 5, K))
    for c, p, win in games:
        for s in range(10):
            n[p, s % 5, c[s]] += 1
            w[p, s % 5, c[s]] += win if s < 5 else 1 - win
    rate = (w + prior / 2) / (n + prior)
    S = np.log(rate / (1 - rate))

    def cells(c, a, b, enemy):
        """The cells a game adds to group (a, b): one per team, with the slot at role a first."""
        for team in (0, 1):
            i = 5 * team + a
            j = 5 * (1 - team) + b if enemy else 5 * team + b
            yield team, i, j

    G = len(counting.GROUPS)
    N, W, E, D = (np.zeros((G, K, K)) for _ in range(4))
    for c, p, win in games:
        for g, (a, b, enemy) in enumerate(counting.GROUPS):
            for team, i, j in cells(c, a, b, enemy):
                e = 1 / (1 + math.exp(-(S[p, a, c[i]] + (-1 if enemy else 1) * S[p, b, c[j]])))
                N[g, c[i], c[j]] += 1
                W[g, c[i], c[j]] += win if team == 0 else 1 - win
                E[g, c[i], c[j]] += e
                D[g, c[i], c[j]] += e * (1 - e)

    t2 = np.empty(G)
    R = np.zeros((G, K, K))
    for g in range(G):
        num = den = 0.0
        for x in range(K):
            for z in range(K):
                if N[g, x, z] >= 50:
                    q, ebar = W[g, x, z] / N[g, x, z], E[g, x, z] / N[g, x, z]
                    num += N[g, x, z] * ((q - ebar) ** 2 - q * (1 - q) / N[g, x, z])
                    den += N[g, x, z]
        t2[g] = max(num / den, 1e-6) if den else 1e-6
        for x in range(K):
            for z in range(K):
                if N[g, x, z]:
                    R[g, x, z] = N[g, x, z] / (N[g, x, z] + 0.25 / t2[g]) * (W[g, x, z] - E[g, x, z]) / D[g, x, z]

    h = []
    for c, p, _ in games:
        total = sum((1 if s < 5 else -1) * S[p, s % 5, c[s]] for s in range(10))
        for g, (a, b, enemy) in enumerate(counting.GROUPS):
            for team, i, j in cells(c, a, b, enemy):
                if a != b or team == 0:
                    total += (1 if team == 0 else -1) * R[g, c[i], c[j]]
        h.append(total)
    return t2, R, np.array(h)


class Reference(unittest.TestCase):
    """tau2, R and h match the loops over games."""

    def test_matches_brute_force(self):
        counts = counting.count(CHAMP, PATCH, PLATFORM, Y, SHAPE)
        sample = np.arange(0, len(Y), 20)
        for m in PRIORS:
            with self.subTest(prior=m):
                t2, R, h = brute(CHAMP, PATCH, Y, m)
                got = pooled.tau2(counts, m)
                np.testing.assert_allclose(got, t2, rtol=1e-12, atol=0)
                self.assertGreater((got > counting.TAU_FLOOR).sum(), 20, "pooled tau2 is estimated, not floored")
                model = pooled.Model(counts, m, got, pooled.table(counts, m, got), 1.0)
                np.testing.assert_allclose(model.table, R, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(pooled.draft(model, CHAMP[sample], PATCH[sample], block=97), h[sample],
                                           rtol=0, atol=1e-12)


class OnePatch(unittest.TestCase):
    """With one patch the control is count_pairs."""

    def test_equals_count_pairs(self):
        patch = np.zeros_like(PATCH)
        counts = counting.count(CHAMP, patch, PLATFORM, Y, (1, SHAPE_K, SHAPE_SERVERS))
        for m in PRIORS:
            with self.subTest(prior=m):
                t2 = counting.tau2(counts, m)
                np.testing.assert_allclose(pooled.tau2(counts, m), t2, rtol=1e-12, atol=0)
                self.assertGreater((t2 > counting.TAU_FLOOR).sum(), 20, "tau2 is estimated, not floored")
                h_pairs = counting.draft_chunked(counting.Model(counts, m, t2, 1.0), CHAMP, patch)
                h = pooled.draft(pooled.Model(counts, m, t2, pooled.table(counts, m, t2), 1.0), CHAMP, patch)
                self.assertLess(np.abs(h - h_pairs).max(), 1e-12)


class Antisymmetry(unittest.TestCase):
    def test_lane_tables_and_team_swap(self):
        counts = counting.count(CHAMP, PATCH, PLATFORM, Y, SHAPE)
        t2 = pooled.tau2(counts, 50.0)
        model = pooled.Model(counts, 50.0, t2, pooled.table(counts, 50.0, t2), 0.8)
        for g in range(counting.ROLES):
            lane = model.table[g]
            self.assertGreater(np.abs(lane).max(), 0.01, "lane table holds residuals")
            self.assertLess(np.abs(lane + lane.T).max(), 1e-12, f"lane table {g} is antisymmetric")
        h = pooled.draft(model, CHAMP, PATCH)
        h_swap = pooled.draft(model, np.roll(CHAMP, counting.ROLES, axis=1), PATCH)
        self.assertLess(np.abs(h + h_swap).max(), 1e-12)
        alpha = counts.alpha[PLATFORM]
        z, z_swap = (pooled.logit(model, c, PATCH, PLATFORM) for c in (CHAMP, np.roll(CHAMP, counting.ROLES, axis=1)))
        self.assertLess(np.abs((z_swap - alpha) + (z - alpha)).max(), 1e-12)


class Tune(unittest.TestCase):
    """tune keeps the prior with the lowest validation loss, and fit's slope and loss are the
    validation likelihood's."""

    def test_tune_picks_the_best_fit(self):
        tr, va = slice(0, 6_000), slice(6_000, None)
        counts = counting.count(CHAMP[tr], PATCH[tr], PLATFORM[tr], Y[tr], SHAPE)
        val = (CHAMP[va], PATCH[va], PLATFORM[va], Y[va])
        priors = (20.0, 5.0, 50.0)
        model, record = pooled.tune(counts, *val, priors)
        fits = {m: pooled.fit(counts, m, *val) for m in priors}
        for m, (fitted, loss) in fits.items():
            self.assertEqual(record[m], {"validation_log_loss": loss, "slope": fitted.slope})
            z = pooled.logit(fitted, *val[:3])
            q = 1 / (1 + np.exp(-z))
            self.assertAlmostEqual(loss, float(np.mean(-Y[va] * np.log(q) - (1 - Y[va]) * np.log(1 - q))), places=12)
            h = (z - counts.alpha[PLATFORM[va]]) / fitted.slope
            self.assertLess(abs(float(np.sum((q - Y[va]) * h))), 1e-8, "slope maximizes the validation likelihood")
        losses = [fits[m][1] for m in priors]
        self.assertGreater(max(losses) - min(losses), 1e-6, "the priors differ")
        best = priors[int(np.argmin(losses))]
        self.assertEqual(model.prior, best)
        self.assertEqual(model.slope, fits[best][0].slope)
        np.testing.assert_array_equal(model.table, fits[best][0].table)


if __name__ == "__main__":
    unittest.main()
