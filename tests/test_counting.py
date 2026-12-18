"""The counting benchmark models and their exact leave-ten-players-out evaluation
(scripts/q1_3/counting.py), on small synthetic worlds.

Reference checks the tables and scores against the feasibility study's code. Removal checks every
removal variant against refits from scratch: for each evaluation game, drop the training games that
hold its ids, count again, and score with the same prior, tau2, alpha and slope. The worlds reuse a
small champion pool and a small heavy-tailed player pool with fixed duos, so removed games often hold
two of a game's ids and often share cells with it through slots its ids did not play."""
import unittest

import numpy as np

from scripts.q1_3 import counting
from scripts.q1_3.counting import GROUPS, ROLES, SLOTS, Counts, Model

SHAPE_P, SHAPE_K, SHAPE_SERVERS = 2, 12, 3


def world(games: int, players: int, seed: int, duos: int = 40):
    """champ (n, 10) distinct codes per game, patch, platform, y, player (n, 10) distinct ids."""
    rng = np.random.default_rng(seed)
    champ = np.argsort(rng.random((games, SHAPE_K)), axis=1)[:, :SLOTS].astype(np.uint8)
    weight = rng.pareto(1.2, players) + 0.05
    weight /= weight.sum()
    player = np.empty((games, SLOTS), np.uint32)
    pairs = rng.choice(players, (duos, 2), replace=False, p=weight)
    for n in range(games):
        ids = rng.choice(players, SLOTS, replace=False, p=weight)
        if rng.random() < 0.3:
            a, b = pairs[rng.integers(duos)]
            slots = rng.integers(2) * ROLES + np.array([3, 4])
            others = np.delete(ids, slots)
            if a not in others and b not in others:
                ids[slots] = a, b
        player[n] = ids
    patch = rng.integers(SHAPE_P, size=games).astype(np.uint8)
    platform = rng.integers(SHAPE_SERVERS, size=games).astype(np.uint8)
    edge = rng.normal(0, 0.4, (ROLES, SHAPE_K))
    z = sum(edge[s % ROLES, champ[:, s]] * (1 if s < ROLES else -1) for s in range(SLOTS))
    pair = rng.normal(0, 0.3, (len(GROUPS), SHAPE_K, SHAPE_K))
    for t, (i, j, g) in enumerate(counting.TERMS):
        effect = pair[g] - pair[g].T if GROUPS[g][0] == GROUPS[g][1] else pair[g]
        z += counting.TERM_SIGN[t] * effect[champ[:, i], champ[:, j]]
    y = (rng.random(games) < 1 / (1 + np.exp(-z))).astype(np.int8)
    return champ, patch, platform, y, player


def reference(champ, patch, y, m):
    """scripts/feasibility_audit/followups.py: tab, pair_tab, fit and score, with arguments in
    place of its globals and every training game in the mask."""
    P, K = SHAPE_P, SHAPE_K
    logit = lambda p: np.log(p / (1 - p))
    sig = lambda x: 1 / (1 + np.exp(-x))
    win = y.astype(float)

    def tab():
        c = np.zeros(P * 5 * K); w_ = np.zeros(P * 5 * K)
        pm = patch.astype(np.int64)
        for s in range(10):
            idx = (pm * 5 + s % 5) * K + champ[:, s]
            c += np.bincount(idx, minlength=P * 5 * K)
            w_ += np.bincount(idx, weights=(win if s < 5 else 1 - win), minlength=P * 5 * K)
        return c.reshape(P, 5, K), w_.reshape(P, 5, K)

    def pair_tab(a, b, enemy):
        n = np.zeros(P * K * K); w = np.zeros(P * K * K)
        pm = patch.astype(np.int64)
        sides = [(a, 5 + b, win), (5 + a, b, 1 - win)] if enemy else [(a, b, win), (5 + a, 5 + b, 1 - win)]
        for sa, sb, ww in sides:
            idx = (pm * K + champ[:, sa]) * K + champ[:, sb]
            n += np.bincount(idx, minlength=P * K * K)
            w += np.bincount(idx, weights=ww, minlength=P * K * K)
        return n.reshape(P, K, K), w.reshape(P, K, K)

    c, w_ = tab()
    S = logit((w_ + m / 2) / (c + m))
    R, T, tables = {}, {}, {}
    for g in GROUPS:
        a, b, enemy = g
        n, w = pair_tab(a, b, enemy)
        tables[g] = (n, w)
        expv = sig(S[:, a, :, None] - S[:, b, None, :]) if enemy else sig(S[:, a, :, None] + S[:, b, None, :])
        ok = n >= 50
        q = np.where(ok, w / np.maximum(n, 1), 0)
        d2 = ((q - expv) ** 2 - q * (1 - q) / np.maximum(n, 1))[ok]
        t2 = max(np.sum(n[ok] * d2) / n[ok].sum(), 1e-6)
        T[g] = t2
        shrink = n / (n + 0.25 / t2)
        R[g] = shrink * (w - n * expv) / np.maximum(n, 1) / (expv * (1 - expv))

    def score(ch, pm):
        z = np.zeros(len(ch))
        for s in range(10):
            z += (1 if s < 5 else -1) * S[pm, s % 5, ch[:, s]]
        for (a, b, enemy), Rg in R.items():
            if enemy and a == b:
                z += Rg[pm, ch[:, a], ch[:, 5 + a]]
            elif enemy:
                z += Rg[pm, ch[:, a], ch[:, 5 + b]] - Rg[pm, ch[:, 5 + a], ch[:, b]]
            else:
                z += Rg[pm, ch[:, a], ch[:, b]] - Rg[pm, ch[:, 5 + a], ch[:, 5 + b]]
        return z
    return (c, w_), tables, T, score


class Reference(unittest.TestCase):
    """The tables, tau2 and scores reproduce the feasibility study's code."""

    @classmethod
    def setUpClass(cls):
        cls.champ, cls.patch, cls.platform, cls.y, _ = world(20_000, 3_000, seed=1)
        cls.counts = counting.count(cls.champ, cls.patch, cls.platform, cls.y, (SHAPE_P, SHAPE_K, SHAPE_SERVERS),
                                    block=7_000)
        cls.ref = reference(cls.champ, cls.patch, cls.y, 200.0)

    def test_tables(self):
        (c, w), tables, _, _ = self.ref
        np.testing.assert_array_equal(self.counts.strength_n, c)
        np.testing.assert_array_equal(self.counts.strength_w, w)
        for g, grp in enumerate(GROUPS):
            np.testing.assert_array_equal(self.counts.pair_n[g], tables[grp][0], err_msg=str(grp))
            np.testing.assert_array_equal(self.counts.pair_w[g], tables[grp][1], err_msg=str(grp))

    def test_tau2_is_estimated_not_floored(self):
        t2 = counting.tau2(self.counts, 200.0)
        np.testing.assert_allclose(t2, [self.ref[2][g] for g in GROUPS], rtol=1e-12)
        self.assertGreater((t2 > counting.TAU_FLOOR).sum(), 20)

    def test_scores(self):
        model = Model(self.counts, 200.0, counting.tau2(self.counts, 200.0), 1.0)
        h = counting.draft_chunked(model, self.champ[:3_000], self.patch[:3_000], block=1_000)
        np.testing.assert_allclose(h, self.ref[3](self.champ[:3_000], self.patch[:3_000].astype(np.int64)),
                                   rtol=0, atol=1e-10)

    def test_side_terms_are_the_baseline(self):
        rates = np.array([self.y[self.platform == s].mean() for s in range(SHAPE_SERVERS)])
        pooled = self.y.mean()
        expected = np.where(np.bincount(self.platform, minlength=SHAPE_SERVERS) >= 1_000, rates, pooled)
        np.testing.assert_allclose(self.counts.alpha, np.log(expected / (1 - expected)), rtol=1e-12)


class Antisymmetry(unittest.TestCase):
    def test_team_swap_negates_the_draft_part(self):
        champ, patch, platform, y, _ = world(8_000, 1_000, seed=2)
        counts = counting.count(champ, patch, platform, y, (SHAPE_P, SHAPE_K, SHAPE_SERVERS))
        model = Model(counts, 50.0, counting.tau2(counts, 50.0), 0.8)
        z = counting.logit(model, champ, patch, platform)
        z_swap = counting.logit(model, np.roll(champ, ROLES, axis=1), patch, platform)
        alpha = counts.alpha[platform]
        self.assertLess(np.abs((z_swap - alpha) + (z - alpha)).max(), 1e-12)


def refit(champ, patch, platform, y, keep) -> Counts:
    return counting.count(champ[keep], patch[keep], platform[keep], y[keep], (SHAPE_P, SHAPE_K, SHAPE_SERVERS))


class Removal(unittest.TestCase):
    """Every removal variant against refits from scratch, with m, tau2, alpha and the slope fixed."""

    @classmethod
    def setUpClass(cls):
        champ, patch, platform, y, player = world(6_000, 900, seed=3)
        cls.train = np.arange(6_000) < 5_000
        cls.ev = np.flatnonzero(~cls.train)[:120]
        cls.data = champ, patch, platform, y, player
        counts = refit(*cls.data[:4], cls.train)
        cls.models = {"S": Model(counts, 50.0, None, 0.9),
                      "SP": Model(counts, 200.0, counting.tau2(counts, 200.0), 1.1)}
        tr = np.flatnonzero(cls.train)
        cls.shifts, cls.diag = counting.exact_pass(cls.models, champ[tr], y[tr], player[tr], patch[tr],
                                                   champ[cls.ev], player[cls.ev], patch[cls.ev],
                                                   n_players=900, chunk=17)

    def brute(self, model: Model, counts: Counts, g: int) -> float:
        champ, patch = self.data[0], self.data[1]
        return model.slope * counting.draft(counting.gather(counts, champ[g:g + 1], patch[g:g + 1]),
                                            model._replace(counts=counts))[0]

    def test_exact_matches_refit(self):
        champ, patch, platform, y, player = self.data
        for row, g in enumerate(self.ev):
            holds = np.isin(player, player[g]).any(axis=1)
            counts = refit(champ, patch, platform, y, self.train & ~holds)
            self.assertEqual(self.diag["games"][row], int((self.train & holds & (patch == patch[g])).sum()))
            for name, model in self.models.items():
                expected = self.brute(model, counts, g) - self.brute(model, model.counts, g)
                self.assertAlmostEqual(self.shifts[name].exact[row], expected, delta=1e-10, msg=f"{name} game {g}")

    def test_removals_happen(self):
        self.assertGreater(np.abs(self.shifts["SP"].exact).min(), 0.0)
        self.assertGreater(self.diag["shared"].sum(), 50)

    def test_per_id_matches_refit(self):
        champ, patch, platform, y, player = self.data
        for row, g in enumerate(self.ev[:30]):
            for j in range(SLOTS):
                holds = (player == player[g, j]).any(axis=1)
                counts = refit(champ, patch, platform, y, self.train & ~holds)
                for name, model in self.models.items():
                    expected = self.brute(model, counts, g) - self.brute(model, model.counts, g)
                    self.assertAlmostEqual(float(self.shifts[name].per_id[row, j]), expected,
                                           delta=1e-6 * max(1.0, abs(expected)), msg=f"{name} game {g} slot {j}")

    def test_multiset_matches_summed_refits(self):
        champ, patch, platform, y, player = self.data
        for row, g in enumerate(self.ev[:30]):
            base = self.models["SP"].counts
            removed = [refit(champ, patch, platform, y, self.train & (player == player[g, j]).any(axis=1))
                       for j in range(SLOTS)]
            sn = base.strength_n - sum(r.strength_n for r in removed)
            pn = base.pair_n - sum(r.pair_n for r in removed)
            counts = base._replace(strength_n=np.maximum(sn, 0),
                                   strength_w=np.clip(base.strength_w - sum(r.strength_w for r in removed), 0, np.maximum(sn, 0)),
                                   pair_n=np.maximum(pn, 0),
                                   pair_w=np.clip(base.pair_w - sum(r.pair_w for r in removed), 0, np.maximum(pn, 0)))
            for name, model in self.models.items():
                expected = self.brute(model, counts, g) - self.brute(model, model.counts, g)
                self.assertAlmostEqual(self.shifts[name].multiset[row], expected, delta=1e-10, msg=f"{name} game {g}")

    def test_classes_sum_to_exact_for_additive_parts(self):
        s = self.shifts["SP"]
        np.testing.assert_allclose(s.classes.sum(axis=1), s.exact, rtol=0, atol=1e-12)

    def test_shared_relations_match_a_loop(self):
        champ, patch, platform, y, player = self.data
        tr = np.flatnonzero(self.train)
        for row, g in enumerate(self.ev[:40]):
            expected = np.zeros(4, int)
            for h in tr[patch[tr] == patch[g]]:
                slots = [j for j in range(SLOTS) if player[g, j] in player[h]]
                for j in slots[1:]:
                    here = j // ROLES == slots[0] // ROLES
                    pos = [int(np.flatnonzero(player[h] == player[g, k])[0]) for k in (slots[0], j)]
                    there = pos[0] // ROLES == pos[1] // ROLES
                    expected[0 if here and there else 1 if here else 3 if there else 2] += 1
            np.testing.assert_array_equal(self.diag["shared"][row], expected, err_msg=f"game {g}")


class Unseen(unittest.TestCase):
    def test_no_training_game_no_shift(self):
        champ, patch, platform, y, player = world(3_000, 500, seed=4)
        ev = np.arange(2_500, 3_000)
        player[ev] += 10_000
        counts = refit(champ, patch, platform, y, np.arange(3_000) < 2_500)
        models = {"SP": Model(counts, 200.0, counting.tau2(counts, 200.0), 1.0)}
        out, diag = counting.exact_pass(models, champ[:2_500], y[:2_500], player[:2_500], patch[:2_500],
                                        champ[ev], player[ev], patch[ev], n_players=10_500)
        self.assertEqual(np.abs(out["SP"].exact).max(), 0.0)
        self.assertEqual(np.abs(out["SP"].per_id).max(), 0.0)
        self.assertEqual(diag["games"].max(), 0)


class Calibration(unittest.TestCase):
    def test_recovers_a_planted_slope(self):
        rng = np.random.default_rng(5)
        h = rng.normal(0, 1, 200_000)
        offset = rng.normal(0, 0.1, 200_000)
        y = (rng.random(200_000) < 1 / (1 + np.exp(-(offset + 0.6 * h)))).astype(np.int8)
        self.assertAlmostEqual(counting.calibrate(h, offset, y), 0.6, delta=0.02)


if __name__ == "__main__":
    unittest.main()
