"""The benchmark run's own computations (scripts/q1_3/benchmark.py) on small synthetic worlds: the
patch-by-patch exact() wrapper against counting.exact_pass, the term-level readout's estimate and
influence values against src.evaluation's subset means, and H1.1's verdict rule."""
import types
import unittest

import numpy as np

from scripts.q1_3 import benchmark, counting
from scripts.q1_3.counting import SLOTS, TERM_CLASS, TERM_I, TERM_J, Model
from src.evaluation import combine, subset_mean
from tests.test_counting import refit, world


def synthetic(games=5_000, players=800, seed=7):
    champ, patch, platform, y, player = world(games, players, seed)
    train = np.arange(games) < 4_000
    counts = refit(champ, patch, platform, y, train)
    rng = np.random.default_rng(seed)
    reserved = [rng.random(players) < 0.2 for _ in range(3)]
    data = types.SimpleNamespace(champ=champ, patch=patch, platform=platform, y=y, player=player, sel=np.arange(games),
                                 n_players=players, reserved=reserved)
    models = {benchmark.S: Model(counts, 50.0, None, 0.9),
              benchmark.SP: Model(counts, 200.0, counting.tau2(counts, 200.0), 1.1)}
    return data, models, train


class ExactWrapper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.models, cls.train = synthetic()
        cls.ev = np.flatnonzero(~cls.train)
        d = cls.data
        tr = np.flatnonzero(cls.train)
        cls.direct, cls.diag = counting.exact_pass(cls.models, d.champ[tr], d.y[tr], d.player[tr], d.patch[tr],
                                                   d.champ[cls.ev], d.player[cls.ev], d.patch[cls.ev], d.n_players, chunk=97)

    def test_shifts_match_exact_pass(self):
        out, diag = benchmark.exact(self.data, self.models, self.train, self.ev)
        for f in self.models:
            for field in ("exact", "multiset", "per_id", "clipped"):
                np.testing.assert_array_equal(getattr(out[f], field), getattr(self.direct[f], field), err_msg=f"{f} {field}")
        np.testing.assert_array_equal(out[benchmark.SP].classes, self.direct[benchmark.SP].classes)
        np.testing.assert_array_equal(diag["games"], self.diag["games"])
        np.testing.assert_array_equal(diag["shared"], self.diag["shared"])

    def test_losses_follow_from_the_shifts(self):
        d = self.data
        y = d.y[self.ev]
        out, _ = benchmark.exact(d, self.models, self.train, self.ev, y)
        for f, m in self.models.items():
            s = self.direct[f]
            z = counting.logit(m, d.champ[self.ev], d.patch[self.ev], d.platform[self.ev])
            base = benchmark.nll(z, y)
            np.testing.assert_allclose(out[f]["exact"], benchmark.nll(z + s.exact, y) - base, rtol=1e-5, atol=1e-9)
            one = np.stack([benchmark.nll(z + s.per_id[:, j].astype(np.float64), y) - base for j in range(SLOTS)], axis=1)
            np.testing.assert_allclose(out[f]["additive"], one.sum(axis=1), rtol=1e-5, atol=1e-9)
            for i, flags in enumerate(d.reserved):
                np.testing.assert_allclose(out[f]["reserved"][i], np.where(flags[d.player[self.ev]], one, 0.0).sum(axis=1),
                                           rtol=1e-5, atol=1e-9)
        self.assertNotIn("classes", out[benchmark.S])
        np.testing.assert_allclose(out[benchmark.SP]["classes"][2],
                                   benchmark.nll(z + self.direct[benchmark.SP].classes[:, 2], y) - base, rtol=1e-5, atol=1e-9)


class ExactReadout(unittest.TestCase):
    def test_matches_direct_computation(self):
        data, models, train = synthetic(seed=9)
        ev = np.flatnonzero(~train)
        data.k = np.stack([r[data.player].sum(axis=1).astype(np.uint8) for r in data.reserved])
        y = data.y[ev]
        losses, diag = benchmark.exact(data, models, train, ev, y)
        shifts, _ = benchmark.exact(data, models, train, ev)
        z = {f: counting.logit(m, data.champ[ev], data.patch[ev], data.platform[ev]) for f, m in models.items()}
        p = {"loss": {"baseline": benchmark.nll(models[benchmark.S].counts.alpha[data.platform[ev]], y),
                      **{f: benchmark.nll(z[f], y) for f in models}}}
        pl = data.player[ev]
        r = benchmark.evaluate_exact(data, models, ev, pl, p, losses, diag, None)
        d = {f: benchmark.nll(z[f] + shifts[f].exact, y) - p["loss"][f] for f in models}
        for f in models:
            self.assertAlmostEqual(r["families"][f]["leak_exact"]["value"], d[f].mean(), delta=1e-9)
            self.assertAlmostEqual(r["families"][f]["delta_new"]["value"], (p["loss"]["baseline"] - p["loss"][f] - d[f]).mean(), delta=1e-9)
        g = p["loss"][benchmark.S] - p["loss"][benchmark.SP]
        g_new = g - (d[benchmark.SP] - d[benchmark.S])
        self.assertAlmostEqual(r["r_exact"]["value"], g_new.mean() / g.mean(), delta=1e-6)
        self.assertEqual(sum(b["games"] for b in r["duo_bins"]), len(ev))
        one = benchmark.nll(z[benchmark.SP][:, None] + shifts[benchmark.SP].per_id.astype(np.float64), y[:, None]) - p["loss"][benchmark.SP][:, None]
        flags = data.reserved[1][pl]
        self.assertAlmostEqual(r["families"][benchmark.SP]["single_id_leak_reserved"][1]["value"], one[flags].mean(), delta=1e-8)
        sub = benchmark.evaluate_exact(data, models, ev, pl, p, losses, diag, None, subset=data.platform[ev] == 1)
        self.assertEqual(sub["games"], int((data.platform[ev] == 1).sum()))


class TermReadout(unittest.TestCase):
    def test_matches_subset_means(self):
        data, models, train = synthetic(seed=8)
        minus_counts = refit(data.champ, data.patch, data.platform, data.y, train & (np.arange(len(train)) % 3 > 0))
        full = models[benchmark.SP]
        minus = full._replace(counts=minus_counts, tau2=counting.tau2(minus_counts, full.prior), slope=1.05)
        test = np.flatnonzero(~train)
        res = data.reserved[0][data.player[test]]
        out = benchmark.term_readout(data, full, minus, test, res, contributions=True, block=333)
        y = data.y[test]
        x = []
        for m in (full, minus):
            pt = counting.parts(counting.gather(m.counts, data.champ[test], data.patch[test]), m.prior, m.tau2)
            z = m.counts.alpha[data.platform[test]] + m.slope * pt.total()
            x.append(benchmark.nll(z[:, None] - m.slope * pt.pairs, y[:, None]) - benchmark.nll(z, y)[:, None])
        for c, name in enumerate(counting.CLASSES):
            terms = np.flatnonzero(TERM_CLASS == c)
            pieces = []
            for t in terms:
                both = res[:, TERM_I[t]] & res[:, TERM_J[t]]
                none = ~res[:, TERM_I[t]] & ~res[:, TERM_J[t]]
                dx = x[0][:, t] - x[1][:, t]
                pieces += [(1.0, subset_mean(dx, both)), (-1.0, subset_mean(dx, none))]
            expected = combine(*pieces)
            self.assertAlmostEqual(out[name]["leak"].value, expected.value, delta=1e-12)
            np.testing.assert_allclose(out[name]["leak"].influence, expected.influence, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(out[name]["contribution"].value, x[0][:, terms].sum(axis=1).mean(), rtol=1e-12)


class Verdict(unittest.TestCase):
    def case(self, r_low_lower, r_high_upper, exact_low, exact_high, gain_low=1e-3):
        reg = {"r_low": {"low": r_low_lower}, "r_high": {"high": r_high_upper}}
        ex = {"r_exact": {"low": exact_low, "high": exact_high}, "pair_gain_seen": {"low": gain_low}}
        return benchmark.verdict(reg, ex)["verdict"]

    def test_rule(self):
        self.assertEqual(self.case(0.6, 1.2, 0.9, 0.95), "supported")
        self.assertEqual(self.case(0.4, 1.2, 0.9, 0.95), "unresolved")
        self.assertEqual(self.case(0.6, 1.2, 0.45, 0.6), "unresolved")
        self.assertEqual(self.case(-0.5, 0.45, 0.1, 0.3), "refuted")
        self.assertEqual(self.case(-0.5, 0.45, 0.4, 0.55), "unresolved")
        self.assertEqual(self.case(0.5, 0.49, 0.5, 0.49), "supported")
        self.assertEqual(self.case(0.9, 1.1, 0.99, 1.01, gain_low=-1e-3), "unresolved")
        self.assertEqual(self.case(-0.5, 0.45, 0.1, 0.3, gain_low=0.0), "unresolved")


if __name__ == "__main__":
    unittest.main()
