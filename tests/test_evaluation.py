"""Q1's evaluation protocol (stage 1.3): losses and gains by hand; the player-clustered variance on
hand examples and, through scripts/q1_3/variance_check.py, its coverage on synthetic worlds with
planted player effects; the influence values of ratio, slope, subset_mean and calibration against
independent computations; the descriptive metrics, Bonferroni and the rho bracket; the leakage
checks; and the hash-chained test log. Every expected value comes from the definition, by hand or
by a separate computation, never from the code under test."""
import hashlib
import json
import math
import statistics
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.q1_3 import variance_check
from src import evaluation
from src.evaluation import LOG_FIELDS, Stat


def unique_ids(n: int) -> np.ndarray:
    return np.arange(10 * n).reshape(n, 10)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class Losses(unittest.TestCase):
    def test_log_loss_by_hand(self):
        got = evaluation.log_loss(np.array([0.8, 0.8, 0.5, 0.25]), np.array([1, 0, 1, 0]))
        np.testing.assert_allclose(got, [-math.log(0.8), -math.log(0.2), math.log(2), -math.log(0.75)], rtol=1e-14)

    def test_a_sure_forecast_costs_nothing_when_right_and_infinity_when_wrong(self):
        np.testing.assert_array_equal(evaluation.log_loss(np.array([1.0, 0.0]), np.array([1, 0])), [0.0, 0.0])
        np.testing.assert_array_equal(evaluation.log_loss(np.array([1.0, 0.0]), np.array([0, 1])), [np.inf, np.inf])

    def test_gain_is_the_mean_loss_improvement_over_the_reference(self):
        g = evaluation.gain(np.array([0.6, 0.3]), np.array([0.5, 0.5]), np.array([1, 0]))
        per_game = [math.log(1.2), math.log(1.4)]
        self.assertAlmostEqual(g.value, statistics.fmean(per_game), places=14)
        np.testing.assert_allclose(g.influence, np.array(per_game) - statistics.fmean(per_game), atol=1e-14)


class ClusteredVariance(unittest.TestCase):
    """Var = (sum_p S_p^2 - 9 sum_g e_g^2) / n^2, floored at sum_g e_g^2 / n^2 (Q1.3 §9.2)."""

    def assert_estimate(self, e, player, variance_n2, independent_n2):
        n = len(e)
        est = evaluation.estimate(Stat(0.25, np.array(e)), player)
        self.assertAlmostEqual(est.se, math.sqrt(max(variance_n2, independent_n2)) / n, places=14, msg="floored clustered SE")
        self.assertAlmostEqual(est.se_independent, math.sqrt(independent_n2) / n, places=14)
        self.assertAlmostEqual(est.inflation, variance_n2 / independent_n2, places=12, msg="unfloored ratio")
        self.assertEqual((est.value, est.n), (0.25, n))
        return est

    def test_no_shared_id_gives_the_independent_games_variance(self):
        e = np.random.default_rng(0).normal(size=50)
        ss = float(np.sum(e ** 2))
        self.assert_estimate(e, unique_ids(50), ss, ss)

    def test_two_games_sharing_one_id_add_their_cross_product_once_each_way(self):
        player = unique_ids(3)
        player[1, 0] = player[0, 0]
        self.assert_estimate([0.3, 0.5, -0.8], player, 0.98 + 2 * 0.15, 0.98)

    def test_two_games_sharing_two_ids_count_their_cross_product_twice(self):
        player = unique_ids(3)
        player[1, :2] = player[0, :2]
        self.assert_estimate([0.3, 0.5, -0.8], player, 0.98 + 4 * 0.15, 0.98)

    def test_an_id_in_three_games_adds_every_pair(self):
        player = unique_ids(4)
        player[1:3, 0] = player[0, 0]
        self.assert_estimate([0.3, 0.5, 0.2, -0.4], player, 0.54 + 2 * (0.15 + 0.06 + 0.10), 0.54)

    def test_negative_sharing_is_floored_at_the_independent_variance(self):
        player = unique_ids(3)
        player[1, 0] = player[0, 0]
        est = self.assert_estimate([0.3, -0.5, 0.2], player, 0.38 - 2 * 0.15, 0.38)
        self.assertEqual(est.se, est.se_independent)
        self.assertLess(est.inflation, 1.0)

    def test_ids_need_not_be_dense(self):
        player = unique_ids(3)
        player[1, 0] = player[0, 0]
        sparse = (player * 7_919 + 3).astype(np.uint32)
        e = Stat(0.0, np.array([0.3, 0.5, -0.8]))
        np.testing.assert_allclose(evaluation.estimate(e, sparse), evaluation.estimate(e, player), rtol=1e-14)

    def test_the_interval_is_the_value_plus_or_minus_z_se(self):
        est = evaluation.Estimate(value=1.0, se=0.1, se_independent=0.05, inflation=4.0, n=10)
        lo, hi = est.interval()
        self.assertAlmostEqual(lo, 1.0 - 0.1 * 1.959964, places=6)
        self.assertAlmostEqual(hi, 1.0 + 0.1 * 1.959964, places=6)

    def test_a_player_array_of_the_wrong_shape_raises(self):
        e = Stat(0.0, np.zeros(3))
        for shape in ((3, 9), (2, 10)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                evaluation.estimate(e, np.zeros(shape, dtype=np.int64))


class InfluenceValues(unittest.TestCase):
    def test_ratio_value_and_se_match_the_jackknife(self):
        rng = np.random.default_rng(1)
        b = rng.gamma(4.0, 0.5, 20_000)
        a = 0.3 * b + rng.normal(0.0, 0.5, len(b))
        r = evaluation.ratio(evaluation.mean(a), evaluation.mean(b))
        self.assertAlmostEqual(r.value, a.sum() / b.sum(), places=14)
        leave_one_out = (a.sum() - a) / (b.sum() - b)
        n = len(a)
        se_jackknife = math.sqrt((n - 1) / n * float(np.sum((leave_one_out - leave_one_out.mean()) ** 2)))
        self.assertAlmostEqual(evaluation.estimate(r, unique_ids(n)).se / se_jackknife, 1.0, delta=1e-3)

    def test_slope_value_and_se_match_least_squares_and_its_hc0_variance(self):
        rng = np.random.default_rng(2)
        k = rng.integers(0, 4, 3_000).astype(np.float64)
        d = 0.2 + 0.05 * k + rng.normal(0.0, 0.1 + 0.05 * k)
        x = np.column_stack([np.ones_like(k), k])
        bread = np.linalg.inv(x.T @ x)
        beta = bread @ x.T @ d
        r = d - x @ beta
        hc0 = bread @ (x.T * r ** 2) @ x @ bread
        a, lam = evaluation.slope(d, k)
        np.testing.assert_allclose([a.value, lam.value], beta, rtol=1e-10)
        ids = unique_ids(len(k))
        for i, s in enumerate((a, lam)):
            self.assertAlmostEqual(evaluation.estimate(s, ids).se / math.sqrt(hc0[i, i]), 1.0, places=9)
        self.assertAlmostEqual(float(a.influence @ lam.influence) / len(k) ** 2 / hc0[0, 1], 1.0, places=9)

    def test_slope_recovers_exact_coefficients(self):
        k = np.array([0, 0, 1, 1, 2, 3, 0, 1])
        a, lam = evaluation.slope(0.3 + 0.07 * k, k)
        self.assertAlmostEqual(a.value, 0.3, places=14)
        self.assertAlmostEqual(lam.value, 0.07, places=14)
        np.testing.assert_allclose(np.concatenate([a.influence, lam.influence]), 0.0, atol=1e-14)

    def test_subset_mean_equals_the_mean_and_se_of_the_subset_alone(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=1_000)
        mask = rng.random(1_000) < 0.3
        s = evaluation.subset_mean(x, mask)
        sub = x[mask]
        self.assertAlmostEqual(s.value, float(sub.mean()), places=14)
        np.testing.assert_array_equal(s.influence[~mask], 0.0, "games outside the subset carry no influence")
        self.assertEqual(len(s.influence), 1_000, "influence over all games, so it combines with other Stats")
        se_subset = math.sqrt(float(np.sum((sub - sub.mean()) ** 2))) / len(sub)
        self.assertAlmostEqual(evaluation.estimate(s, unique_ids(1_000)).se / se_subset, 1.0, places=12)

    def test_combine_adds_scaled_values_and_influences(self):
        s = evaluation.combine((2.0, Stat(1.0, np.array([1.0, 2.0]))), (-1.0, Stat(3.0, np.array([0.5, 0.5]))), constant=0.5)
        self.assertAlmostEqual(s.value, -0.5, places=15)
        np.testing.assert_allclose(s.influence, [1.5, 3.5], atol=1e-15)

    def test_calibration_recovers_a_calibrated_and_a_planted_slope(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=100_000)
        q = sigmoid(z)
        for a, b in ((0.0, 1.0), (0.1, 0.8)):
            with self.subTest(a=a, b=b):
                p = sigmoid(a + b * z)
                y = (rng.random(len(z)) < p).astype(np.int8)
                w = p * (1 - p)
                fisher = np.array([[w.sum(), (w * z).sum()], [(w * z).sum(), (w * z * z).sum()]])
                se = np.sqrt(np.diag(np.linalg.inv(fisher)))
                fit_a, fit_b = evaluation.calibration(q, y)
                self.assertLess(abs(fit_a.value - a), 4 * se[0], "intercept within 4 SE")
                self.assertLess(abs(fit_b.value - b), 4 * se[1], "slope within 4 SE")
                se_influence = math.sqrt(float(fit_b.influence @ fit_b.influence)) / len(z)
                self.assertAlmostEqual(se_influence / se[1], 1.0, delta=0.05, msg="sandwich SE near the model SE")


class Metrics(unittest.TestCase):
    def test_wilson_known_values(self):
        for (wins, n), expected in (((50, 100), (0.4038, 0.5962)), ((0, 10), (0.0, 0.2775))):
            with self.subTest(wins=wins, n=n):
                lo, hi = evaluation.wilson(wins, n)
                self.assertAlmostEqual(lo, expected[0], places=4)
                self.assertAlmostEqual(hi, expected[1], places=4)
        self.assertTrue(all(math.isnan(v) for v in evaluation.wilson(0, 0)))

    def test_reliability_bins_are_equal_in_size_and_ordered_by_q(self):
        rng = np.random.default_rng(5)
        q = rng.random(103)
        y = (rng.random(103) < q).astype(np.int8)
        bins = evaluation.reliability(q, y)
        self.assertEqual([b["games"] for b in bins], [6] * 3 + [5] * 17, "103 games in 20 bins")
        means = [b["mean_q"] for b in bins]
        self.assertEqual(means, sorted(means))
        self.assertEqual(round(sum(b["win_rate"] * b["games"] for b in bins)), int(y.sum()))

    def test_reliability_by_hand(self):
        bins = evaluation.reliability(np.array([0.1, 0.9, 0.2, 0.8]), np.array([0, 1, 1, 1]), bins=2)
        self.assertEqual([(b["games"], round(b["mean_q"], 12), b["win_rate"]) for b in bins], [(2, 0.15, 0.5), (2, 0.85, 1.0)])

    def test_spread_by_hand(self):
        q = np.array([0.5, 0.625, 0.25, 0.875, 0.5625])
        s = evaluation.spread(q, np.array([1, 1, 1, 0, 0]))
        self.assertAlmostEqual(s["sigma_q"], statistics.pstdev(q.tolist()), places=14)
        self.assertAlmostEqual(s["a_q"], 0.1625, places=14)
        self.assertEqual(s["f_t"], {0.55: 0.8, 0.60: 0.6, 0.65: 0.4, 0.70: 0.4})
        bands = [(b["from"], b["to"], b["games"], b["favourite_win_rate"]) for b in s["bands"]]
        self.assertEqual(bands[:2], [(0.55, 0.60, 1, 0.0), (0.60, 0.65, 1, 1.0)])
        self.assertEqual(bands[2][2], 0)
        self.assertTrue(math.isnan(bands[2][3]), "an empty band has no win rate")
        self.assertEqual(bands[3], (0.70, None, 2, 0.0))
        self.assertEqual(s["bands"][3]["mean_favourite"], 0.8125)

    def test_accuracy_counts_an_even_forecast_as_half(self):
        self.assertEqual(evaluation.accuracy(np.array([0.5, 0.7, 0.3, 0.6]), np.array([0, 1, 1, 0])), 0.375)

    def test_auc_by_hand_with_ties(self):
        self.assertEqual(evaluation.auc(np.array([0.2, 0.4, 0.4, 0.8]), np.array([0, 1, 0, 1])), 0.875)
        self.assertEqual(evaluation.auc(np.array([0.1, 0.2, 0.7, 0.9]), np.array([0, 0, 1, 1])), 1.0)
        self.assertEqual(evaluation.auc(np.full(6, 0.5), np.array([0, 1, 0, 1, 1, 0])), 0.5)

    def test_auc_equals_the_pairwise_count_on_tied_forecasts(self):
        rng = np.random.default_rng(6)
        q = rng.integers(0, 5, 200) / 4
        y = rng.integers(0, 2, 200)
        pos, neg = q[y == 1], q[y == 0]
        pairs = sum((p > m) + 0.5 * (p == m) for p in pos for m in neg)
        self.assertAlmostEqual(evaluation.auc(q, y), pairs / (len(pos) * len(neg)), places=12)

    def test_bonferroni_z(self):
        self.assertAlmostEqual(evaluation.bonferroni_z(1), 1.959964, places=6)
        self.assertAlmostEqual(evaluation.bonferroni_z(24), 3.08, places=2)
        self.assertAlmostEqual(evaluation.bonferroni_z(25), 3.090232, places=6)


class LeakBracket(unittest.TestCase):
    def test_rho_range_at_two_percent(self):
        lo, hi = evaluation.rho_range(0.02)
        self.assertAlmostEqual(lo, 0.8337, places=4)
        self.assertAlmostEqual(hi, 1.0204, places=4)

    def test_values_and_influences_follow_the_formulas(self):
        lo, hi = 0.98 ** 9, 1 / 0.98

        def bracket(sp, ss, g):
            leak_high, leak_low = 10 * (sp / lo - ss / hi), 10 * (sp / hi - ss / lo)
            return {"leak_high": leak_high, "leak_low": leak_low, "r_low": 1 - leak_high / g, "r_high": 1 - leak_low / g}

        v = np.array([0.06e-3, 0.02e-3, 3.6e-3])
        e = np.random.default_rng(7).normal(0.0, 1e-4, (3, 6))
        b = evaluation.leak_bracket(*(Stat(float(x), row) for x, row in zip(v, e)), share=0.02)
        self.assertEqual((b["label"], b["share"]), ("extrapolated", 0.02))
        self.assertAlmostEqual(b["rho_min"], lo, places=15)
        self.assertAlmostEqual(b["rho_max"], hi, places=15)
        h = 1e-4
        for name, expected in bracket(*v).items():
            with self.subTest(quantity=name):
                self.assertAlmostEqual(b[name].value, expected, places=14)
                numeric = [(bracket(*(v + h * e[:, i]))[name] - bracket(*(v - h * e[:, i]))[name]) / (2 * h) for i in range(6)]
                np.testing.assert_allclose(b[name].influence, numeric, rtol=1e-6, atol=1e-15)
        self.assertLess(b["r_low"].value, b["r_high"].value)

    def test_the_ends_are_the_extremes_over_the_rho_square_whatever_the_slopes_signs(self):
        lo, hi = evaluation.rho_range(0.02)
        zero = np.zeros(3)
        for sp, ss in ((0.0, -1e-5), (-2e-5, 5e-5), (-2e-5, -1e-5), (3e-5, 1e-5)):
            with self.subTest(slope_pair=sp, slope_strength=ss):
                corners = [10 * (sp / a - ss / b) for a in (lo, hi) for b in (lo, hi)]
                bracket = evaluation.leak_bracket(Stat(sp, zero), Stat(ss, zero), Stat(3.6e-3, zero))
                self.assertAlmostEqual(bracket["leak_low"].value, min(corners), places=15)
                self.assertAlmostEqual(bracket["leak_high"].value, max(corners), places=15)
                self.assertLessEqual(bracket["r_low"].value, bracket["r_high"].value)


class LeakageChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8)
        self.n = 40_000
        self.y = rng.integers(0, 2, self.n).astype(np.int8)
        self.mask = rng.random(self.n) < 0.5
        self.rowid = np.arange(1, self.n + 1) * 3

    def test_relabelled_keeps_every_outcome_outside_the_mask(self):
        out = evaluation.relabelled(self.y, self.mask, self.rowid, key=11)
        self.assertEqual(out.dtype, np.int8)
        np.testing.assert_array_equal(out[~self.mask], self.y[~self.mask])
        self.assertTrue(set(np.unique(out).tolist()) <= {0, 1})

    def test_relabelled_is_a_keyed_coin_flip_inside_the_mask(self):
        out = evaluation.relabelled(self.y, self.mask, self.rowid, key=11)
        np.testing.assert_array_equal(out, evaluation.relabelled(self.y, self.mask, self.rowid, key=11), "deterministic")
        tol = 4 * 0.5 / math.sqrt(self.mask.sum())
        self.assertLess(abs(out[self.mask].mean() - 0.5), tol, "about half are wins")
        self.assertLess(abs((out != self.y)[self.mask].mean() - 0.5), tol, "about half change, so it is not a flip")
        zeros, ones = np.zeros_like(self.y), np.ones_like(self.y)
        np.testing.assert_array_equal(evaluation.relabelled(zeros, self.mask, self.rowid, 11)[self.mask],
                                      evaluation.relabelled(ones, self.mask, self.rowid, 11)[self.mask],
                                      "the new outcome does not depend on the old one")
        other = evaluation.relabelled(self.y, self.mask, self.rowid, key=12)
        self.assertGreater((other != out)[self.mask].mean(), 0.4, "another key gives other outcomes")

    def test_permuted_shuffles_only_within_each_group(self):
        groups = np.random.default_rng(9).integers(0, 5, 3_000)
        values = np.arange(3_000)
        rowid = np.arange(3_000) * 7 + 1
        out = evaluation.permuted(values, groups, rowid, key=5)
        for g in range(5):
            with self.subTest(group=g):
                np.testing.assert_array_equal(np.sort(out[groups == g]), values[groups == g], "the same values, reordered")
        np.testing.assert_array_equal(out, evaluation.permuted(values, groups, rowid, key=5), "deterministic")
        self.assertGreater((out != values).mean(), 0.9, "the order changes")
        self.assertGreater((evaluation.permuted(values, groups, rowid, key=6) != out).mean(), 0.9, "another key, another order")

    def test_swap_violation(self):
        context = np.array([0.1, -0.2, 0.05])
        draft = np.array([0.4, -0.3, 0.0])
        self.assertLess(evaluation.swap_violation(context + draft, context - draft, context), 1e-15, "an antisymmetric model")
        broken = context - draft
        broken[1] += 0.25
        self.assertAlmostEqual(evaluation.swap_violation(context + draft, broken, context), 0.25, places=14)


class TestLog(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        d = Path(self._tmp.name)
        self.log, self.plan = d / "test_log.jsonl", d / "test_plan.json"
        self.plan.write_text(json.dumps({"evaluations": [{"id": "primary"}, {"id": "leave_players_out"}]}), encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def entry(self, plan_id: str) -> dict:
        return {"plan_id": plan_id, "config_sha256": "c" * 64, "code": "abc123", "manifests": {"p0": "m" * 64},
                "result": {"delta_e3": 3.1}}

    def three_records(self) -> list[bytes]:
        for plan_id in ("primary", "an unplanned look", "leave_players_out"):
            evaluation.log_test_evaluation(self.log, self.plan, **self.entry(plan_id))
        return self.log.read_bytes().splitlines()

    def write(self, lines: list[bytes]) -> None:
        self.log.write_bytes(b"".join(line + b"\n" for line in lines))

    def test_a_missing_log_has_no_records(self):
        self.assertEqual(evaluation.read_test_log(self.log), [])

    def test_records_are_numbered_marked_planned_or_exploratory_and_chained(self):
        returned = [evaluation.log_test_evaluation(self.log, self.plan, **self.entry(p))
                    for p in ("primary", "an unplanned look", "leave_players_out")]
        records = evaluation.read_test_log(self.log)
        self.assertEqual(records, returned, "what was appended reads back")
        self.assertEqual([r["index"] for r in records], [0, 1, 2])
        self.assertEqual([r["planned"] for r in records], [True, False, True], "a plan_id outside the plan is exploratory")
        lines = self.log.read_bytes().splitlines()
        self.assertEqual([r["prev"] for r in records], ["0" * 64] + [hashlib.sha256(line).hexdigest() for line in lines[:-1]])
        for field in LOG_FIELDS:
            self.assertEqual(records[0][field], self.entry("primary")[field])

    def test_a_missing_field_raises_and_writes_nothing(self):
        for field in LOG_FIELDS:
            entry = self.entry("primary")
            del entry[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                evaluation.log_test_evaluation(self.log, self.plan, **entry)
        self.assertFalse(self.log.exists())

    def test_an_edited_removed_or_reordered_line_is_detected(self):
        lines = self.three_records()
        tampered = {"edited first": [lines[0].replace(b"3.1", b"9.9"), *lines[1:]], "removed first": lines[1:],
                    "removed middle": [lines[0], lines[2]], "reordered": [lines[1], lines[0], lines[2]]}
        for name, changed in tampered.items():
            with self.subTest(tamper=name):
                self.assertNotEqual(changed, lines)
                self.write(changed)
                with self.assertRaises(ValueError):
                    evaluation.read_test_log(self.log)
                with self.assertRaises(ValueError, msg="nothing is appended to a broken log"):
                    evaluation.log_test_evaluation(self.log, self.plan, **self.entry("primary"))

    def test_an_anchor_catches_an_edited_or_removed_last_line(self):
        lines = self.three_records()
        anchor = evaluation.head(self.log)
        self.assertEqual(anchor, {2: hashlib.sha256(lines[2]).hexdigest()})
        self.assertEqual(len(evaluation.read_test_log(self.log, json.loads(json.dumps(anchor)))), 3,
                         "an anchor that went through a JSON result row still matches")
        tampered = {"edited last": [*lines[:2], lines[2].replace(b"3.1", b"9.9")], "removed last": lines[:2]}
        for name, changed in tampered.items():
            with self.subTest(tamper=name):
                self.write(changed)
                self.assertEqual(len(evaluation.read_test_log(self.log)), len(changed),
                                 "without an anchor the chain cannot see a change to the last line")
                with self.assertRaises(ValueError, msg="the anchor held outside the log catches it"):
                    evaluation.read_test_log(self.log, anchor)


class VarianceCheck(unittest.TestCase):
    """The clustered intervals' coverage on synthetic worlds, in scripts/q1_3/variance_check.py's fast
    configuration. Its docstring defines the worlds and the five scenarios."""

    @classmethod
    def setUpClass(cls):
        cls.r = variance_check.run(variance_check.FAST)
        cls.s = {x["name"]: x for x in cls.r["scenarios"]}
        nominal = variance_check.NOMINAL
        cls.nominal, cls.tol = nominal, 4 * math.sqrt(nominal * (1 - nominal) / variance_check.FAST.replicates)

    def test_the_worlds_share_ids_and_cluster(self):
        for name, w in self.r["worlds"].items():
            with self.subTest(world=name):
                self.assertGreaterEqual(w["max_games_per_id"], 100, "some ids hold hundreds of games")
        self.assertGreater(self.r["worlds"]["duo"]["game_pairs_sharing_a_duo"], 0)
        self.assertTrue(1.5 <= self.s["b"]["design_effect"] <= 3.0, "player effects inflate the variance 1.5 to 3 times")

    def test_clustered_intervals_cover_about_95_percent(self):
        for name in "abde":
            with self.subTest(scenario=name):
                self.assertLess(abs(self.s[name]["clustered"]["coverage"] - self.nominal), self.tol)
        self.assertGreater(self.s["c"]["clustered"]["coverage"], self.nominal - self.tol,
                           "with duos the double count of shared pairs errs wide, never narrow")

    def test_independent_intervals_cover_only_without_player_effects(self):
        self.assertLess(abs(self.s["a"]["independent"]["coverage"] - self.nominal), self.tol)
        self.assertLess(self.s["b"]["independent"]["coverage"], self.nominal - self.tol, "under-covers with player effects")

    def test_the_truth_is_far_more_precise_than_the_estimates(self):
        for name, x in self.s.items():
            with self.subTest(scenario=name):
                self.assertLess(x["truth_mc_se_in_sd"], 0.1, "Monte Carlo error of the truth, in SDs of the estimates")

    def test_the_experiment_is_deterministic_by_seed(self):
        tiny = variance_check.FAST._replace(games=300, players=300, replicates=5, truth_games=20_000)
        self.assertEqual(variance_check.run(tiny), variance_check.run(tiny))
        self.assertNotEqual(variance_check.run(tiny)["scenarios"], variance_check.run(tiny._replace(seed=1))["scenarios"])


if __name__ == "__main__":
    unittest.main()
