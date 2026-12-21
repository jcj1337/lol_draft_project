"""The offset analysis and the candidate model (scripts/q1_4/m5_engine.py) on simulated drafts with a known cause for the
offset, and the candidate's manifest read by the engine. The rules come from docs/research/Q1.4_engine_model.md."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.q1_4 import m5_engine
from scripts.q1_4.m5_engine import BLOCKS, COLUMN_BLOCK
from src.engine import artifact, value
from src.evaluation import sigmoid
from src.logistic import GROUPS
from tests.test_engine_artifact import K, P, by_hand
from tests.test_engine_artifact import parts as random_artifact

MID = GROUPS.index((2, 2, True))


def drafts(rng, n):
    return np.argsort(rng.random((n, K)), axis=1)[:, :10], rng.integers(0, P, n)


def model(seed=0):
    manifest, arrays = random_artifact(seed)
    return manifest, arrays, arrays["strength"].astype(np.float32).astype(np.float64), arrays["pairs"].astype(np.float64)


def players(n):
    return np.arange(10 * n).reshape(n, 10)


def counterpicked(rng, n, T):
    """Drafts in which red's mid is the better of two champions against blue's mid, and nobody else reacts to anything."""
    c, p = drafts(rng, n)
    spare = np.array([rng.choice(np.setdiff1d(np.arange(K), row)) for row in c])
    better = T[MID][c[:, 2], spare] < T[MID][c[:, 2], c[:, 7]]
    c[better, 7] = spare[better]
    return c, p


class Contributions(unittest.TestCase):
    def test_the_parts_add_up_to_the_model_s_draft_part(self):
        _, arrays, S, T = model()
        c, p = drafts(np.random.default_rng(1), 50)
        got = m5_engine.parts(S, T, c, p).sum(1)
        np.testing.assert_allclose(got, [by_hand(arrays, list(row), q, 0.0, 1.0) for row, q in zip(c, p)], atol=1e-12)

    def test_swapping_the_teams_negates_every_part(self):
        _, _, S, T = model()
        c, p = drafts(np.random.default_rng(2), 50)
        np.testing.assert_allclose(m5_engine.parts(S, T, np.roll(c, 5, axis=1), p), -m5_engine.parts(S, T, c, p), atol=1e-12)

    def test_probability_contributions_add_up_to_the_exact_change(self):
        rng = np.random.default_rng(3)
        base, x = rng.normal(0, 0.5, 200), rng.normal(0, 1.0, (200, 4))
        x[:3] = 0.0
        d = x.sum(1)
        got = (x * m5_engine.per_log_odds(base, d)[:, None]).sum(1)
        np.testing.assert_allclose(got, sigmoid(base + d) - sigmoid(base), atol=1e-12)


class Offset(unittest.TestCase):
    """Outcomes follow an antisymmetric model plus a blue advantage, and red answers blue's mid pick. The baseline is blue's
    average win rate, so the forecast must fall short, by an amount the drafts alone predict."""

    @classmethod
    def setUpClass(cls):
        rng, n = np.random.default_rng(4), 40_000
        _, _, S, T = model()
        T *= 4
        cls.T = T
        cls.c, cls.p = counterpicked(rng, n, T)
        cls.x = m5_engine.parts(S, T, cls.c, cls.p)
        cls.truth = 0.1
        cls.y = (rng.random(n) < sigmoid(cls.truth + cls.x.sum(1))).astype(float)
        rate = cls.y.mean()
        cls.base = np.full(n, np.log(rate / (1 - rate)))
        cls.player = players(n)

    def test_the_offset_is_predicted_without_an_outcome_and_restores_the_true_advantage(self):
        r = m5_engine.explained(self.base, self.x, self.y, self.player)
        self.assertLess(r["parts"]["lane"]["log_odds"]["high"], 0)
        self.assertGreater(r["offset"]["fitted"]["low"], 0)
        self.assertAlmostEqual(r["offset"]["predicted"]["value"], r["offset"]["fitted"]["value"], places=8, msg="the baseline is these games' own rate")
        self.assertAlmostEqual(self.base[0] + r["offset"]["fitted"]["value"], self.truth, delta=0.03)
        self.assertAlmostEqual(r["mean_corrected"], self.y.mean(), places=9)
        parts = sum(r["parts"][b]["probability"]["value"] for b in BLOCKS)
        self.assertAlmostEqual(parts, r["mean_forecast"] - r["mean_baseline"], places=12)

    def test_the_reaction_is_found_in_the_table_that_has_one(self):
        zero = np.zeros(len(self.y), dtype=np.intp)
        e = m5_engine.sources_of_enemy_part(self.T, self.c, zero, self.x, self.player)
        rows = dict(zip([g for g, (_, _, enemy) in enumerate(GROUPS) if enemy], e["tables"]))
        self.assertLess(rows[MID]["reaction"]["high"], 0)
        top = rows[GROUPS.index((0, 0, True))]["reaction"]
        self.assertLess(abs(top["value"]), 4 * top["se"])
        self.assertAlmostEqual(e["reaction"]["value"] + e["side preferences"]["value"], e["total"]["value"], places=12)

    def test_the_true_model_has_multipliers_of_one(self):
        for name, m in m5_engine.multipliers(self.base, self.x, self.y, self.player).items():
            if name != "constant":
                self.assertLess(abs(m["value"] - 1), 4 * m["se"], name)

    def test_groups_are_compared_with_their_own_prediction(self):
        r = m5_engine.by_code(self.p, ["a", "b", "no games"], self.base, self.x.sum(1), self.y, self.player, 0.0)
        self.assertEqual([row["games"] for row in r["rows"]], np.bincount(self.p).tolist())
        self.assertLess(r["spread"]["one constant"]["p"], 1e-6, "0 is the wrong constant here")
        self.assertEqual([s["df"] for s in r["spread"].values()], [1, 2], "the constant is fitted on these games, the predictions are not")

    def test_independent_picks_give_no_reaction_and_side_preferences_are_kept_apart(self):
        rng, n = np.random.default_rng(5), 60_000
        c, _ = drafts(rng, n)
        c[:, 2], c[:, 7] = rng.integers(0, 3, n), rng.integers(3, 6, n)
        u = m5_engine.reaction(self.T, c, np.zeros(n, dtype=np.intp), MID)
        t = self.T[MID][c[:, 2], c[:, 7]]
        self.assertGreater(abs(t.mean()), 0.01, "the sides pick different champions, so the average matchup is not even")
        self.assertLess(abs(u.mean()), 4 * u.std() / np.sqrt(n))


class LaneAnswers(unittest.TestCase):
    def test_red_s_answers_are_counted_from_its_side(self):
        T = np.zeros((len(GROUPS), K, K))
        T[0, 1, 2], T[0, 2, 1] = 0.3, -0.3
        rows = [(2, 1)] * 6 + [(1, 2)] * 2 + [(2, 3)] * 2 + [(3, 2)] * 2
        c = np.array([[blue, 5, 6, 7, 8, red, 9, 10, 11, 12] for blue, red in rows])
        r = m5_engine.lane_answers(T, c, [f"c{i}" for i in range(K)])
        self.assertEqual((r["lanes"][0]["red_better"], r["lanes"][0]["blue_better"]), (6 / 12, 2 / 12))
        self.assertAlmostEqual(r["lanes"][0]["asymmetry"], ((6 - 2) ** 2 / 8 + 0) / 2, msg="{1, 2} is 6 to 2, {2, 3} is 2 to 2")
        self.assertEqual(len(r["top_answers"]), 1, "one matchup favours red on balance")
        a = r["top_answers"][0]
        self.assertEqual((a["champion"], a["into"], a["red_games"], a["blue_games"]), ("c1", "c2", 6, 2))
        self.assertAlmostEqual(a["red_rate"], 6 / 8, msg="blue had c2 in eight games")
        self.assertAlmostEqual(a["blue_rate"], 2 / 4, msg="red had c2 in four games")
        self.assertAlmostEqual(a["average_contribution"], 0.3 * (2 - 6) / 12)


class Candidate(unittest.TestCase):
    def test_constants_come_from_the_other_half(self):
        rng, n = np.random.default_rng(6), 20_000
        base, d = rng.normal(0, 0.05, n), rng.normal(0, 0.4, n)
        y = (rng.random(n) < sigmoid(base + 0.2 + 0.8 * d)).astype(float)
        half = m5_engine.splits.unit(np.arange(n), m5_engine.CALIBRATION_KEY) < 0.5
        z, fit = m5_engine.crossfit(base, d, y, True, True)
        for name, m in (("fitted on A", half), ("fitted on B", ~half)):
            f = fit[name]
            np.testing.assert_allclose(z[~m], (base + f["intercept"] + f["slope"] * d)[~m], atol=1e-12)
            changed = np.where(m, y, 1 - y)
            self.assertEqual(m5_engine.crossfit(base, d, changed, True, True)[1][name], f, "the other half's outcomes do not enter")
        self.assertAlmostEqual(fit["in sample"]["intercept"], 0.2, delta=0.06)
        self.assertAlmostEqual(fit["in sample"]["slope"], 0.8, delta=0.15)
        same, none = m5_engine.crossfit(base, d, y, False, False)
        np.testing.assert_array_equal(same, base + d)
        self.assertEqual(none["in sample"], {"intercept": 0.0, "slope": 1.0})

    def test_the_engine_scores_the_candidate_from_its_corrected_baseline(self):
        manifest, arrays, _, _ = model()
        with tempfile.TemporaryDirectory() as tmp:
            parent = artifact.load(artifact.save(Path(tmp), manifest, arrays, {}))
            m = m5_engine.candidate_manifest(parent.manifest, 0.03, 1.0, {}, {}, 100)
            m["version"] = "candidate"
            made = {"strength": parent.strength, "pairs": parent.shared, "strength_support": parent.strength_support, "support": parent.support}
            got = value.PairwiseModel(artifact.load(artifact.save(Path(tmp), m, made, {})))
            again = artifact.load(Path(tmp) / "test-1").manifest
        self.assertEqual(again, parent.manifest)
        c, p = drafts(np.random.default_rng(7), 20)
        for row, q in zip(c, p):
            d = value.Draft(tuple(int(v) for v in row), int(q), 0)
            self.assertAlmostEqual(got.log_odds(d), by_hand({**arrays, "pairs": arrays["shared"]}, list(row), q, 0.02 + 0.03, 1.0), places=12)
            terms = got.terms(d)
            self.assertAlmostEqual(sum(t.value for t in terms), got.log_odds(d), places=12)
            self.assertAlmostEqual(terms[0].value, 0.05, places=12)
            self.assertTrue(all(t.shared is None for t in terms))
        self.assertAlmostEqual(got.baseline(None), 0.01 + 0.03, places=12)
        self.assertEqual(m["baseline"]["empirical_log_odds_by_server"], [0.02, -0.01])
        self.assertEqual((m["derived_from"]["version"], m["derived_from"]["refitted"]), ("test-1", False))

    def test_every_column_belongs_to_one_block(self):
        self.assertEqual({b: int((COLUMN_BLOCK == b).sum()) for b in BLOCKS}, {"strength": 5, "ally": 10, "lane": 5, "cross_role": 10})


if __name__ == "__main__":
    unittest.main()
