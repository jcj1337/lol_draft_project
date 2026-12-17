"""The leave-players-out readout on small synthetic worlds whose leak is known (stage 1.3,
scripts/q1_3/synthetic.py): no slope where nothing leaks, a significant slope and brackets that hold
the truth where edges are strong, and the two leakage safeguards of Q1.3 §7 with the planted leaks
they must catch. Fixed seeds, numpy and the standard library only."""
import unittest

from scripts.q1_3.synthetic import SCENARIOS, Size, safeguards, study

SMALL = Size(games=300_000, fresh=15_000, players=3_000, seeds=1)
# Strong edges on a light activity tail. With the full run's heavy tail, a world this small leaves the
# slope at the mercy of which few heavy players the 2% reservation happens to draw.
STRONG = SCENARIOS["strong"]._replace(tau=1.0, activity_sd=0.7)


class NullWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = study("null", SCENARIOS["null"], 0, SMALL, with_leverage=False)
        cls.o = cls.r["shares"]["0.02"]

    def test_nothing_leaks(self):
        for fam in ("S", "SP"):
            self.assertEqual(self.r["truth"][fam]["twin"]["value"], 0.0, fam)

    def test_no_significant_slope(self):
        for fam in ("S", "SP"):
            lam = self.o["families"][fam]["lambda"]
            self.assertLess(lam["low"], 0.0, fam)
            self.assertGreater(lam["high"], 0.0, fam)

    def test_widened_bracket_contains_no_leak(self):
        lo, hi = self.o["pair"]["leak_widened"]
        self.assertLess(lo, 0.0)
        self.assertGreater(hi, 0.0)
        lo, hi = self.o["pair"]["r_widened"]
        self.assertLess(lo, 1.0)
        self.assertGreater(hi, 1.0)


class StrongEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = study("strong", STRONG, 0, SMALL, with_leverage=False)
        cls.o = cls.r["shares"]["0.02"]

    def test_the_world_leaks(self):
        self.assertGreater(self.r["truth"]["S"]["twin"]["value"], 1e-3)

    def test_strength_slope_is_significantly_positive(self):
        self.assertGreater(self.o["families"]["S"]["lambda"]["low"], 0.0)

    def test_truth_inside_widened_brackets(self):
        strength = self.o["families"]["S"]["leak"]["twin"]
        self.assertLessEqual(strength["widened"][0], self.r["truth"]["S"]["twin"]["value"])
        self.assertGreaterEqual(strength["widened"][1], self.r["truth"]["S"]["twin"]["value"])
        lo, hi = self.o["pair"]["leak_widened"]
        self.assertLessEqual(lo, self.r["truth"]["pair"]["twin"]["leak"])
        self.assertGreaterEqual(hi, self.r["truth"]["pair"]["twin"]["leak"])


class Safeguards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = safeguards(SCENARIOS["moderate"], 0, Size(games=100_000, fresh=5_000, players=3_000, seeds=1))

    def test_invariance_holds_bit_for_bit(self):
        clean = [x for x in self.g["invariance"] if not x["planted_leak"]]
        self.assertEqual({x["design"] for x in clean}, {"primary", "leave_players_out"})
        for x in clean:
            self.assertTrue(x["identical"], x["design"])
            self.assertEqual(x["games_changed"], 0, x["design"])

    def test_planted_leak_breaks_invariance(self):
        planted = [x for x in self.g["invariance"] if x["planted_leak"]]
        self.assertEqual(len(planted), 2)
        for x in planted:
            self.assertFalse(x["identical"], x["design"])
            self.assertGreater(x["max_abs_change"], 0.0, x["design"])

    def test_permutation_test_passes_on_the_test_fold(self):
        rows = [x for x in self.g["permutation"] if x["labels"] == "permuted" and x["scored_on"] == "test"]
        self.assertEqual({x["family"] for x in rows}, {"S", "SP"})
        for x in rows:
            self.assertLess(x["upper"], self.g["bound"], x["family"])

    def test_planted_evaluation_bug_fails_the_permutation_test(self):
        rows = [x for x in self.g["permutation"] if x["scored_on"] != "test"]
        self.assertEqual({x["family"] for x in rows}, {"S", "SP"})
        for x in rows:
            self.assertGreaterEqual(x["upper"], self.g["bound"], x["family"])

    def test_hard_checks_agree(self):
        self.assertTrue(all(h["ok"] for h in self.g["hard"]))


if __name__ == "__main__":
    unittest.main()
