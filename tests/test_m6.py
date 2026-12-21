"""M6 without torch: the numpy networks (src/transformer.py), the rules of docs/research/Q1.4_M6.md §6, the composition probe, the
split of a network into pairs and the rest, and the GPU time meter. The torch cases of tests/m6_torch_cases.py run in a child process with CUDA hidden."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.q1_4 import m5_guard, m6, m6_eval, m6_torch
from src import evaluation, logistic, transformer
from src.logistic import Layout
from src.transformer import Spec

REPO = Path(__file__).resolve().parents[1]
SMALL = Spec(champions=30, patches=3, dim=16, layers=2, heads=4, ffn=32)


def drafts(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(SMALL.champions)[:10] for _ in range(n)]), rng.integers(0, SMALL.patches, n)


def random_network(mixer: str) -> tuple[Spec, dict]:
    spec, rng = SMALL._replace(mixer=mixer), np.random.default_rng(3)
    return spec, {k: v.astype(np.float64) + rng.normal(0, 0.2, v.shape) for k, v in transformer.init(spec, 1).items()}


class Networks(unittest.TestCase):
    def test_swapping_the_teams_negates_the_effect(self):
        champ, patch = drafts(400, 0)
        for mixer in transformer.MIXERS:
            with self.subTest(mixer=mixer):
                spec, p = random_network(mixer)
                f = transformer.forward(spec, p, champ, patch)
                self.assertGreater(f.std(), 0.1)
                np.testing.assert_allclose(transformer.forward(spec, p, np.roll(champ, 5, 1), patch), -f, atol=1e-12)

    def test_an_untrained_network_adds_exactly_nothing(self):
        champ, patch = drafts(50, 1)
        for mixer in transformer.MIXERS:
            spec = SMALL._replace(mixer=mixer)
            np.testing.assert_array_equal(transformer.forward(spec, transformer.init(spec, 5), champ, patch), 0.0)

    def third_difference(self, mixer: str, slots: tuple[int, int, int]) -> float:
        """The inclusion-exclusion sum over replacing the champions of three slots, zero for any sum of singles and pairs."""
        spec, p = random_network(mixer)
        champ, patch = drafts(100, 2)
        spare = np.array([[c for c in range(SMALL.champions) if c not in row][:3] for row in champ])
        total = np.zeros(len(champ))
        for bits in range(8):
            c = champ.copy()
            for k, s in enumerate(slots):
                if bits >> k & 1:
                    c[:, s] = spare[:, k]
            total += (-1) ** bin(bits).count("1") * transformer.forward(spec, p, c, patch)
        return float(np.abs(total).max())

    def test_the_pair_control_has_no_effect_beyond_pairs_and_attention_has(self):
        for slots in ((0, 1, 2), (0, 5, 7), (3, 4, 9)):
            with self.subTest(slots=slots):
                self.assertLess(self.third_difference("pairs", slots), 1e-11)
                self.assertGreater(self.third_difference("attention", slots), 1e-3)

    def test_an_invalid_specification_is_refused(self):
        for bad in (SMALL._replace(mixer="none"), SMALL._replace(heads=3), SMALL._replace(dim=18)):
            with self.assertRaises(ValueError):
                transformer.init(bad, 0)


class Rules(unittest.TestCase):
    def test_choose_takes_the_smallest_batch_near_the_best_of_the_fastest_precision(self):
        speeds = {(1, "fp32"): 40, (2, "fp32"): 90, (4, "fp32"): 100, (1, "bf16"): 70, (2, "bf16"): 119, (4, "bf16"): 140}
        self.assertEqual(m6.choose(speeds), {"precision": "bf16", "batch": 2})
        speeds.update({(1, "bf16"): 50, (2, "bf16"): 80, (4, "bf16"): 104})
        self.assertEqual(m6.choose(speeds), {"precision": "fp32", "batch": 2}, "a 4% gain does not justify lower precision")

    def stats(self, *values: float) -> tuple[list[evaluation.Stat], np.ndarray]:
        n = 4_000
        noise = np.random.default_rng(0).normal(0, 1e-3, (len(values), n))
        return [evaluation.mean(v + e - e.mean()) for v, e in zip(values, noise)], np.arange(10 * n).reshape(n, 10)

    def test_projection_lets_each_further_doubling_add_more(self):
        (small, large), player = self.stats(1e-4, 3e-4)
        p = m6_eval.projection(small, large, 2.0, player)
        self.assertAlmostEqual(p["projected"]["value"], 3e-4 + (1.5 + 2.25) * 2e-4, places=9)
        self.assertGreater(p["projected"]["se"], 4 * evaluation.estimate(large, player).se, "the error of the increase counts too")
        self.assertEqual(p["high"], p["projected"]["high"])

    def test_a_falling_curve_is_judged_by_its_last_point(self):
        (small, large), player = self.stats(5e-4, 1e-4)
        self.assertAlmostEqual(m6_eval.projection(small, large, 2.0, player)["high"], evaluation.estimate(large, player).interval()[1], places=12)

    def test_a_model_proceeds_only_if_it_could_reach_epsilon_and_carries_signal(self):
        reach, short = {"high": 2.0e-4}, {"high": 1.9e-4}
        self.assertTrue(m6_eval.proceeds(reach, {"low": 0.01}))
        self.assertTrue(m6_eval.proceeds(reach, None))
        self.assertFalse(m6_eval.proceeds(reach, {"low": 0.0}))
        self.assertFalse(m6_eval.proceeds(short, {"low": 0.5}))

    def test_pilot_names_give_distinct_files_and_no_pilot_is_full_scale(self):
        self.assertEqual(len({m6.slug(n) for n in m6.RUNS}), len(m6.RUNS))
        self.assertLessEqual(max(r.games for r in m6.RUNS.values()), 2_000_000)


class Composition(unittest.TestCase):
    CHAMPIONS = [{"key": k, "name": k} for k in ("Garen", "Darius", "Camille", "Caitlyn", "Draven", "Ahri", "Annie", "Azir", "Brand", "Braum", "Nobody")]

    def test_counts_of_a_label_per_team(self):
        champ = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
        flags, unlabelled = m6_eval.champion_flags(self.CHAMPIONS)
        x = m6_eval.composition_features(champ, flags)
        row = {(k, label): x[0, 5 * i + k - 1] for i, (_, label) in enumerate(m6_eval.LABELS) for k in range(1, 6)}
        self.assertEqual(unlabelled, ["Nobody"])
        self.assertEqual((row[5, "ad"], row[5, "ap"]), (1, -1), "blue is all physical damage and red all magic")
        self.assertEqual((row[4, "ad"], row[1, "ap"]), (0, 0))
        self.assertEqual((row[3, "bruiser"], row[2, "marksman"], row[1, "engage"], row[3, "melee"], row[1, "melee"]), (1, 1, -1, 1, -1))
        np.testing.assert_array_equal(m6_eval.composition_features(np.roll(champ, 5, 1), flags), -x)

    def test_the_reduced_probe_holds_counts_and_their_squares(self):
        x = np.array([[0, 0, 1, 0, 0, -1, 0, 0, 0, 0]])
        np.testing.assert_array_equal(x @ m6_eval.pair_counts(2), [[3, 9, -1, -1]])

    def test_the_probe_recovers_a_planted_effect(self):
        rng = np.random.default_rng(0)
        x = rng.integers(-1, 2, (40_000, 3)).astype(np.int8)
        z = 0.2 + x @ np.array([0.5, 0.0, -0.3])
        y = (rng.random(len(z)) < 1 / (1 + np.exp(-z))).astype(float)
        np.testing.assert_allclose(m6_eval.ridge_newton(lambda part: x[part], np.full(len(z), 0.2), y, 1.0), [0.5, 0.0, -0.3], atol=0.05)


class BeyondPairs(unittest.TestCase):
    LAYOUT = Layout(2, 20)

    def setUp(self):
        rng = np.random.default_rng(1)
        self.champ = np.concatenate([2 * r + rng.integers(0, 2, (30_000, 1)) for r in range(5)] + [10 + 2 * r + rng.integers(0, 2, (30_000, 1)) for r in range(5)], 1)
        self.patch = rng.integers(0, 2, 30_000)
        theta = rng.normal(0, 0.2, self.LAYOUT.size)
        self.pairs = logistic.logits(self.LAYOUT, logistic.MODELS["LR3"], theta, self.champ, self.patch, np.zeros(30_000))
        s = 1.0 - 2.0 * (self.champ % 2)
        self.triple = 0.3 * s[:, 0] * s[:, 1] * s[:, 2]

    def rest(self, f: np.ndarray) -> np.ndarray:
        theta, record = m6_eval.pair_projection(self.LAYOUT, self.champ, self.patch, f, ridge=1e-3, tolerance=1e-12, threads=1)
        self.assertTrue(record["converged"])
        return f - logistic.logits(self.LAYOUT, logistic.MODELS["LR3"], theta, self.champ, self.patch, np.zeros(len(f)))

    def test_nothing_is_left_of_a_sum_of_strengths_and_pairs(self):
        self.assertGreater(self.pairs.std(), 0.3)
        self.assertLess(np.abs(self.rest(self.pairs)).max(), 1e-3)

    def test_a_three_champion_effect_is_left_whole(self):
        rest = self.rest(self.pairs + self.triple)
        self.assertLess(np.abs(rest - self.triple).std(), 0.02)


class Budget(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path, self.now = Path(self.dir.name) / "budget.json", 0.0

    def meter(self, limit: float = 100.0) -> m6_torch.Meter:
        return m6_torch.Meter(self.path, limit, "test", clock=lambda: self.now)

    def spend(self, seconds: float) -> None:
        with self.meter():
            self.now += seconds

    def test_sessions_add_up_across_processes_and_the_limit_stops_them(self):
        self.spend(60)
        self.assertAlmostEqual(self.meter().used(), 60)
        with self.assertRaises(m6_torch.BudgetSpent), self.meter() as m:
            self.now += 30
            m.check()
            self.now += 11
            m.check()
        self.assertAlmostEqual(self.meter().used(), 101)
        with self.assertRaises(m6_torch.BudgetSpent):
            self.meter().__enter__()
        self.assertTrue(issubclass(m6_torch.BudgetSpent, m5_guard.Interrupt), "a spent budget saves a fit's checkpoint as a pause does")

    def test_a_process_that_dies_is_still_charged(self):
        m = self.meter().__enter__()
        self.now += 40
        m.check()
        self.assertGreaterEqual(self.meter().used(), 40)
        self.spend(10)
        self.assertGreaterEqual(self.meter().used(), 50)


class Torch(unittest.TestCase):
    def test_importing_the_modules_never_imports_torch(self):
        code = "import sys; from scripts.q1_4 import m6, m6_eval, m6_torch; from src import transformer; sys.exit('torch' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=REPO).returncode, 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_every_torch_case_passes_in_a_child_process(self):
        r = subprocess.run([sys.executable, "-m", "unittest", "-v", "tests.m6_torch_cases"], cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main()
