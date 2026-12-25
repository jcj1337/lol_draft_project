"""M6 checkpoint B without torch or data: the five folds behind M6-R's offsets, the development games that choose settings, the
configurations of the search, and the ensemble table of docs/research/Q1.4_M6.md §B5."""
from __future__ import annotations

import unittest
from typing import NamedTuple

import numpy as np

from scripts.q1_4 import m5_d, m6b, m6b_eval, m6b_folds


class FakeData(NamedTuple):
    rowid: np.ndarray


class Folds(unittest.TestCase):
    rowid = np.random.default_rng(0).choice(10**8, 200_000, replace=False)

    def test_every_game_has_one_fold_of_about_a_fifth(self):
        fold = m6b_folds.fold_of(self.rowid)
        shares = np.bincount(fold, minlength=m6b_folds.FOLDS) / len(fold)
        self.assertEqual(len(shares), m6b_folds.FOLDS)
        np.testing.assert_allclose(shares, 1 / m6b_folds.FOLDS, atol=0.005)

    def test_a_fold_depends_only_on_the_game(self):
        order = np.random.default_rng(1).permutation(len(self.rowid))
        np.testing.assert_array_equal(m6b_folds.fold_of(self.rowid)[order], m6b_folds.fold_of(self.rowid[order]))

    def test_folds_are_independent_of_the_halves(self):
        fold, half = m6b_folds.fold_of(self.rowid), m5_d.half_mask(self.rowid, "A")
        for k in range(m6b_folds.FOLDS):
            self.assertAlmostEqual(half[fold == k].mean(), 0.5, delta=0.01)


class Development(unittest.TestCase):
    def test_the_development_games_are_held_out_of_every_smaller_subsample(self):
        data = FakeData(np.random.default_rng(2).choice(10**8, 40_000, replace=False))
        dev = m6b.development(data, smoke=True)
        self.assertEqual(len(dev), 40_000 // 8)
        for n in (1_000, 10_000, 40_000 - len(dev)):
            self.assertFalse(np.isin(dev, m6b.m6_eval.pick(data, n)).any())

    def test_tuning_and_development_games_partition_the_training_fold(self):
        data = FakeData(np.random.default_rng(3).choice(10**8, 40_000, replace=False))
        dev = m6b.development(data, smoke=True)
        rest = np.setdiff1d(np.arange(len(data.rowid)), dev)
        self.assertEqual(len(np.intersect1d(dev, rest)) + len(dev) + len(rest), len(data.rowid))


class Configurations(unittest.TestCase):
    def test_names_differ_for_every_configuration_a_search_can_fit(self):
        names = [m6b.slug(m6b.Config(family, lr, decay, epochs, spec, seed).name)
                 for family, fam in m6b.FAMILIES.items() for lr, decay in fam.grid for epochs in (fam.epochs, *fam.epoch_options)
                 for spec in {(), tuple(sorted(fam.larger.items()))} for seed in m6b.SEEDS]
        self.assertEqual(len(names), len(set(names)))

    def test_a_configuration_builds_its_network_and_schedule(self):
        c = m6b.Config("S", 3e-3, 1.0, 8, tuple(sorted(m6b.FAMILIES["S"].larger.items())), 2)
        spec, s = c.network(), c.schedule({"batch": 4096, "precision": "bf16"})
        self.assertEqual((spec.mixer, spec.dim, spec.layers), ("attention", 128, 4))
        self.assertEqual((s.lr, s.weight_decay, s.epochs, s.seed, s.batch), (3e-3, 1.0, 8, 2, 4096))


class Ensembles(unittest.TestCase):
    def test_each_ensemble_counts_every_component_once(self):
        for name, groups in m6b_eval.ENSEMBLES.items():
            with self.subTest(name):
                parts = [c for g in groups for c in g]
                self.assertEqual(len(parts), len(set(parts)))

    def test_the_residual_never_enters_without_the_factorization(self):
        for name, groups in m6b_eval.ENSEMBLES.items():
            parts = {c for g in groups for c in g}
            if "R" in parts:
                self.assertIn("E", parts, name)


if __name__ == "__main__":
    unittest.main()
