"""M6-P's export as per-patch pair tables (scripts/q1_4/m6b_export.py): the tables reproduce the numpy network exactly."""
from __future__ import annotations

import unittest

import numpy as np

from scripts.q1_4 import m6b_export
from src import transformer
from src.logistic import GROUPS
from src.transformer import Spec

TINY = Spec(champions=12, patches=2, mixer="pairs", dim=8, ffn=6)


def drafts(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(TINY.champions)[:10] for _ in range(n)]), rng.integers(0, TINY.patches, n)


def random_network(spec: Spec = TINY) -> dict:
    rng = np.random.default_rng(4)
    return {k: v.astype(np.float64) + rng.normal(0, 0.3, v.shape) for k, v in transformer.init(spec, 1).items()}


class Export(unittest.TestCase):
    def test_tables_reproduce_the_network(self):
        p, (champ, patch) = random_network(), drafts(300, 0)
        f = transformer.forward(TINY, p, champ, patch)
        self.assertGreater(f.std(), 0.1)
        np.testing.assert_allclose(m6b_export.score(*m6b_export.tables(TINY, p), champ, patch), f, rtol=0, atol=1e-10)

    def test_swapping_the_teams_negates_the_tables_effect(self):
        S, T = m6b_export.tables(TINY, random_network())
        champ, patch = drafts(300, 1)
        z = m6b_export.score(S, T, champ, patch)
        np.testing.assert_allclose(m6b_export.score(S, T, np.roll(champ, 5, 1), patch), -z, rtol=0, atol=1e-12)
        for g, (a, b, _) in enumerate(GROUPS):
            if a == b:
                np.testing.assert_array_equal(T[:, g], -T[:, g].swapaxes(-1, -2))

    def test_patch_effects_live_in_the_patch_axis(self):
        p = random_network()
        S, T = m6b_export.tables(TINY, p)
        self.assertFalse(np.allclose(T[0], T[1]))
        self.assertFalse(np.allclose(S[0], S[1]))
        S, T = m6b_export.tables(TINY, {**p, "patch_champion": np.zeros_like(p["patch_champion"])})
        np.testing.assert_array_equal(T[0], T[1])
        np.testing.assert_array_equal(S[0], S[1])

    def test_an_attention_network_has_no_tables(self):
        spec = TINY._replace(mixer="attention", heads=2)
        with self.assertRaises(ValueError):
            m6b_export.tables(spec, transformer.init(spec, 1))


if __name__ == "__main__":
    unittest.main()
