"""M6 checkpoint C (docs/research/Q1.4_M6.md §C3 to §C5): the GPU meter shared by processes, the seed subsets and the rules of
§C3, and the export of a blend as one set of per-patch tables in the engine's gauge."""
from __future__ import annotations

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.q1_4 import gpu_meter, m6b_export, m6c_eval, m6c_export
from scripts.q1_4.m6_torch import BudgetSpent
from src import transformer
from src.engine import artifact
from src.logistic import GROUPS
from src.transformer import Spec
from tests.test_engine_artifact import parts

K, P = 14, 2
TINY = Spec(champions=K, patches=P, mixer="pairs", dim=8, ffn=6)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Meter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name) / "budget"

    def tearDown(self):
        self.tmp.cleanup()

    def test_concurrent_sessions_keep_each_other_s_time(self):
        a_clock, b_clock = Clock(), Clock()
        a, b = gpu_meter.Meter(self.folder, 1000, "first", a_clock), gpu_meter.Meter(self.folder, 1000, "second", b_clock)
        a.__enter__()
        b.__enter__()
        a_clock.now, b_clock.now = 40.0, 25.0
        a.check()
        b.check()
        a_clock.now = 100.0
        a.__exit__(None, None, None)
        b_clock.now = 60.0
        b.__exit__(None, None, None)
        seconds = sorted((s["what"], s["seconds"]) for s in a.sessions())
        self.assertEqual(seconds, [("first", 100.0), ("second", 60.0)], "the session that started first must not drop the later one")
        self.assertEqual(gpu_meter.Meter(self.folder, 1000, "reader").used(), 160.0)

    def test_the_budget_counts_every_session(self):
        a_clock, b_clock = Clock(), Clock()
        a = gpu_meter.Meter(self.folder, 100, "first", a_clock)
        with a:
            a_clock.now = 70.0
        b = gpu_meter.Meter(self.folder, 100, "second", b_clock)
        b.__enter__()
        b_clock.now = 20.0
        b.check()
        b_clock.now = 31.0
        with self.assertRaises(BudgetSpent):
            b.check()
        with self.assertRaises(BudgetSpent):
            gpu_meter.Meter(self.folder, 100, "third").__enter__()

    def test_a_process_that_dies_is_charged_to_its_last_heartbeat_and_one_interval(self):
        clock = Clock()
        m = gpu_meter.Meter(self.folder, 1000, "dies", clock)
        m.__enter__()
        clock.now = 50.0
        m.check()
        self.assertEqual(gpu_meter.Meter(self.folder, 1000, "reader").used(), 50.0 + gpu_meter.HEARTBEAT_SECONDS)


class Subsets(unittest.TestCase):
    def test_subsets_are_fixed_distinct_and_of_their_size(self):
        a, b = m6c_eval.subsets(), m6c_eval.subsets()
        self.assertEqual(a, b, "the subsets depend only on the key")
        self.assertEqual(a[1], [(s,) for s in range(1, 21)])
        self.assertEqual(a[20], [tuple(range(1, 21))])
        for n in (2, 3, 5, 10, 15):
            self.assertEqual(len(a[n]), 20)
            self.assertEqual(len(set(a[n])), 20)
            self.assertTrue(all(len(q) == n and len(set(q)) == n and all(1 <= s <= 20 for s in q) for q in a[n]))
        self.assertNotEqual(m6c_eval.subsets(key=1)[5], a[5])

    def test_a_size_with_fewer_sets_than_draws_uses_every_set(self):
        q = m6c_eval.subsets(seeds=4, sizes=(1, 2, 3, 4))
        self.assertEqual(sorted(q[2]), list(itertools.combinations(range(1, 5), 2)))
        self.assertEqual(len(q[3]), 4)

    def test_the_size_rule_takes_the_best_and_breaks_ties_towards_fewer_seeds(self):
        self.assertEqual(m6c_eval.choose_size({1: 0.1, 5: 0.3, 10: 0.5, 20: 0.4}), 10)
        self.assertEqual(m6c_eval.choose_size({1: 0.1, 10: 0.5, 20: 0.5 + 1e-12}), 10)

    def test_diminishing_returns_recover_an_exact_curve(self):
        g = {n: 0.6e-3 - 0.3e-3 / n for n in m6c_eval.SIZES}
        d = m6c_eval.diminishing(g)
        self.assertAlmostEqual(d["g_inf"], 0.6e-3, places=12)
        self.assertAlmostEqual(d["b"], 0.3e-3, places=12)
        self.assertAlmostEqual(d["left_after_20"], 0.015e-3, places=12)
        self.assertTrue(d["worth_more_seeds"])
        self.assertFalse(m6c_eval.diminishing({n: 0.6e-3 - 0.1e-3 / n for n in m6c_eval.SIZES})["worth_more_seeds"])


def engine_like() -> artifact.Artifact:
    manifest, arrays = parts(seed=2, shared=False)
    return artifact.Artifact({**manifest, "format": 1}, arrays["strength"].astype(np.float32), arrays["pairs"], arrays["strength_support"],
                             arrays["support"], None, {})


def networks(n: int) -> list:
    out = []
    for seed in range(n):
        rng = np.random.default_rng(10 + seed)
        out.append((TINY, {k: v.astype(np.float64) + rng.normal(0, 0.3, v.shape) for k, v in transformer.init(TINY, seed + 1).items()}))
    return out


def drafts(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(K)[:10] for _ in range(n)]), rng.integers(0, P, n)


class Export(unittest.TestCase):
    def test_the_blended_tables_are_the_weighted_sum_of_the_engine_and_the_mean_network(self):
        engine, nets = engine_like(), networks(3)
        champ, patch = drafts(400, 0)
        S_p, T_p = m6c_export.mean_tables(nets)
        w_e, w_p = 0.45, 0.55
        S = w_e * engine.strength.astype(np.float64) + w_p * S_p
        T = w_e * engine.pairs.astype(np.float64)[None] + w_p * T_p
        S_g, T_g = m6c_export.gauged(S, T, engine)
        E = m6b_export.score(engine.strength.astype(np.float64), np.broadcast_to(engine.pairs.astype(np.float64), (P, *engine.pairs.shape)), champ, patch)
        f = np.mean([transformer.forward(spec, p, champ, patch) for spec, p in nets], axis=0)
        self.assertGreater(f.std(), 0.1)
        np.testing.assert_allclose(m6b_export.score(S_g, T_g, champ, patch), w_e * E + w_p * f, rtol=0, atol=1e-10)

    def test_the_gauge_centres_strengths_on_picks_and_keeps_lanes_antisymmetric(self):
        engine, nets = engine_like(), networks(2)
        S, T = m6c_export.gauged(*m6c_export.mean_tables(nets), engine)
        w = engine.strength_support.astype(np.float64)
        np.testing.assert_allclose((w * S).sum(-1), 0.0, atol=1e-10)
        for g, (a, b, _) in enumerate(GROUPS):
            if a == b:
                np.testing.assert_array_equal(T[:, g], -T[:, g].swapaxes(-1, -2))
        n = engine.support.astype(np.float64)
        g = next(g for g, (a, b, enemy) in enumerate(GROUPS) if a != b and not enemy)
        np.testing.assert_allclose((n[g] * T[0, g]).sum(1), 0.0, atol=1e-8, err_msg="a champion's pair terms average 0 over the partners it met")
        S2, T2 = m6c_export.gauged(S, T, engine)
        np.testing.assert_allclose(S2, S, atol=1e-10)
        np.testing.assert_allclose(T2, T, atol=1e-10)

    def test_a_patch_without_network_differences_gives_identical_patches(self):
        engine, nets = engine_like(), networks(2)
        flat = [(spec, {**p, "patch_champion": np.zeros_like(p["patch_champion"])}) for spec, p in nets]
        S, T = m6c_export.blend(engine, 0.5, 0.5, *m6c_export.mean_tables(flat))
        self.assertEqual(T.dtype, np.dtype("<f4"))
        np.testing.assert_array_equal(T[0], T[1])
        S, T = m6c_export.blend(engine, 0.5, 0.5, *m6c_export.mean_tables(nets))
        self.assertFalse(np.array_equal(T[0], T[1]))


if __name__ == "__main__":
    unittest.main()
