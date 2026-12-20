"""Tests of the M5.0 matrix tools (scripts/q1_4/spectral.py) and of the compression arithmetic of the
M5.0 pipeline (scripts/q1_4/svd.py), on small synthetic matrices with known structure."""
from __future__ import annotations

import unittest

import numpy as np

from scripts.q1_4 import spectral as sp
from scripts.q1_4 import svd
from src import logistic
from src.logistic import GROUPS, ROLES, Layout


def antisym(n: int, rng) -> np.ndarray:
    U = np.triu(rng.standard_normal((n, n)), 1)
    return U - U.T


def planted(m: int, n: int, k: int, lane: bool, rng) -> tuple[np.ndarray, np.ndarray]:
    """Main effects plus an exact rank-k (lane: rank-2k) term, and that term alone."""
    P, Q = rng.standard_normal((m, k)), rng.standard_normal((n, k))
    L = sp.lowrank(P, Q, lane)
    if lane:
        u = rng.standard_normal(m)
        return L + u[:, None] - u[None, :], L
    return L + rng.standard_normal(m)[:, None] + rng.standard_normal(n)[None, :], L


class TablesAndCentring(unittest.TestCase):
    def test_table_round_trip_and_lane_antisymmetry(self):
        rng = np.random.default_rng(1)
        layout = Layout(2, 7)
        theta = rng.standard_normal(layout.size)
        for g in range(len(GROUPS)):
            T = sp.table(layout, theta, g)
            if sp.is_lane(g):
                np.testing.assert_array_equal(T, -T.T)
                np.testing.assert_array_equal(np.diag(T), 0.0)
            back = sp.put_table(layout, sp.put_table(layout, theta, g, T), g, T)
            np.testing.assert_array_equal(sp.table(layout, back, g), T)
            if sp.is_lane(g):
                stored = back[layout.group_slice(g)].reshape(7, 7)
                np.testing.assert_array_equal(np.tril(stored), 0.0)

    def test_centring_removes_exactly_the_main_effects(self):
        rng = np.random.default_rng(2)
        M = rng.standard_normal((6, 9))
        C, main = sp.center(M, False)
        np.testing.assert_allclose(C.mean(0), 0.0, atol=1e-14)
        np.testing.assert_allclose(C.mean(1), 0.0, atol=1e-14)
        np.testing.assert_allclose(sp.center(M + rng.standard_normal(6)[:, None] + rng.standard_normal(9), False)[0], C, atol=1e-12)
        A = antisym(8, rng)
        C, _ = sp.center(A, True)
        np.testing.assert_allclose(C, -C.T, atol=1e-14)
        np.testing.assert_allclose(C.mean(1), 0.0, atol=1e-14)
        u = rng.standard_normal(8)
        np.testing.assert_allclose(sp.center(A + u[:, None] - u[None, :], True)[0], C, atol=1e-12)


class AntisymmetricSpectra(unittest.TestCase):
    def test_singular_values_pair_and_even_truncation_stays_antisymmetric(self):
        rng = np.random.default_rng(3)
        A = sp.center(antisym(11, rng), True)[0]
        U, s, Vt = sp.svd(A)
        np.testing.assert_allclose(s[0:10:2], s[1:10:2], rtol=1e-10)
        for r in (2, 4, 6):
            Ar = sp.truncate(U, s, Vt, r)
            np.testing.assert_allclose(Ar, -Ar.T, atol=1e-12)
        A1 = sp.truncate(U, s, Vt, 1)
        self.assertGreater(np.abs(A1 + A1.T).max(), 1e-3, "odd truncation of a paired spectrum is not antisymmetric")

    def test_schur_pairs_give_the_best_even_rank_approximation_balanced(self):
        rng = np.random.default_rng(4)
        A = sp.center(antisym(10, rng), True)[0]
        U, s, Vt = sp.svd(A)
        for k in (1, 2, 3):
            P, Q = sp.schur_pairs(A, k)
            np.testing.assert_allclose(sp.lowrank(P, Q, True), sp.truncate(U, s, Vt, 2 * k), atol=1e-10)
            np.testing.assert_allclose(np.linalg.norm(P, axis=0), np.linalg.norm(Q, axis=0), rtol=1e-10)

    def test_spectral_start_reconstructs_the_truncation_balanced(self):
        rng = np.random.default_rng(5)
        C = sp.center(rng.standard_normal((9, 7)), False)[0]
        U, s, Vt = sp.svd(C)
        P, Q = sp.spectral_start(C, 3, False)
        np.testing.assert_allclose(P @ Q.T, sp.truncate(U, s, Vt, 3), atol=1e-12)
        np.testing.assert_allclose(P.T @ P, Q.T @ Q, atol=1e-12)


class WeightedApproximation(unittest.TestCase):
    def test_recovers_planted_noise_free_structure_under_uneven_weights(self):
        rng = np.random.default_rng(6)
        for lane in (False, True):
            m = n = 12
            T, _ = planted(m, n, 2, lane, rng)
            W = rng.exponential(1.0, (m, n)) ** 3 + 0.01
            if lane:
                W = np.triu(W, 1) + np.triu(W, 1).T
            r = sp.weighted_approx(T, W, 2, lane, ridge=1e-10, tol=1e-14, max_sweeps=20000)
            np.testing.assert_allclose(r["M"], T, atol=1e-5, err_msg=f"lane={lane}")
            self.assertTrue(r["monotone"])

    def test_completes_unobserved_cells_of_an_exact_low_rank_matrix(self):
        rng = np.random.default_rng(7)
        T, _ = planted(15, 13, 2, False, rng)
        W = (rng.random(T.shape) < 0.6).astype(float)
        r = sp.weighted_approx(T, W, 2, False, ridge=1e-10, tol=1e-15, max_sweeps=20000)
        np.testing.assert_allclose(r["M"], T, atol=1e-4)

    def test_uniform_weights_equal_truncation_modulo_main_effects(self):
        rng = np.random.default_rng(8)
        for lane, M in ((False, rng.standard_normal((10, 8))), (True, antisym(10, rng))):
            C, main = sp.center(M, lane)
            U, s, Vt = sp.svd(C)
            k = 2
            r = sp.weighted_approx(M, np.ones_like(M), k, lane, ridge=0.0, tol=1e-15, max_sweeps=5000)
            np.testing.assert_allclose(r["M"], main + sp.truncate(U, s, Vt, 2 * k if lane else k), atol=1e-6)

    def test_main_effects_are_gauge_invariant(self):
        rng = np.random.default_rng(9)
        T = rng.standard_normal((9, 11))
        W = rng.exponential(1.0, T.shape)
        u, v = rng.standard_normal(9), rng.standard_normal(11)
        a = sp.weighted_approx(T, W, 2, False)
        b = sp.weighted_approx(T + u[:, None] + v[None, :], W, 2, False)
        np.testing.assert_allclose(b["M"] - a["M"], u[:, None] + v[None, :], atol=1e-6)
        A = antisym(9, rng)
        c = sp.weighted_approx(A, np.triu(W[:, :9], 1) + np.triu(W[:, :9], 1).T, 2, True)
        d = sp.weighted_approx(A + u[:, None] - u[None, :], np.triu(W[:, :9], 1) + np.triu(W[:, :9], 1).T, 2, True)
        np.testing.assert_allclose(d["M"] - c["M"], u[:, None] - u[None, :], atol=1e-6)

    def test_lane_start_does_not_depend_on_rounding_level_changes(self):
        rng = np.random.default_rng(16)
        A = sp.center(antisym(12, rng), True)[0]
        E = np.triu(rng.standard_normal((12, 12)) * 1e-15, 1)
        P1, Q1 = sp.schur_pairs(A, 2)
        P2, Q2 = sp.schur_pairs(A + E - E.T, 2)
        np.testing.assert_allclose(P1, P2, atol=1e-10)
        np.testing.assert_allclose(Q1, Q2, atol=1e-10)

    def test_polish_improves_hard_problems_and_reaches_stationarity_on_easy_ones(self):
        rng = np.random.default_rng(17)
        T = rng.standard_normal((14, 12))
        hard = sp.weighted_approx(T, rng.exponential(1.0, T.shape) ** 4, 3, False)
        self.assertTrue(hard["monotone"])
        self.assertLess(hard["objective"], hard["objective_alternating"])
        easy = sp.weighted_approx(T, 1.0 + rng.random(T.shape), 3, False)
        self.assertLess(easy["gradient_ratio"], 1e-6)
        A = antisym(12, rng)
        W = 1.0 + rng.random((12, 12))
        lane = sp.weighted_approx(A, np.triu(W, 1) + np.triu(W, 1).T, 2, True)
        self.assertTrue(lane["monotone"])
        self.assertLess(lane["gradient_ratio"], 1e-6)


class NoiseAndSubspaces(unittest.TestCase):
    def test_parallel_analysis_has_its_stated_false_positive_rate(self):
        rng = np.random.default_rng(10)
        V = rng.exponential(1.0, (20, 20))
        null = sp.null_spectra(V, False, 400, rng)
        positives = sum(sp.parallel_count(s, null)[0] > 0 for s in sp.null_spectra(V, False, 400, rng))
        self.assertLess(abs(positives / 400 - 0.05), 0.035)

    def test_parallel_analysis_finds_a_strong_planted_dimension(self):
        rng = np.random.default_rng(11)
        V = np.full((25, 25), 0.01)
        null = sp.null_spectra(V, True, 200, rng)
        x, y = rng.standard_normal(25), rng.standard_normal(25)
        A = 3.0 * (np.outer(x, y) - np.outer(y, x)) / 25
        noise = np.triu(rng.standard_normal((25, 25)) * 0.1, 1)
        s = np.linalg.svd(sp.center(A + noise - noise.T, True)[0], compute_uv=False)
        self.assertGreaterEqual(sp.parallel_count(s, null)[0], 2, "one disc game is two dimensions")
        self.assertEqual(sp.max_rule_count(s, null), 2, "the conservative rule finds the pair and nothing more")

    def test_principal_cosines(self):
        rng = np.random.default_rng(12)
        A = rng.standard_normal((30, 3))
        np.testing.assert_allclose(sp.principal_cos2(A, A @ rng.standard_normal((3, 3))), 1.0, atol=1e-12)
        e = np.eye(30)
        np.testing.assert_allclose(sp.principal_cos2(e[:, :3], e[:, 3:6]), 0.0, atol=1e-14)
        floor = np.mean([sp.principal_cos2(rng.standard_normal((30, 3)), rng.standard_normal((30, 3))).mean()
                         for _ in range(400)])
        self.assertLess(abs(floor - 3 / 30), 0.02)

    def test_soft_threshold_residual_keeps_a_slice_of_every_retained_direction(self):
        rng = np.random.default_rng(13)
        C = sp.center(rng.standard_normal((12, 10)), False)[0]
        U, s, Vt = sp.svd(C)
        tau = s[3]
        R = C - sp.svt(U, s, Vt, tau)
        inside = np.linalg.norm(U[:, :3].T @ R @ Vt[:3].T) ** 2
        self.assertAlmostEqual(inside, 3 * tau ** 2, places=10)
        R_hard = C - sp.truncate(U, s, Vt, 3)
        self.assertLess(np.linalg.norm(U[:, :3].T @ R_hard @ Vt[:3].T), 1e-12)

    def test_noise_variance_matches_the_one_cell_ridge_estimate(self):
        rng = np.random.default_rng(14)
        n, lam = 400, 50.0
        wins = rng.binomial(n, 0.5, 200_000)
        est = (wins - n / 2) / (n / 4 + lam)
        self.assertAlmostEqual(est.var() / sp.noise_variance(n, lam), 1.0, delta=0.02)

    def test_split_half_difference_is_the_noise_of_a_fit_at_twice_the_penalty(self):
        rng = np.random.default_rng(16)
        n, lam = 400, 50.0
        a, b = rng.binomial(n // 2, 0.5, 200_000), rng.binomial(n // 2, 0.5, 200_000)
        half_a, half_b = (a - n / 4) / (n / 8 + lam), (b - n / 4) / (n / 8 + lam)
        target = sp.noise_variance(n, 2 * lam)
        self.assertAlmostEqual(((half_a - half_b) / 2).var() / target, 1.0, delta=0.02)
        self.assertAlmostEqual(((half_a + half_b) / 2).var() / target, 1.0, delta=0.02)
        self.assertLess(((half_a - half_b) / 2).var() / sp.noise_variance(n, lam), 0.8)


class CompressionArithmetic(unittest.TestCase):
    """The M5.0 pipeline changes predictions by group contributions; these must equal full logits."""

    def setUp(self):
        self.rng = np.random.default_rng(15)
        self.layout = Layout(2, 12)
        n = 3000
        champ = np.array([self.rng.permutation(12)[:10] for _ in range(n)], dtype=np.uint8)
        self.champ, self.patch = champ, self.rng.integers(0, 2, n).astype(np.uint8)
        self.offset = self.rng.normal(0, 0.05, n)
        theta = self.rng.normal(0, 0.1, self.layout.size)
        for g in range(len(GROUPS)):
            theta = sp.put_table(self.layout, theta, g, sp.table(self.layout, theta, g))
        self.theta = theta

    def logits(self, theta):
        return logistic.logits(self.layout, logistic.BLOCKS, theta, self.champ, self.patch, self.offset)

    def test_group_contributions_add_up_to_the_logits(self):
        z = self.logits(self.theta)
        strengths = logistic.logits(self.layout, ("strength",), self.theta, self.champ, self.patch, self.offset)
        total = strengths + sum(svd.contribution(g, sp.table(self.layout, self.theta, g), self.champ)
                                for g in range(len(GROUPS)))
        np.testing.assert_allclose(total, z, atol=1e-12)

    def test_replacing_a_table_by_its_delta_matches_a_full_rescore(self):
        z = self.logits(self.theta)
        seen = np.ones((ROLES, 12), bool)
        for g in (0, 7, 20):
            T = sp.table(self.layout, self.theta, g)
            rows, cols = sp.block(g, seen)
            new = svd.compress(T, np.ones_like(T), rows, cols, 1, sp.is_lane(g), weighted=False)["table"]
            expected = self.logits(sp.put_table(self.layout, self.theta, g, new))
            np.testing.assert_allclose(z + svd.contribution(g, new - T, self.champ), expected, atol=1e-12)

    def test_compression_is_unchanged_by_gauge_moves_and_exact_at_full_rank(self):
        seen = np.ones((ROLES, 12), bool)
        counts = np.abs(self.rng.normal(0, 30, (12, 12)))
        for g in (1, 9, 18):
            lane = sp.is_lane(g)
            T = sp.table(self.layout, self.theta, g)
            W = np.triu(counts, 1) + np.triu(counts, 1).T if lane else counts
            u, v = self.rng.standard_normal(12), self.rng.standard_normal(12)
            shift = u[:, None] - u[None, :] if lane else u[:, None] + v[None, :]
            rows, cols = sp.block(g, seen)
            for weighted in (False, True):
                a = svd.compress(T, W, rows, cols, 2, lane, weighted)["table"]
                b = svd.compress(T + shift, W, rows, cols, 2, lane, weighted)["table"]
                np.testing.assert_allclose(b - a, shift, atol=1e-5, err_msg=f"g={g} weighted={weighted}")
            full = svd.compress(T, W, rows, cols, 12, lane, weighted=False)["table"]
            np.testing.assert_allclose(full, T, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
