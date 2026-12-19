"""The LR models' signed encoding, objective and gauge fix (src/logistic.py), on synthetic drafts.

Expected values come from the brief (docs/research/Q1.4.md): its worked example (§3.4), and a dense
design matrix that dense() builds one game and one term at a time from the column table of §3.1,
without the module's term table. The objective is checked against that matrix, finite differences
and a dense Newton solve. The gauge moves of §4.1 are written out here and checked before the fix
that relies on them.

The optimizers and the benchmark harness (scripts/q1_4/logistic.py) are checked last: every optimizer
reaches the dense Newton optimum whatever its scaling or start, Adam's minibatch gradients average to
the full one, fits recover planted effects, and both modes run end to end on a small P0 arrays
directory written here, whose test-fold outcomes are a value no loaded outcome may hold."""
import contextlib
import hashlib
import io
import itertools
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from scripts.p0.build import sha256
from scripts.q1_3 import counting
from scripts.q1_4 import logistic as q14
from scripts.q1_4 import pooled, report
from src import logistic, splits
from src.logistic import BLOCKS, CHUNK, GROUPS, MODELS, Layout, Problem
from tests.test_counting import world as counting_world

PAIRS = list(itertools.combinations(range(5), 2))
SWAP = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]


def world(games, layout, seed, pool=None, distinct=True):
    """champ (n, 10) uint8 codes below pool (default K), ten different ones per game when distinct,
    as in real drafts; patch; offset; y drawn from planted strengths."""
    P, K = layout
    pool = K if pool is None else pool
    rng = np.random.default_rng(seed)
    if distinct:
        champ = np.argsort(rng.random((games, pool)), axis=1)[:, :10]
    else:
        champ = rng.integers(pool, size=(games, 10))
    patch = rng.integers(P, size=games)
    offset = rng.normal(0.0, 0.1, games)
    edge = rng.normal(0.0, 0.5, (5, K))
    z = offset + sum((1 if s < 5 else -1) * edge[s % 5, champ[:, s]] for s in range(10))
    y = (rng.random(games) < 1 / (1 + np.exp(-z))).astype(np.float64)
    return champ.astype(np.uint8), patch.astype(np.uint8), offset, y


def dense(layout, champ, patch, blocks):
    """Z (n, size) from the column table of §3.1, one game and one term at a time."""
    P, K = layout
    T, S = K * K, P * 5 * K
    Z = np.zeros((len(champ), S + 25 * T))
    for row, (c, p) in enumerate(zip(champ.astype(int).tolist(), patch.astype(int).tolist())):
        if "strength" in blocks:
            for s in range(10):
                Z[row, (5 * p + s % 5) * K + c[s]] += 1 if s < 5 else -1
        if "lane" in blocks:
            for r in range(5):
                blue, red = c[r], c[5 + r]
                if blue != red:
                    Z[row, S + r * T + K * min(blue, red) + max(blue, red)] += 1 if blue < red else -1
        for k, (a, b) in enumerate(PAIRS):
            if "cross_role" in blocks:
                Z[row, S + (5 + k) * T + K * c[a] + c[5 + b]] += 1
                Z[row, S + (5 + k) * T + K * c[5 + a] + c[b]] -= 1
            if "ally" in blocks:
                Z[row, S + (15 + k) * T + K * c[a] + c[b]] += 1
                Z[row, S + (15 + k) * T + K * c[5 + a] + c[5 + b]] -= 1
    return Z


def block_mask(layout, *blocks):
    """The columns of these blocks: strengths first, then groups 0-4 lane, 5-14 cross-role, 15-24 ally."""
    P, K = layout
    T, S = K * K, P * 5 * K
    groups = {"lane": range(0, 5), "cross_role": range(5, 15), "ally": range(15, 25)}
    mask = np.zeros(S + 25 * T, bool)
    for block in blocks:
        if block == "strength":
            mask[:S] = True
        for g in groups.get(block, ()):
            mask[S + g * T:S + (g + 1) * T] = True
    return mask


def gauge_move(layout, theta, g, u, v, cross_sign=-1.0):
    """§4.1's move on table g: the table loses u_x + v_y (a lane loses u_x - u_y above the
    diagonal) and the strengths of every patch take it back."""
    P, K = layout
    T, S_size = K * K, P * 5 * K
    out = theta.copy()
    S = out[:S_size].reshape(P, 5, K)
    table = out[S_size + g * T:S_size + (g + 1) * T].reshape(K, K)
    if g < 5:
        table -= np.triu(u[:, None] - u[None, :], 1)
        S[:, g] += u
    else:
        a, b = PAIRS[(g - 5) % 10]
        table -= u[:, None] + v[None, :]
        S[:, a] += u
        S[:, b] += (cross_sign if g < 15 else 1.0) * v
    return out


def rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - b)) / np.max(np.abs(b)))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Encoding(unittest.TestCase):
    def test_worked_example_of_the_brief(self):
        layout = Layout(5, 173)
        champ = np.array([[118, 100, 155, 130, 137, 80, 150, 115, 47, 36]], np.uint8)
        patch = np.zeros(1, np.uint8)
        self.assertEqual(layout.size, 752_550)
        cols, signs = logistic.encode(layout, champ, patch, MODELS["LR3"])
        row = dict(zip(cols[0].tolist(), signs[0].tolist()))
        self.assertEqual(len(row), 55, "the 55 columns are distinct")
        self.assertEqual(cols[0, :10].tolist(), [118, 273, 501, 649, 829, 80, 323, 461, 566, 728])
        self.assertEqual(signs[0, :10].tolist(), [1.0] * 5 + [-1.0] * 5)
        expected = {18283: -1, 51704: 1, 84233: -1, 102373: -1, 130406: -1,
                    204428: 1, 197894: -1, 291101: 1, 299791: -1,
                    745248: 1, 730788: -1, 590431: 1, 599041: -1}
        self.assertEqual({c: row.get(c) for c in expected}, expected)

        ranges = {"strength": (0, 4325), "lane": (4325, 153_970), "cross_role": (153_970, 453_260),
                  "ally": (453_260, 752_550)}
        width = {"strength": 10, "lane": 5, "cross_role": 20, "ally": 20}
        for name, blocks in MODELS.items():
            cols, _ = logistic.encode(layout, champ, patch, blocks)
            got = {b: int(((cols >= lo) & (cols < hi)).sum()) for b, (lo, hi) in ranges.items()}
            self.assertEqual(got, {b: width[b] if b in blocks else 0 for b in ranges}, name)

        theta = np.zeros(layout.size)
        theta[[118, 273, 501, 649, 829, 80, 323, 461, 566, 728]] = [0.04, 0.02, 0.01, -0.01, 0.03,
                                                                    0.0, -0.02, -0.03, 0.02, 0.04]
        theta[[18283, 51704, 84233, 102373, 130406]] = [-0.05, 0.01, -0.04, 0.02, 0.0]
        alpha = np.array([np.log(0.495 / 0.505)])
        lr1 = logistic.logits(layout, MODELS["LR1"], theta, champ, patch, alpha)
        lr2e = logistic.logits(layout, MODELS["LR2E"], theta, champ, patch, alpha)
        self.assertAlmostEqual(lr1[0], alpha[0] + 0.08, places=12, msg="step 6: LR1 reads +0.08 of strengths")
        self.assertAlmostEqual(lr2e[0], alpha[0] + 0.16, places=12, msg="step 5: the five lanes add +0.08")

        pen = logistic.penalty_vector(layout, 12.5, np.arange(25) + 100.0)
        self.assertEqual(pen.shape, (752_550,))
        self.assertEqual([pen[c] for c in (118, 728, 18283, 130406, 204428, 299791, 590431, 745248)],
                         [12.5, 12.5, 100.0, 104.0, 106.0, 109.0, 119.0, 124.0])

    def test_term_table_is_counting_order(self):
        self.assertEqual(logistic.GROUPS, counting.GROUPS)
        self.assertEqual(logistic.TERMS, counting.TERMS)
        self.assertEqual(logistic.GROUP_BLOCK, tuple(counting.CLASSES[k] for k in counting.GROUP_CLASS))

    def test_no_two_columns_equal_or_opposite(self):
        layout = Layout(2, 12)
        champ, patch, _, _ = world(20_000, layout, seed=3)
        cols, signs = logistic.encode(layout, champ, patch, BLOCKS)
        r = np.random.default_rng(4).normal(size=len(champ))
        fingerprint = np.bincount(cols.ravel(), weights=(signs * r[:, None]).ravel(), minlength=layout.size)
        seen = np.bincount(cols.ravel(), minlength=layout.size) > 0
        self.assertEqual(int(seen.sum()), 120 + 5 * 66 + 10 * 132 + 10 * 132, "every reachable cell is seen")
        key = np.abs(fingerprint[seen])
        self.assertEqual(len(np.unique(key)), len(key), "equal or opposite columns share |Z^T r|")

        c = champ.astype(np.int64)
        cells = np.stack([12 * c[:, 2] + c[:, 5], 12 * c[:, 7] + c[:, 0]], axis=1).ravel()
        mirrored = np.bincount(cells, weights=np.stack([r, -r], axis=1).ravel(), minlength=144)
        both = np.concatenate([key, np.abs(mirrored[mirrored != 0])])
        self.assertEqual(len(np.unique(both)), len(key), "a (mid, top) table would duplicate (top, mid)")


class Objective(unittest.TestCase):
    def test_matches_dense_reference(self):
        rng = np.random.default_rng(5)
        for layout, distinct in ((Layout(2, 12), True), (Layout(2, 7), False)):
            champ, patch, offset, y = world(300, layout, seed=6, distinct=distinct)
            if not distinct:
                self.assertTrue((champ[:, :5] == champ[:, 5:]).any(), "some lanes hold equal codes")
            n, size = len(y), layout.size
            for name, blocks in MODELS.items():
                with self.subTest(layout=layout, model=name):
                    Z = dense(layout, champ, patch, blocks)
                    cols, signs = logistic.encode(layout, champ, patch, blocks)
                    scattered = np.zeros_like(Z)
                    np.add.at(scattered, (np.arange(n)[:, None], cols), signs)
                    np.testing.assert_array_equal(scattered, Z, "encode is the dense row")

                    theta, v = rng.normal(0, 0.5, size), rng.normal(0, 1, size)
                    penalty = rng.uniform(0.5, 3.0, size)
                    pr = Problem(layout, blocks, champ, patch, offset, y, penalty)
                    eta = offset + Z @ theta
                    p = sigmoid(eta)
                    F = np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum(penalty * theta ** 2)
                    grad = Z.T @ (p - y) + penalty * theta
                    w = p * (1 - p)
                    hv = Z.T @ (w * (Z @ v)) + penalty * v

                    F_mod, grad_mod = logistic.loss_grad(pr, theta)
                    w_mod = logistic.curvature(pr, theta)
                    self.assertLess(rel(logistic.logits(layout, blocks, theta, champ, patch, offset), eta), 1e-12)
                    self.assertLess(abs(F_mod - F) / F, 1e-12)
                    self.assertLess(rel(grad_mod, grad), 1e-12)
                    self.assertLess(rel(w_mod, w), 1e-12)
                    self.assertLess(rel(logistic.hess_vec(pr, w_mod, v), hv), 1e-12)
            if distinct:
                np.testing.assert_array_equal(logistic.column_counts(layout, champ, patch),
                                              (dense(layout, champ, patch, BLOCKS) != 0).sum(axis=0))

    def test_swap_negates_the_draft_logit(self):
        rng = np.random.default_rng(7)
        for layout, distinct in ((Layout(2, 12), True), (Layout(2, 7), False)):
            champ, patch, offset, _ = world(2000, layout, seed=8, distinct=distinct)
            theta = rng.normal(0, 1, layout.size)
            for name, blocks in MODELS.items():
                d = logistic.logits(layout, blocks, theta, champ, patch, offset) - offset
                s = logistic.logits(layout, blocks, theta, champ[:, SWAP], patch, offset) - offset
                self.assertGreater(np.abs(d).max(), 1.0, "the draft logit is not trivially zero")
                self.assertLess(np.abs(d + s).max(), 1e-12, f"{name} {layout}")

    def test_nested_models_reduce_exactly(self):
        layout = Layout(2, 12)
        champ, patch, offset, _ = world(3000, layout, seed=9)
        theta = np.random.default_rng(10).normal(0, 1, layout.size)

        def lr(name, th):
            return logistic.logits(layout, MODELS[name], th, champ, patch, offset)

        def zero(*blocks):
            return np.where(block_mask(layout, *blocks), 0.0, theta)

        np.testing.assert_array_equal(lr("LR1", zero("strength")), offset, "LR1 with theta_S = 0 is the baseline")
        np.testing.assert_array_equal(lr("LR2", zero("ally")), lr("LR1", theta))
        np.testing.assert_array_equal(lr("LR2E", zero("lane", "cross_role")), lr("LR1", theta))
        np.testing.assert_array_equal(lr("LR3", zero("lane", "cross_role")), lr("LR2", theta))
        np.testing.assert_array_equal(lr("LR3", zero("ally")), lr("LR2E", theta))

    def test_gradient_and_hessian_match_finite_differences(self):
        layout = Layout(2, 12)
        champ, patch, offset, y = world(400, layout, seed=11)
        rng = np.random.default_rng(12)
        size = layout.size
        theta = rng.normal(0, 0.3, size)
        pr = Problem(layout, BLOCKS, champ, patch, offset, y, rng.uniform(1.0, 5.0, size))
        _, grad = logistic.loss_grad(pr, theta)
        w = logistic.curvature(pr, theta)
        counts = logistic.column_counts(layout, champ, patch)
        directions = [rng.normal(0, 1, size) / np.sqrt(size) for _ in range(3)]
        for block in BLOCKS:
            seen = np.flatnonzero(block_mask(layout, block) & (counts > 0))
            for j in (seen[np.argmax(counts[seen])], rng.choice(seen)):
                e = np.zeros(size)
                e[j] = 1.0
                directions.append(e)
        for d in directions:
            h = 1e-5
            fd = (logistic.loss_grad(pr, theta + h * d)[0] - logistic.loss_grad(pr, theta - h * d)[0]) / (2 * h)
            self.assertLess(abs(fd - grad @ d) / abs(grad @ d), 1e-6, "gradient")
            h = 1e-4
            fd = (logistic.loss_grad(pr, theta + h * d)[1] - logistic.loss_grad(pr, theta - h * d)[1]) / (2 * h)
            hv = logistic.hess_vec(pr, w, d)
            self.assertLess(np.linalg.norm(fd - hv) / np.linalg.norm(hv), 1e-6, "Hessian-vector product")

    def test_dense_newton_optimum_is_a_module_optimum(self):
        layout = Layout(2, 6)
        champ, patch, offset, y = world(600, layout, seed=13, distinct=False)
        penalty = logistic.penalty_vector(layout, 2.0, np.random.default_rng(14).uniform(1.0, 4.0, 25))
        for name, blocks in MODELS.items():
            Z = dense(layout, champ, patch, blocks)
            theta = np.zeros(layout.size)
            for _ in range(30):
                p = sigmoid(offset + Z @ theta)
                step = np.linalg.solve((Z.T * (p * (1 - p))) @ Z + np.diag(penalty), Z.T @ (p - y) + penalty * theta)
                theta -= step
                if np.abs(step).max() < 1e-14:
                    break
            eta = offset + Z @ theta
            F = np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum(penalty * theta ** 2)
            pr = Problem(layout, blocks, champ, patch, offset, y, penalty)
            F_mod, grad = logistic.loss_grad(pr, theta)
            _, grad0 = logistic.loss_grad(pr, np.zeros(layout.size))
            self.assertLess(np.linalg.norm(grad), 1e-8 * np.linalg.norm(grad0), name)
            self.assertLess(abs(F_mod - F) / F, 1e-12, name)

    def test_unread_columns_get_only_the_penalty_gradient(self):
        layout = Layout(2, 12)
        champ, patch, offset, y = world(2000, layout, seed=15, pool=11)
        rng = np.random.default_rng(16)
        theta, penalty = rng.normal(0, 1, layout.size), rng.uniform(1.0, 5.0, layout.size)
        unseen = logistic.column_counts(layout, champ, patch) == 0
        self.assertTrue(unseen[:layout.strength_size].any(), "champion 11 has unseen strength cells")
        for name, blocks in MODELS.items():
            _, grad = logistic.loss_grad(Problem(layout, blocks, champ, patch, offset, y, penalty), theta)
            unread = unseen | ~block_mask(layout, *blocks)
            np.testing.assert_array_equal(grad[unread], (penalty * theta)[unread], name)
            self.assertFalse(np.any(grad[~unread] == (penalty * theta)[~unread]), f"{name} read columns see data")

    def test_bit_identical_for_any_thread_count(self):
        layout = Layout(2, 12)
        champ, patch, offset, y = world(5 * CHUNK + 1234, layout, seed=17)
        rng = np.random.default_rng(18)
        theta, v = rng.normal(0, 0.5, layout.size), rng.normal(0, 1, layout.size)
        pr = Problem(layout, BLOCKS, champ, patch, offset, y, rng.uniform(1.0, 5.0, layout.size))
        F1, g1 = logistic.loss_grad(pr, theta, threads=1)
        F4, g4 = logistic.loss_grad(pr, theta, threads=4)
        F4b, g4b = logistic.loss_grad(pr, theta, threads=4)
        self.assertEqual(F1, F4)
        self.assertEqual(F4, F4b)
        self.assertTrue(np.array_equal(g1, g4) and np.array_equal(g4, g4b), "gradient bits")
        w1, w4 = logistic.curvature(pr, theta, threads=1), logistic.curvature(pr, theta, threads=4)
        self.assertTrue(np.array_equal(w1, w4), "curvature bits")
        self.assertTrue(np.array_equal(logistic.hess_vec(pr, w1, v, threads=1),
                                       logistic.hess_vec(pr, w1, v, threads=4)), "Hessian-vector bits")
        self.assertTrue(np.array_equal(logistic.column_counts(layout, champ, patch, threads=1),
                                       logistic.column_counts(layout, champ, patch, threads=4)), "count bits")

    def test_blocked_passes_equal_one_unblocked_pass_bit_for_bit(self):
        """The unblocked pass of checkpoint A, written here from encode: per chunk, a game's terms summed
        in term order and one bincount over every column, chunks added in order."""
        layout = Layout(5, 30)
        champ, patch, offset, y = world(3 * CHUNK + 777, layout, seed=19, distinct=False)
        rng = np.random.default_rng(20)
        theta, v = rng.normal(0, 0.5, layout.size), rng.normal(0, 1, layout.size)
        penalty = rng.uniform(1.0, 5.0, layout.size)
        for name, blocks in MODELS.items():
            pr = Problem(layout, blocks, champ, patch, offset, y, penalty)
            w = logistic.curvature(pr, theta)
            F, grad, eta, hv = 0.0, np.zeros(layout.size), [], np.zeros(layout.size)
            for s in range(0, len(y), CHUNK):
                cols, signs = (a.T for a in logistic.encode(layout, champ[s:s + CHUNK], patch[s:s + CHUNK], blocks))
                e = offset[s:s + CHUNK] + (theta[cols] * signs).sum(axis=0)
                F += np.logaddexp(0.0, np.where(y[s:s + CHUNK] == 1, -e, e)).sum()
                r = np.exp(-np.logaddexp(0.0, -e)) - y[s:s + CHUNK]
                grad += np.bincount(cols.ravel(), weights=(signs * r).ravel(), minlength=layout.size)
                zv = w[s:s + CHUNK] * (v[cols] * signs).sum(axis=0)
                hv += np.bincount(cols.ravel(), weights=(signs * zv).ravel(), minlength=layout.size)
                eta.append(e)
            eta = np.concatenate(eta)
            np.testing.assert_array_equal(logistic.logits(layout, blocks, theta, champ, patch, offset), eta, name)
            F_mod, g_mod = logistic.loss_grad(pr, theta)
            self.assertEqual(F_mod, float(F + 0.5 * np.sum(penalty * theta * theta)), name)
            np.testing.assert_array_equal(g_mod, grad + penalty * theta, name)
            np.testing.assert_array_equal(logistic.hess_vec(pr, w, v), hv + penalty * v, name)


class Gauge(unittest.TestCase):
    def test_each_move_changes_no_logit(self):
        layout = Layout(2, 12)
        champ, patch, offset, _ = world(1000, layout, seed=19)
        rng = np.random.default_rng(20)
        theta = rng.normal(0, 0.5, layout.size)

        def lr3(th):
            return logistic.logits(layout, BLOCKS, th, champ, patch, offset)

        base = lr3(theta)
        for g in range(25):
            u, v = rng.normal(0, 1, 12), rng.normal(0, 1, 12)
            self.assertLess(np.abs(lr3(gauge_move(layout, theta, g, u, v)) - base).max(), 1e-12, f"group {g}")
        for p, r in itertools.product(range(2), range(5)):
            moved = theta.copy()
            moved[(5 * p + r) * 12:(5 * p + r + 1) * 12] -= rng.normal()
            self.assertLess(np.abs(lr3(moved) - base).max(), 1e-12, f"strength constant ({p}, {r})")
        wrong = gauge_move(layout, theta, 5, rng.normal(0, 1, 12), rng.normal(0, 1, 12), cross_sign=1.0)
        self.assertGreater(np.abs(lr3(wrong) - base).max(), 1e-3, "the cross-role column shift needs the minus sign")

    def test_fix_keeps_every_logit_and_centres_every_table(self):
        layout = Layout(2, 12)
        P, K = layout
        champ, patch, _, _ = world(300, layout, seed=21, pool=11)
        counts = logistic.column_counts(layout, champ, patch)
        theta = np.random.default_rng(22).normal(0, 0.5, layout.size)
        fixed = logistic.gauge_fix(layout, theta, counts)

        champ_ev, patch_ev, offset_ev, _ = world(3000, layout, seed=23)
        before = logistic.logits(layout, BLOCKS, theta, champ_ev, patch_ev, offset_ev)
        after = logistic.logits(layout, BLOCKS, fixed, champ_ev, patch_ev, offset_ev)
        self.assertTrue((champ_ev == 11).any() and (counts == 0).any(), "drafts reach unseen cells")
        self.assertLess(np.abs(after - before).max(), 1e-12)

        S = layout.strength_size
        for g, (a, b, enemy) in enumerate(GROUPS):
            n = counts[S + g * K * K:S + (g + 1) * K * K].reshape(K, K)
            t = fixed[S + g * K * K:S + (g + 1) * K * K].reshape(K, K)
            if a == b:
                N, A = np.triu(n, 1) + np.triu(n, 1).T, np.triu(t, 1) - np.triu(t, 1).T
                means = [(N * A).sum(1)[N.sum(1) > 0] / N.sum(1)[N.sum(1) > 0]]
            else:
                rows, cols = n.sum(1) > 0, n.sum(0) > 0
                means = [(n * t).sum(1)[rows] / n.sum(1)[rows], (n * t).sum(0)[cols] / n.sum(0)[cols]]
            self.assertLess(max(np.abs(m).max() for m in means), 1e-10, f"group {g}")
        w = counts[:S].reshape(P, 5, K)
        picked = w.sum(-1) > 0
        means = (w * fixed[:S].reshape(P, 5, K)).sum(-1)[picked] / w.sum(-1)[picked]
        self.assertLess(np.abs(means).max(), 1e-10, "strengths centred by pick weight")

    def test_fix_is_idempotent_and_picks_one_vector_per_gauge_orbit(self):
        layout = Layout(2, 12)
        champ, patch, _, _ = world(6000, layout, seed=24)
        counts = logistic.column_counts(layout, champ, patch)
        reachable = 120 + 5 * 66 + 20 * 132
        self.assertEqual(int((counts > 0).sum()), reachable, "every reachable cell is seen")
        rng = np.random.default_rng(25)
        theta = rng.normal(0, 0.5, layout.size)
        moved = theta.copy()
        for g in range(25):
            moved = gauge_move(layout, moved, g, rng.normal(0, 1, 12), rng.normal(0, 1, 12))
        moved[:layout.strength_size] += np.repeat(rng.normal(0, 1, 10), 12)
        fixed = logistic.gauge_fix(layout, theta, counts)
        self.assertLess(np.abs(logistic.gauge_fix(layout, moved, counts) - fixed).max(), 1e-9)
        self.assertLess(np.abs(logistic.gauge_fix(layout, fixed, counts) - fixed).max(), 1e-10)

    def test_fix_leaves_a_smaller_model_exact(self):
        layout = Layout(2, 12)
        champ, patch, offset, _ = world(2000, layout, seed=26)
        counts = logistic.column_counts(layout, champ, patch)
        rng = np.random.default_rng(27)
        for name in ("LR1", "LR2", "LR2E"):
            blocks = MODELS[name]
            theta = np.where(block_mask(layout, *blocks), rng.normal(0, 0.5, layout.size), 0.0)
            fixed = logistic.gauge_fix(layout, theta, counts)
            self.assertFalse(np.any(fixed[~block_mask(layout, *blocks)]), f"{name}: unused tables stay at 0")
            before = logistic.logits(layout, blocks, theta, champ, patch, offset)
            self.assertLess(np.abs(logistic.logits(layout, blocks, fixed, champ, patch, offset) - before).max(),
                            1e-12, name)


def dense_optimum(problem):
    """The minimizer of F by Newton's method on the dense design matrix, and F there."""
    pr = problem
    Z = dense(pr.layout, pr.champ, pr.patch, pr.blocks)
    theta = np.zeros(pr.layout.size)
    for _ in range(50):
        p = sigmoid(pr.offset + Z @ theta)
        step = np.linalg.solve((Z.T * (p * (1 - p))) @ Z + np.diag(pr.penalty), Z.T @ (p - pr.y) + pr.penalty * theta)
        theta -= step
        if np.abs(step).max() < 1e-14:
            break
    eta = pr.offset + Z @ theta
    return theta, float(np.sum(np.logaddexp(0, eta) - pr.y * eta) + 0.5 * np.sum(pr.penalty * theta ** 2))


def fit(problem, optimizer, theta0=None, threads=1):
    """One benchmark run: theta, the optimizer's info and the Recorder's record."""
    rec = q14.Recorder(problem, threads)
    theta, info = q14.OPTIMIZERS[optimizer](rec, np.zeros(problem.layout.size) if theta0 is None else theta0)
    return theta, info, rec.close(theta)


def counting_problem(games, seed):
    """LR3 on a world with planted strengths and pair effects (tests/test_counting.py), with the
    side-and-server offset of its counts, and the counts. The pair penalty is a flat 50: a world this
    small has no per-patch cell with MIN_TAU_GAMES games, so its count_pairs tau2 sit at the floor."""
    champ, patch, platform, y, _ = counting_world(games, 600, seed)
    counts = counting.count(champ, patch, platform, y, (2, 12, 3))
    layout = Layout(2, 12)
    penalty = logistic.penalty_vector(layout, 12.5, np.full(25, 50.0))
    return Problem(layout, BLOCKS, champ, patch, counts.alpha[platform], y.astype(np.float64), penalty), counts


class Optimizers(unittest.TestCase):
    """Every optimizer minimizes the module's F, so each reaches one optimum: the dense Newton solve's."""

    @classmethod
    def setUpClass(cls):
        layout = Layout(2, 6)
        champ, patch, offset, y = world(600, layout, seed=30, distinct=False)
        penalty = logistic.penalty_vector(layout, 2.0, np.random.default_rng(31).uniform(1.0, 4.0, 25))
        cls.problem = Problem(layout, BLOCKS, champ, patch, offset, y, penalty)
        cls.theta, cls.F = dense_optimum(cls.problem)

    def assertOptimum(self, theta, msg):
        F = logistic.loss_grad(self.problem, theta)[0]
        self.assertLess(abs(F - self.F) / self.F, 1e-10, f"{msg}: F")
        self.assertLess(np.abs(theta - self.theta).max(), 1e-6, f"{msg}: theta")

    def test_every_optimizer_reaches_the_dense_optimum(self):
        for name in ("lbfgs_pc", "lbfgs_raw", "newton_cg"):
            theta, info, run = fit(self.problem, name)
            self.assertOptimum(theta, name)
            self.assertEqual(run["passes_by_type"]["loss_grad"], info["evaluations"], f"{name}: the trace adds no counted pass")

    def test_the_scale_changes_no_optimum(self):
        size = self.problem.layout.size
        scales = {"D": q14.Recorder(self.problem).diagonal(),
                  "a random diagonal": np.random.default_rng(32).uniform(0.1, 10.0, size)}
        for name, scale in scales.items():
            theta, _ = q14.lbfgs(q14.Recorder(self.problem), np.zeros(size), scale)
            self.assertOptimum(theta, name)

    def test_warm_and_cold_starts_reach_one_optimum(self):
        problem, counts = counting_problem(4_000, seed=33)
        warm = q14.warm_start(problem.layout, problem.blocks, counts, 50.0)
        F0 = logistic.loss_grad(problem, np.zeros(problem.layout.size))[0]
        self.assertLess(logistic.loss_grad(problem, warm)[0], F0, "the counting solution is a better start than 0")
        for name in ("lbfgs_pc", "newton_cg"):
            cold, _, _ = fit(problem, name)
            hot, _, _ = fit(problem, name, warm)
            F_cold, F_warm = logistic.loss_grad(problem, cold)[0], logistic.loss_grad(problem, hot)[0]
            self.assertLess(abs(F_cold - F_warm) / F_cold, 1e-10, name)
            self.assertLess(np.abs(cold - hot).max(), 1e-6, name)

    def test_refit_is_bit_identical_for_any_thread_count(self):
        layout = Layout(2, 12)
        champ, patch, offset, y = world(CHUNK + 1_000, layout, seed=34)
        problem = Problem(layout, MODELS["LR1"], champ, patch, offset, y, np.full(layout.size, 5.0))
        a, _, run_a = fit(problem, "lbfgs_pc", threads=1)
        b, _, run_b = fit(problem, "lbfgs_pc", threads=2)
        self.assertTrue(np.array_equal(a, b), "fitted bits")
        self.assertEqual([p["f"] for p in run_a["trace"]], [p["f"] for p in run_b["trace"]])


class Adam(unittest.TestCase):
    """Adam's minibatch gradient is the mean form with the penalty on every coordinate (§4.4)."""

    def test_minibatch_gradients_average_to_the_full_gradient(self):
        layout = Layout(2, 12)
        n = 3_000
        champ, patch, offset, y = world(n, layout, seed=35)
        rng = np.random.default_rng(36)
        theta, penalty = rng.normal(0, 0.3, layout.size), rng.uniform(1.0, 5.0, layout.size)
        pr = Problem(layout, BLOCKS, champ, patch, offset, y, penalty)
        _, grad = logistic.loss_grad(pr, theta)
        order = np.random.default_rng([0, 0]).permutation(n)
        batches = [order[s:s + 512] for s in range(0, n, 512)]
        self.assertNotEqual(len(batches[-1]), 512, "the last batch is partial")
        total = sum(len(b) / n * q14.batch_gradient(pr, theta, b) for b in batches)
        self.assertLess(rel(total, grad / n), 1e-12, "sum of (B_b / N) g_b is grad F / N")

        b = batches[1]
        Z = dense(layout, champ[b], patch[b], BLOCKS)
        expected = Z.T @ (sigmoid(offset[b] + Z @ theta) - y[b]) / len(b) + penalty * theta / n
        got = q14.batch_gradient(pr, theta, b)
        self.assertLess(rel(got, expected), 1e-12, "one batch's gradient")
        unread = ~Z.any(axis=0)
        self.assertTrue(unread.any(), "the batch leaves columns unread")
        np.testing.assert_allclose(got[unread], penalty[unread] * theta[unread] / n, rtol=1e-15, atol=0,
                                   err_msg="an unread column still takes the penalty")

    def test_adam_approaches_the_optimum_of_F(self):
        layout = Layout(2, 12)
        n = 4_000
        champ, patch, offset, y = world(n, layout, seed=33)
        pr = Problem(layout, MODELS["LR1"], champ, patch, offset, y, logistic.penalty_vector(layout, 4.0, np.full(25, 20.0)))
        best, _, _ = fit(pr, "lbfgs_pc")
        F_star = logistic.loss_grad(pr, best)[0]
        rec = q14.Recorder(pr)
        theta, _ = q14.adam(rec, np.zeros(layout.size), 0.03, epochs=40, batch=256, decay_epochs=20)
        run = rec.close(theta)
        self.assertAlmostEqual(run["passes"], 40.0, places=9, msg="a batch counts as B / N passes")
        self.assertEqual(len(run["trace"]), 41, "a trace point at the start and after each epoch")
        self.assertGreater((run["trace"][0]["f"] - F_star) / n, 0.1, "the start is far from the optimum")
        self.assertLess((run["trace"][-1]["f"] - F_star) / n, 1e-4, "Adam ends near the optimum of the same F")


class Recording(unittest.TestCase):
    def test_the_clock_stops_for_trace_points(self):
        layout = Layout(2, 6)
        champ, patch, offset, y = world(600, layout, seed=30, distinct=False)
        problem = Problem(layout, BLOCKS, champ, patch, offset, y, np.full(layout.size, 2.0))
        pause = 0.04

        def validate(theta):
            time.sleep(pause)
            return 0.0

        rec = q14.Recorder(problem, 1, validate)
        theta, info = q14.lbfgs(rec, np.zeros(layout.size), rec.diagonal())
        run = rec.close(theta)
        points = len(run["trace"])
        self.assertGreater(points, 10)
        self.assertLess(run["seconds"], 0.25 * pause * points, "validation time is not optimizer time")
        for key in ("passes", "seconds"):
            values = [p[key] for p in run["trace"]]
            self.assertEqual(values, sorted(values), key)
        self.assertEqual(run["passes_by_type"], {"loss_grad": info["evaluations"], "curvature": 0, "hess_vec": 0,
                                                 "column_counts": 1})


class WarmStart(unittest.TestCase):
    def test_warm_start_is_the_counting_solution(self):
        _, counts = counting_problem(4_000, seed=37)
        layout = Layout(2, 12)
        champ, patch, _, _ = world(3_000, layout, seed=38)
        zero = np.zeros(len(patch))
        t2 = pooled.tau2(counts, 50.0)
        R = pooled.table(counts, 50.0, t2)
        for name, blocks in MODELS.items():
            used = np.isin(logistic.GROUP_BLOCK, blocks)
            h = pooled.draft(pooled.Model(counts, 50.0, t2, np.where(used[:, None, None], R, 0.0), 1.0), champ, patch)
            warm = q14.warm_start(layout, blocks, counts, 50.0)
            self.assertGreater(np.abs(h).max(), 0.5, f"{name}: the counting draft score is not trivial")
            self.assertLess(np.abs(logistic.logits(layout, blocks, warm, champ, patch, zero) - h).max(), 1e-12, name)
            self.assertFalse(np.any(warm[~block_mask(layout, *blocks)]), f"{name}: unused blocks are 0")


class Selection(unittest.TestCase):
    """§5.1's rule on hand-built seconds to the target."""

    def test_rule(self):
        def winner(times):
            return q14.select(times)["winner"]

        clear = {"lbfgs_pc": {"eb": 10.0, "weak": 20.0}, "newton_cg": {"eb": 12.0, "weak": 25.0},
                 "lbfgs_raw": {"eb": None, "weak": None}, "adam": {"eb": 5.0, "weak": None}}
        self.assertEqual(winner(clear), "lbfgs_pc", "fastest at both settings; Adam missed one setting")
        self.assertEqual(q14.select(clear)["ineligible"], ["adam", "lbfgs_raw"])
        close = {"adam": {"eb": 10.0, "weak": 10.0}, "newton_cg": {"eb": 11.9, "weak": 12.0}, "lbfgs_pc": {"eb": 30.0, "weak": 30.0}}
        self.assertEqual(winner(close), "newton_cg", "a deterministic method within 20% beats Adam")
        slow = {"adam": {"eb": 10.0, "weak": 10.0}, "newton_cg": {"eb": 11.0, "weak": 12.5}}
        self.assertEqual(winner(slow), "adam", "25% slower at one setting is not within 20%")
        split = {"lbfgs_pc": {"eb": 10.0, "weak": 30.0}, "newton_cg": {"eb": 15.0, "weak": 20.0}}
        self.assertEqual(winner(split), "newton_cg", "no one fastest at both: the least total time")
        self.assertIn("no optimizer was fastest", q14.select(split)["reason"])
        self.assertIsNone(winner({"adam": {"eb": None, "weak": 3.0}}))


class PlantedRecovery(unittest.TestCase):
    """A model fitted on a world with planted effects recovers them: gauge-fixed fitted and planted
    coefficients differ by sampling error, whose standard error is 1 / sqrt(n w) for a column with n
    games at mean curvature w. Slots draw independently from 6 champions, so the design is not
    collinear and there are 12 times fewer columns than games, where the logistic MLE is close to
    unbiased. The weak penalty shrinks a cell by under 2%."""

    def test_each_model_recovers_its_planted_effects(self):
        layout = Layout(1, 6)
        n = 20_000
        rng = np.random.default_rng(40)
        champ = rng.integers(6, size=(n, 10)).astype(np.uint8)
        patch = np.zeros(n, np.uint8)
        offset = rng.normal(0.0, 0.1, n)
        counts = logistic.column_counts(layout, champ, patch)
        seen = counts > 0
        penalty = np.full(layout.size, 4.0)
        for model, planted in (("LR1", "LR1"), ("LR2", "LR2"), ("LR2E", "LR2E"), ("LR3", "LR3"), ("LR3", "LR2")):
            truth = np.where(block_mask(layout, *MODELS[planted]) & seen, rng.normal(0.0, 0.4, layout.size), 0.0)
            p = sigmoid(logistic.logits(layout, MODELS[planted], truth, champ, patch, offset))
            y = (rng.random(n) < p).astype(np.float64)
            theta, _, _ = fit(Problem(layout, MODELS[model], champ, patch, offset, y, penalty), "lbfgs_pc")
            se = 1 / np.sqrt(np.maximum(counts, 1) * np.mean(p * (1 - p)))
            z = (logistic.gauge_fix(layout, theta, counts) - logistic.gauge_fix(layout, truth, counts)) / se
            for block in MODELS[model]:
                with self.subTest(model=model, planted=planted, block=block):
                    zb = z[block_mask(layout, block) & seen]
                    self.assertLess(np.abs(zb).max(), 4.0, "within 4 standard errors")
                    self.assertTrue(0.6 < np.sqrt(np.mean(zb ** 2)) < 1.3, f"errors at the scale of the SE: {np.sqrt(np.mean(zb ** 2)):.3f}")


def synthetic_data(games, seed):
    """A Data in memory from tests/test_counting.world: the first 80% of games train, the rest validate."""
    champ, patch, platform, y, player = counting_world(games, 600, seed)
    tr, va = slice(0, games * 4 // 5), slice(games * 4 // 5, None)
    fold = lambda s: q14.Fold(champ[s], patch[s], platform[s], y[s].astype(np.float64))
    return q14.Data(fold(tr), fold(va), np.arange(games)[tr] * 7 + 3, player[va], (2, 12, 3), {}, [])


class Isolation(unittest.TestCase):
    def test_outcomes_outside_the_training_problem_change_no_fitted_value(self):
        data = synthetic_data(6_000, seed=39)
        games = 3_000
        penalty = logistic.penalty_vector(Layout(2, 12), 12.5, np.full(25, 100.0))
        inside = splits.subsample(data.rowid, np.ones(len(data.train.y), bool), games, splits.SUBSAMPLE_KEYS[0])
        outside = data._replace(train=data.train._replace(y=np.where(inside, data.train.y, 1 - data.train.y)),
                                validation=data.validation._replace(y=1 - data.validation.y))
        one_inside = data.train.y.copy()
        one_inside[np.flatnonzero(inside)[0]] = 1 - one_inside[np.flatnonzero(inside)[0]]
        problem, alpha, warm, _ = q14.benchmark_problem(data, games, penalty)
        problem_o, alpha_o, warm_o, _ = q14.benchmark_problem(outside, games, penalty)
        _, _, warm_i, _ = q14.benchmark_problem(data._replace(train=data.train._replace(y=one_inside)), games, penalty)
        for field in ("champ", "patch", "offset", "y"):
            np.testing.assert_array_equal(getattr(problem_o, field), getattr(problem, field), err_msg=field)
        np.testing.assert_array_equal(alpha_o, alpha)
        np.testing.assert_array_equal(warm_o, warm)
        self.assertFalse(np.array_equal(warm_i, warm), "one training outcome does change the warm start")
        self.assertTrue(np.array_equal(fit(problem_o, "lbfgs_pc", warm_o)[0], fit(problem, "lbfgs_pc", warm)[0]),
                        "fitted bits")


def p0_arrays(root, games, seed):
    """A P0 arrays directory with the fields scripts/q1_4/logistic.py reads and its manifest, from
    tests/test_counting.world. About a sixth of the games are under 15 minutes. Every test-fold outcome
    is 7, which no loaded outcome may hold. Returns the Q1.2 selection manifest it implies, the
    selection and the rowids."""
    champ, patch, platform, y, player = counting_world(games, 2_000, seed)
    duration = np.random.default_rng(seed).integers(600, 2400, games).astype(np.int32)
    rowid = np.arange(games, dtype=np.int64) * 3 + 11
    blue_win = np.where(splits.folds(rowid) == splits.TEST, 7, y).astype(np.int8)
    fields = {"duration": duration, "rowid": rowid, "champ": champ, "patch": patch, "platform": platform,
              "blue_win": blue_win, "player": player}
    root.mkdir(parents=True)
    for name, a in fields.items():
        np.save(root / f"{name}.npy", a)
    manifest = {"built_at": "synthetic", "limit": None, "n_games": games, "source": {"sha256": "0" * 64},
                "code": {"git_head": None}, "arrays": {name: {"sha256": sha256(root / f"{name}.npy")} for name in fields},
                "codes": {"patch": ["16.19", "16.20"], "champion": [[k, f"c{k}"] for k in range(12)], "platform": ["A", "B", "C"]}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    keep = duration >= 900
    return {"mask_sha256": hashlib.sha256(keep.astype(np.uint8).tobytes()).hexdigest()}, keep, rowid


class EndToEnd(unittest.TestCase):
    """Both modes and the report on a small P0 arrays directory, so that a crash cannot first appear at
    the end of the real run."""

    def test_load_both_modes_and_the_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "arrays", Path(tmp) / "out"
            selection_manifest, keep, rowid = p0_arrays(root, 24_000, seed=41)
            data = q14.load(root, selection_manifest)
            fold = splits.folds(rowid)
            for name, f, got in (("train", splits.TRAIN, data.train), ("validation", splits.VALIDATION, data.validation)):
                rows = np.flatnonzero(keep & (fold == f))
                self.assertEqual(len(got.y), len(rows), name)
                np.testing.assert_array_equal(got.champ, np.load(root / "champ.npy")[rows], err_msg=name)
                self.assertTrue(np.isin(got.y, (0.0, 1.0)).all(), f"{name}: no test-fold outcome was loaded")
            np.testing.assert_array_equal(data.rowid, rowid[keep & (fold == splits.TRAIN)])
            np.testing.assert_array_equal(data.player, np.load(root / "player.npy")[keep & (fold == splits.VALIDATION)])
            self.assertEqual(data.shape, (2, 12, 3))

            reference = counting.tau2(counting.count(*data.train, data.shape), 50.0)
            with contextlib.redirect_stdout(io.StringIO()):
                controls = q14.controls(data, reference, priors=(5.0, 20.0, 50.0))
                bench = q14.bench(data, reference, games=5_000, threads=2, scale=q14.Scaling((1, 2), (1, 2), 20_000, 2))
            out.mkdir()
            q14.write(controls, out / "controls.json")
            q14.write(bench, out / "optimizers.json")
            controls, bench = (json.loads((out / f"{name}.json").read_text(encoding="utf-8")) for name in ("controls", "optimizers"))

        for r in (controls, bench):
            self.assertEqual([h["check"] for h in r["hard"] if not h["ok"]], [], "every hard check passes")
            names = " | ".join(h["check"] for h in r["hard"])
            for check in ("test-fold games among the rows read for blue_win", "tau2 at m = 50", "peak private memory",
                          "selection mask SHA-256"):
                self.assertIn(check, names)
        self.assertIn("swap antisymmetry", " | ".join(h["check"] for h in controls["hard"]))
        self.assertEqual(set(controls["families"]), {"count_strength", "count_pairs", "pooled"})
        self.assertEqual([len(f["grid"]) for f in controls["families"].values()], [3, 3, 3])
        self.assertEqual(set(controls["paired"]), {"count_pairs - count_strength", "pooled - count_pairs", "pooled - count_strength"})

        self.assertTrue(bench["smoke"])
        self.assertEqual(set(bench["settings"]), {"eb", "weak"})
        for setting in bench["settings"].values():
            self.assertEqual(len(setting["runs"]), 8)
            self.assertLess(setting["tight_relative_spread"], 1e-10)
            for run in setting["runs"].values():
                self.assertEqual(set(run["to_gap"]), {"0.0001", "1e-06", "1e-08", "1e-10"})
        self.assertEqual(set(bench["selection"]["times"]), {"lbfgs_pc", "newton_cg", "lbfgs_raw", "adam"})
        self.assertIn(bench["selection"]["winner"], {"lbfgs_pc", "newton_cg", "lbfgs_raw"})
        self.assertEqual([x["workers"] for x in bench["scaling"]["processes"]], [1, 2])
        self.assertEqual(set(bench["timing"]["loss_grad_subsample"]), {"1", "2"})

        md_controls, md_bench = report.render_controls(controls), report.render_optimizers(bench)
        for md in (md_controls, md_bench):
            self.assertIn("## Hard checks", md)
            self.assertNotIn("**NO**", md)
        self.assertIn("**Smoke run.**", md_bench)
        self.assertIn(f"**Winner: {bench['selection']['winner']}.**", md_bench)
        self.assertIn("pooled control - count_pairs", md_controls)


if __name__ == "__main__":
    unittest.main()
