"""The low-rank and hybrid models of src/lowrank.py (docs/research/Q1.4_M5.md §2.5 to §2.7, §4, §5, §9.8), on
synthetic drafts.

Expected values come from independent constructions: phi read by the layout the brief documents, tables
built cell by cell from means over seen champions, the dense design matrix of tests/test_logistic.dense, the
spectral Huber penalty written in its minimization form with numpy's SVD, finite differences, and LR3's own
pass in src/logistic.py. Fits use scipy's L-BFGS-B directly on the objective. The mutation checks at the end
patch one piece of the module at a time and show that the checks above see each change."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from scipy import optimize

from scripts.q1_3 import counting
from scripts.q1_4 import spectral as sp
from src import logistic
from src import lowrank as lr
from src.logistic import BLOCKS, GROUPS, ROLES, Layout, Problem
from tests.test_logistic import dense, world

LR3 = logistic.MODELS["LR3"]
FORMS_K = (("lowrank", 2), ("factorized", 2), ("convex", 0))
LANE_G, PAIR_G = 2, 9
SWAP = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]


def lane(g):
    return GROUPS[g][0] == GROUPS[g][1]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def unpack(spec, phi):
    """Strengths, [(P_g, Q_g)] and (25, K, K) tables of phi, read by the layout of the brief."""
    P, K = spec.layout
    k = spec.k
    pos = P * ROLES * K
    strengths, factors, tables = phi[:pos], None, None
    if spec.form != "convex":
        factors = []
        for _ in range(25):
            Pg = phi[pos:pos + K * k].reshape(K, k)
            Qg = phi[pos + K * k:pos + 2 * K * k].reshape(K, k)
            factors.append((Pg, Qg))
            pos += 2 * K * k
    if spec.form != "lowrank":
        tables = phi[pos:pos + 25 * K * K].reshape(25, K, K)
        pos += 25 * K * K
    assert pos == len(phi), "phi has exactly the documented length"
    return strengths, factors, tables


def centred_rows(X, seen_r):
    """X with the mean over seen rows subtracted from each seen row and unseen rows zeroed."""
    out = np.zeros_like(X, dtype=np.float64)
    rows = [c for c in range(len(X)) if seen_r[c]]
    if rows:
        mean = sum(X[c] for c in rows) / len(rows)
        for c in rows:
            out[c] = X[c] - mean
    return out


def centre2(M, seen_a, seen_b):
    return centred_rows(centred_rows(M, seen_a).T, seen_b).T


def explicit_L(spec, factors, g):
    a, b, _ = GROUPS[g]
    Pt, Qt = centred_rows(factors[g][0], spec.seen[a]), centred_rows(factors[g][1], spec.seen[b])
    K, k = Pt.shape
    M = np.array([[sum(Pt[c, j] * Qt[d, j] for j in range(k)) for d in range(K)] for c in range(K)])
    return M - M.T if lane(g) else M


def explicit_theta(spec, phi):
    P, K = spec.layout
    strengths, factors, tables = unpack(spec, phi)
    out = np.zeros(spec.layout.size)
    out[:P * ROLES * K] = strengths
    for g in range(25):
        T = np.zeros((K, K))
        if factors is not None:
            L = explicit_L(spec, factors, g)
            for c in range(K):
                for d in range(K):
                    if not lane(g) or c < d:
                        T[c, d] = L[c, d]
        if tables is not None:
            T = T + tables[g]
        out[P * ROLES * K + g * K * K:P * ROLES * K + (g + 1) * K * K] = T.ravel()
    return out


def soft(M, tau):
    U, s, Vt = np.linalg.svd(M)
    return (U * np.maximum(s - tau, 0.0)) @ Vt


def explicit_huber(spec, g, beta):
    """min over centred L of gamma ||L||_* + (mu/2)||beta - L||^2, lanes by §2.6: (gamma/2)||L||_* +
    (mu/4)||A - L||^2 + (mu/2)||lower triangle and diagonal||^2."""
    a, b, _ = GROUPS[g]
    gamma, mu = spec.gamma[g], spec.mu[g]
    if lane(g):
        A = np.triu(beta, 1) - np.triu(beta, 1).T
        low = np.tril(beta)
        L = soft(centre2(A, spec.seen[a], spec.seen[a]), gamma / mu)
        nuc = np.linalg.svd(L, compute_uv=False).sum()
        return gamma / 2 * nuc + mu / 4 * np.sum((A - L) ** 2) + mu / 2 * np.sum(low ** 2)
    L = soft(centre2(beta, spec.seen[a], spec.seen[b]), gamma / mu)
    return gamma * np.linalg.svd(L, compute_uv=False).sum() + mu / 2 * np.sum((beta - L) ** 2)


def dense_objective(spec, w, phi):
    theta = explicit_theta(spec, phi)
    eta = w.offset + dense(spec.layout, w.champ, w.patch, BLOCKS) @ theta
    strengths, factors, tables = unpack(spec, phi)
    F = np.sum(np.logaddexp(0.0, eta) - w.y * eta) + spec.strength_lambda / 2 * np.sum(strengths ** 2)
    if factors is not None:
        F += sum(spec.gamma[g] / 2 * (np.sum(P ** 2) + np.sum(Q ** 2)) for g, (P, Q) in enumerate(factors))
    if spec.form == "factorized":
        F += sum(spec.mu[g] / 2 * np.sum(tables[g] ** 2) for g in range(25))
    if spec.form == "convex":
        F += sum(explicit_huber(spec, g, tables[g]) for g in range(25))
    return F


class World:
    """Drafts of tests/test_logistic.world on Layout(1, 8) with independent slots (lanes with equal codes
    read nothing), champion 7 never drafted, and a seen mask with role-specific gaps."""

    def __init__(self, games=300, seed=1, layout=Layout(1, 8)):
        self.layout = layout
        self.champ, self.patch, self.offset, self.y = world(games, layout, seed, pool=layout.champions - 1, distinct=False)
        K = layout.champions
        self.seen = np.ones((ROLES, K), bool)
        self.seen[:, K - 1] = False
        self.seen[2, 1] = False
        self.seen[4, 3] = False
        self.problem = Problem(layout, LR3, self.champ, self.patch, self.offset, self.y, np.zeros(layout.size))

    def spec(self, form, k, seed=0, gamma=None, mu=None):
        rng = np.random.default_rng(seed)
        return lr.make_spec(self.layout, form, k, self.seen, 3.0, rng.uniform(0.5, 2.0, 25) if gamma is None else gamma,
                            rng.uniform(1.0, 5.0, 25) if mu is None else mu)

    def data_pass(self, spec):
        return lr.cpu_pass(lr.data_problem(spec, self.problem))

    def phi(self, spec, seed=1, scale=0.3):
        return np.random.default_rng(seed).normal(0.0, scale, lr.size(spec))


def mixed_convex(w, seed=3):
    """A convex Spec and beta where SVT is active in even groups (tau between s_3 and s_4 of the centred
    table, between the second and third pair for a lane, whose singular values come in equal pairs) and
    inactive in odd ones (tau = 1.5 s_1)."""
    spec = w.spec("convex", 0, seed)
    phi = w.phi(spec, seed)
    _, _, tables = unpack(spec, phi)
    gamma = np.empty(25)
    for g, (a, b, _) in enumerate(GROUPS):
        A = np.triu(tables[g], 1) - np.triu(tables[g], 1).T if lane(g) else tables[g]
        s = np.linalg.svd(centre2(A, spec.seen[a], spec.seen[b]), compute_uv=False)
        cut = 4 if lane(g) else 3
        tau = (s[cut - 1] + s[cut]) / 2 if g % 2 == 0 else 1.5 * s[0]
        gamma[g] = tau * spec.mu[g]
    return spec._replace(gamma=gamma), phi


def fit(spec, data_pass, phi0, scale, maxiter=5000):
    """L-BFGS-B on the objective in u = sqrt(scale) phi, to a tight stop."""
    root = np.sqrt(scale)

    def fun(u):
        f, g = lr.objective(spec, data_pass, u / root)
        return f, g / root

    res = optimize.minimize(fun, phi0 * root, jac=True, method="L-BFGS-B",
                            options={"maxcor": 10, "ftol": 1e-15, "gtol": 1e-11, "maxiter": maxiter, "maxfun": 2 * maxiter})
    return res.x / root, res


def planted(layout, games, seed, tables):
    """Independent-slot drafts with outcomes drawn from strengths N(0, 0.3^2) and the given full tables."""
    champ, patch, offset, _ = world(games, layout, seed, distinct=False)
    rng = np.random.default_rng(seed + 1000)
    truth = np.zeros(layout.size)
    truth[:layout.strength_size] = rng.normal(0.0, 0.3, layout.strength_size)
    for g, T in tables.items():
        truth[layout.group_slice(g)] = (np.triu(T, 1) if lane(g) else T).ravel()
    p = sigmoid(logistic.logits(layout, LR3, truth, champ, patch, offset))
    y = (rng.random(games) < p).astype(np.float64)
    cc = logistic.column_counts(layout, champ, patch)
    return Problem(layout, LR3, champ, patch, offset, y, np.zeros(layout.size)), cc, sp.role_counts(layout, cc) > 0


def eb_lambda(problem):
    """1 / (16 tau2) from the counting fit of the same games, as scripts/q1_4/logistic.penalties."""
    counts = counting.count(problem.champ, problem.patch, np.zeros(len(problem.y), np.uint8), problem.y,
                            (*problem.layout, 1))
    return 1 / (16 * counting.tau2(counts, 50.0))


def spectral_factors(spec, theta_ref):
    """Balanced factors of each centred table of theta_ref truncated at rank k (lane 2k)."""
    K = spec.layout.champions
    out = np.zeros((25, 2, K, spec.k))
    for g, (a, b, _) in enumerate(GROUPS):
        out[g] = sp.spectral_start(centre2(sp.table(spec.layout, theta_ref, g), spec.seen[a], spec.seen[b]), spec.k, lane(g))
    return out


def rank1(rng, K, sd, is_lane):
    M = np.outer(rng.normal(0, sd, K), rng.normal(0, sd, K))
    return M - M.T if is_lane else M


# Check functions: each returns its error over its tolerance, so a value above 1 is a failure.

def map_error(w, spec, phi):
    return float(np.abs(lr.theta(spec, phi) - explicit_theta(spec, phi)).max()) / 1e-12


def objective_error(w, spec, phi):
    F, _ = lr.objective(spec, w.data_pass(spec), phi)
    ref = dense_objective(spec, w, phi)
    return abs(F - ref) / abs(ref) / 1e-12


def gradient_error(w, spec, phi, coords=(), directions=3, seed=7):
    """Central finite differences along random directions and along the given coordinates. A coordinate's
    error is relative to max(|g_j|, 1e-3 max|g|): the floor keeps rounding error, about eps F / h, out of
    coordinates whose gradient is near 0."""
    dp = w.data_pass(spec)
    F, g = lr.objective(spec, dp, phi)
    rng = np.random.default_rng(seed)
    h = 1e-5
    worst = 0.0

    def fd(d):
        return (lr.objective(spec, dp, phi + h * d)[0] - lr.objective(spec, dp, phi - h * d)[0]) / (2 * h)

    for _ in range(directions):
        d = rng.normal(size=len(phi))
        worst = max(worst, abs(fd(d) - g @ d) / abs(g @ d))
    floor = 1e-3 * np.abs(g).max()
    for j in coords:
        e = np.zeros(len(phi))
        e[j] = 1.0
        worst = max(worst, abs(fd(e) - g[j]) / max(abs(g[j]), floor))
    return worst / 1e-6


def centre_error(w, spec, phi):
    """Row and column sums of L over seen champions, and any nonzero entry of an unseen row or column."""
    L, _ = lr.decompose(spec, phi)
    worst = 0.0
    for g, (a, b, _) in enumerate(GROUPS):
        rows, cols = spec.seen[a], spec.seen[b]
        worst = max(worst, np.abs(L[g][rows][:, cols].sum(1)).max(), np.abs(L[g][rows][:, cols].sum(0)).max(),
                    np.abs(L[g][~rows]).max(initial=0.0), np.abs(L[g][:, ~cols]).max(initial=0.0))
    return worst / 1e-12


def lane_huber_error(w):
    """A lane and a bipartite table under tau above every singular value: the penalty is (mu/2)||beta||^2."""
    spec = w.spec("convex", 0, 11, gamma=np.full(25, 1e6))
    worst = 0.0
    for g in (LANE_G, PAIR_G):
        beta = np.random.default_rng(g).normal(0, 0.4, (8, 8))
        phi = lr.pack(spec, np.zeros(spec.layout.strength_size), tables=np.eye(25)[g][:, None, None] * beta)
        worst = max(worst, abs(lr.penalty(spec, phi)[0] - spec.mu[g] / 2 * np.sum(beta ** 2)) / (spec.mu[g] / 2 * np.sum(beta ** 2)))
    return worst / 1e-12


def group_coords(spec, g):
    """Indices in phi of every coordinate of group g: its factors and its table cells."""
    index = np.arange(lr.size(spec))
    _, factors, tables = lr.parts(spec, index)
    out = []
    if factors is not None:
        out += list(factors[g].ravel())
    if tables is not None:
        out += list(tables[g].ravel())
    return out


class Maps(unittest.TestCase):
    def test_theta_equals_tables_built_cell_by_cell(self):
        w = World()
        for form, k in FORMS_K:
            spec = w.spec(form, k)
            phi = w.phi(spec)
            self.assertLess(map_error(w, spec, phi), 1.0, form)
            if form == "lowrank":
                th = lr.theta(spec, phi)
                for g in range(5):
                    T = th[spec.layout.group_slice(g)].reshape(8, 8)
                    np.testing.assert_array_equal(np.tril(T), 0.0, f"lane {g} stores only its strict upper triangle")
                    self.assertGreater(np.abs(np.triu(T, 1)).max(), 1e-3)
            if form == "convex":
                np.testing.assert_array_equal(lr.theta(spec, phi), phi, "convex phi is laid out as theta")

    def test_objective_matches_the_dense_reference(self):
        w = World()
        for form, k in FORMS_K:
            spec = w.spec(form, k)
            self.assertLess(objective_error(w, spec, w.phi(spec)), 1.0, form)
        spec, phi = mixed_convex(w)
        self.assertLess(objective_error(w, spec, phi), 1.0, "convex with SVT active in some groups")


class Gradients(unittest.TestCase):
    def check(self, form, k):
        w = World()
        spec, phi = mixed_convex(w) if form == "convex" else (w.spec(form, k), None)
        phi = w.phi(spec) if phi is None else phi
        if form == "convex":
            r = lr.ranks(spec, phi)
            self.assertTrue((r[::2] > 0).all() and (r[1::2] == 0).all(), f"SVT active in even groups only: {r}")
        sample = np.random.default_rng(5).choice(lr.size(spec), 40, replace=False)
        coords = [*sample, *group_coords(spec, LANE_G), *group_coords(spec, PAIR_G)]
        self.assertLess(gradient_error(w, spec, phi, coords), 1.0, form)

    def test_lowrank(self):
        self.check("lowrank", 2)

    def test_factorized(self):
        self.check("factorized", 2)

    def test_convex(self):
        self.check("convex", 0)


class Structure(unittest.TestCase):
    def test_swap_negates_the_draft_logit_and_lanes_are_antisymmetric(self):
        w = World(2000, seed=2)
        for form, k in FORMS_K:
            spec = w.spec(form, k)
            phi = w.phi(spec, 2)
            th = lr.theta(spec, phi)
            d = logistic.logits(w.layout, LR3, th, w.champ, w.patch, w.offset) - w.offset
            s = logistic.logits(w.layout, LR3, th, w.champ[:, SWAP], w.patch, w.offset) - w.offset
            self.assertGreater(np.abs(d).max(), 1.0, f"{form}: the draft logit is not trivially zero")
            self.assertLess(np.abs(d + s).max(), 1e-12, form)
            L, R = lr.decompose(spec, phi)
            for g in range(5):
                np.testing.assert_array_equal(L[g] + L[g].T, 0.0, f"{form} lane {g}: L")
                np.testing.assert_array_equal(R[g] + R[g].T, 0.0, f"{form} lane {g}: R")

    def test_centred_tables_and_invariances(self):
        w = World()
        rng = np.random.default_rng(8)
        for form, k in FORMS_K[:2]:
            spec = w.spec(form, k)
            phi = w.phi(spec)
            self.assertLess(centre_error(w, spec, phi), 1.0, form)
            th = lr.theta(spec, phi)
            moved, null = phi.copy(), phi.copy()
            _, fm, _ = lr.parts(spec, moved)
            _, fn, _ = lr.parts(spec, null)
            for g in range(25):
                P, Q = fm[g, 0].copy(), fm[g, 1].copy()
                if lane(g):
                    Y, A = rng.normal(size=(k, k)), rng.normal(size=(k, k)) + 3 * np.eye(k)
                    Y = Y + Y.T
                    S = np.block([[np.eye(k), Y], [np.zeros((k, k)), np.eye(k)]]) @ np.block(
                        [[A, np.zeros((k, k))], [np.zeros((k, k)), np.linalg.inv(A).T]])
                    J = np.block([[np.zeros((k, k)), np.eye(k)], [-np.eye(k), np.zeros((k, k))]])
                    np.testing.assert_allclose(S @ J @ S.T, J, atol=1e-12, err_msg="S is symplectic")
                    PQ = np.hstack([P, Q]) @ S
                    fm[g, 0], fm[g, 1] = PQ[:, :k], PQ[:, k:]
                else:
                    M = rng.normal(size=(k, k)) + 3 * np.eye(k)
                    fm[g, 0], fm[g, 1] = P @ M, Q @ np.linalg.inv(M).T
                a, b, _ = GROUPS[g]
                fn[g, 0] += rng.normal(size=k)[None, :] + np.where(spec.seen[a], 0.0, 1.0)[:, None] * rng.normal(size=(8, k))
                fn[g, 1] += rng.normal(size=k)[None, :] + np.where(spec.seen[b], 0.0, 1.0)[:, None] * rng.normal(size=(8, k))
            self.assertLess(np.abs(lr.theta(spec, moved) - th).max(), 1e-12, f"{form}: P M, Q M^-T and symplectic [P Q] S")
            self.assertLess(np.abs(lr.theta(spec, null) - th).max(), 1e-12, f"{form}: 1 c^T and unseen rows are Pi's null space")

    def test_moving_main_effects_keeps_every_logit_and_centres_every_seen_block(self):
        layout = Layout(2, 12)
        champ, patch, offset, _ = world(800, layout, seed=9, pool=11)
        cc = logistic.column_counts(layout, champ, patch)
        seen = sp.role_counts(layout, cc) > 0
        seen[3, 4] = False
        theta = np.random.default_rng(10).normal(0, 0.5, layout.size)
        moved = lr.move_main_effects(layout, theta, seen)
        champ_ev, patch_ev, offset_ev, _ = world(3000, layout, seed=11)
        all_seen = np.all(seen[np.arange(10) % 5, champ_ev.astype(int)], axis=1)
        self.assertTrue(all_seen.any() and (~all_seen).any(), "both kinds of game are scored")
        before = logistic.logits(layout, LR3, theta, champ_ev, patch_ev, offset_ev)
        after = logistic.logits(layout, LR3, moved, champ_ev, patch_ev, offset_ev)
        self.assertLess(np.abs(after - before)[all_seen].max(), 1e-12, "games with every champion seen in its role")
        self.assertLess(np.abs(after - before).max(), 1e-12, "and every other game")
        for g, (a, b, _) in enumerate(GROUPS):
            T = sp.table(layout, moved, g)[np.ix_(seen[a], seen[b])]
            self.assertLess(max(np.abs(T.mean(0)).max(), np.abs(T.mean(1)).max()), 1e-12, f"group {g}")
            self.assertGreater(np.abs(T).max(), 0.1, f"group {g} keeps its interactions")

    def test_rank_is_at_most_k_and_lane_singular_values_pair(self):
        w = World()
        for k in (1, 2):
            spec = w.spec("lowrank", k)
            L, _ = lr.decompose(spec, w.phi(spec))
            for g in range(25):
                s = np.linalg.svd(L[g], compute_uv=False)
                self.assertEqual(int(np.sum(s > 1e-10 * s[0])), 2 * k if lane(g) else k, f"k={k} group {g}")
                if lane(g):
                    np.testing.assert_allclose(s[0:2 * k:2], s[1:2 * k:2], rtol=1e-10)
            np.testing.assert_array_equal(lr.ranks(spec, w.phi(spec)), [2 * k if lane(g) else k for g in range(25)])


class SoftThreshold(unittest.TestCase):
    def test_svt_is_the_prox_of_the_nuclear_norm(self):
        rng = np.random.default_rng(12)
        B = rng.normal(size=(9, 9))
        A = np.triu(B, 1) - np.triu(B, 1).T
        for M, kept in ((B, 3), (A, 4)):
            s = np.linalg.svd(M, compute_uv=False)
            tau = (s[kept - 1] + s[kept]) / 2
            L = lr.svt(M, tau)
            U, sl, Vt = np.linalg.svd(L)
            r = int(np.sum(sl > 1e-12))
            self.assertEqual(r, kept)
            W = (M - L) / tau - U[:, :r] @ Vt[:r]
            self.assertLessEqual(np.linalg.svd(W, compute_uv=False)[0], 1 + 1e-12, "||W||_2 <= 1")
            self.assertLess(np.abs(U[:, :r].T @ W).max(), 1e-12, "U_r^T W = 0")
            self.assertLess(np.abs(W @ Vt[:r].T).max(), 1e-12, "W V_r = 0")
            np.testing.assert_array_equal(lr.svt(M, 1.01 * s[0]), 0.0)
            np.testing.assert_allclose(lr.svt(M, 0.0), M, atol=1e-12)
        L = lr.svt(A, np.linalg.svd(A, compute_uv=False)[1] * 0.7)
        self.assertLess(np.abs(L + L.T).max(), 1e-12, "SVT keeps antisymmetry")

    def test_spectral_huber_is_the_minimized_hybrid_penalty(self):
        w = World()
        spec, phi = mixed_convex(w, seed=13)
        rng = np.random.default_rng(14)
        _, _, tables = lr.parts(spec, phi)
        for g in (LANE_G, PAIR_G, PAIR_G + 1):
            a, b, _ = GROUPS[g]
            only = lr.pack(spec, np.zeros(spec.layout.strength_size), tables=np.eye(25)[g][:, None, None] * tables[g])
            value, grad = lr.penalty(spec, only)
            self.assertLess(abs(value - explicit_huber(spec, g, tables[g])) / value, 1e-12, f"group {g}")
            gamma, mu = spec.gamma[g], spec.mu[g]
            beta = np.triu(tables[g], 1) - np.triu(tables[g], 1).T if lane(g) else tables[g]
            L = soft(centre2(beta, spec.seen[a], spec.seen[b]), gamma / mu)

            def hybrid(Lx):
                nuc = np.linalg.svd(Lx, compute_uv=False).sum()
                return gamma / 2 * nuc + mu / 4 * np.sum((beta - Lx) ** 2) if lane(g) else gamma * nuc + mu / 2 * np.sum((beta - Lx) ** 2)

            for _ in range(20):
                E = centre2(rng.normal(size=(8, 8)), spec.seen[a], spec.seen[b])
                E = E - E.T if lane(g) else E
                self.assertGreaterEqual(hybrid(L + 1e-3 * E), hybrid(L), f"group {g}: no centred perturbation lowers it")
            R = (np.triu(beta - L, 1) + np.tril(tables[g])) if lane(g) else beta - L
            _, _, gt = lr.parts(spec, grad)
            np.testing.assert_allclose(gt[g], mu * R, atol=1e-12, err_msg=f"group {g}: gradient mu R")
            for _ in range(5):
                step = np.eye(25)[g][:, None, None] * rng.normal(0, 0.3, (8, 8))
                other = only + lr.pack(spec, np.zeros(spec.layout.strength_size), tables=step)
                g2 = lr.penalty(spec, other)[1]
                self.assertLessEqual(np.linalg.norm(g2 - grad), mu * np.linalg.norm(other - only) * (1 + 1e-12), "mu-Lipschitz")

    def test_lane_convention(self):
        w = World()
        self.assertLess(lane_huber_error(w), 1.0)
        spec, phi = mixed_convex(w, seed=15)
        _, _, tables = lr.parts(spec, phi)
        g = 0
        beta = tables[g]
        A = np.triu(beta, 1) - np.triu(beta, 1).T
        L = soft(centre2(A, spec.seen[0], spec.seen[0]), spec.gamma[g] / spec.mu[g])
        self.assertGreater(np.abs(L).max(), 1e-3, "SVT is active in this lane")
        only = lr.pack(spec, np.zeros(spec.layout.strength_size), tables=np.eye(25)[g][:, None, None] * beta)
        expected = (spec.gamma[g] / 2 * np.linalg.svd(L, compute_uv=False).sum() + spec.mu[g] / 4 * np.sum((A - L) ** 2)
                    + spec.mu[g] / 2 * np.sum(np.tril(beta) ** 2))
        self.assertLess(abs(lr.penalty(spec, only)[0] - expected) / expected, 1e-12)


class Reductions(unittest.TestCase):
    def test_each_nesting_limit(self):
        w = World(2000, seed=16)
        rng = np.random.default_rng(17)
        strengths = rng.normal(0, 0.5, w.layout.strength_size)
        spec_m = w.spec("lowrank", 2)
        zero = lr.pack(spec_m, strengths)
        lr1 = np.zeros(w.layout.size)
        lr1[:w.layout.strength_size] = strengths
        np.testing.assert_array_equal(logistic.logits(w.layout, LR3, lr.theta(spec_m, zero), w.champ, w.patch, w.offset),
                                      logistic.logits(w.layout, logistic.MODELS["LR1"], lr1, w.champ, w.patch, w.offset),
                                      "M5.1 with zero factors is LR1 bit for bit")

        mu = rng.uniform(1.0, 5.0, 25)
        spec_c = w.spec("convex", 0, gamma=np.full(25, 1e6), mu=mu)
        phi_c = w.phi(spec_c, 18)
        lr3 = Problem(w.layout, LR3, w.champ, w.patch, w.offset, w.y, logistic.penalty_vector(w.layout, spec_c.strength_lambda, mu))
        F, g = lr.objective(spec_c, w.data_pass(spec_c), phi_c)
        F3, g3 = logistic.loss_grad(lr3, phi_c)
        self.assertLess(abs(F - F3) / F3, 1e-12, "H-C with tau above every singular value is LR3: objective")
        self.assertLess(np.abs(g - g3).max() / np.abs(g3).max(), 1e-12, "and gradient")

        spec_f = w.spec("factorized", 2, mu=mu)
        phi_m = w.phi(spec_m, 19)
        s, f, _ = lr.parts(spec_m, phi_m)
        pinned = lr.pack(spec_f, s, f)
        Fm, gm = lr.objective(spec_m, w.data_pass(spec_m), phi_m)
        Ff, gf = lr.objective(spec_f, w.data_pass(spec_f), pinned)
        self.assertEqual(Ff, Fm, "H-F with R = 0 is M5.1 bit for bit: objective")
        np.testing.assert_array_equal(gf[:len(gm)], gm, "and the gradient on (S, P, Q)")

        phi_r = w.phi(spec_f, 20)
        s, f, t = lr.parts(spec_f, phi_r)
        no_factors = lr.pack(spec_f, s, None, t)
        F, _ = lr.objective(spec_f, w.data_pass(spec_f), no_factors)
        F3, _ = logistic.loss_grad(lr3, np.concatenate([s, t.ravel()]))
        self.assertLess(abs(F - F3) / F3, 1e-12, "H-F with zero factors is LR3 with ridge mu")


class Optimality(unittest.TestCase):
    """Fits on planted worlds of Layout(1, 8) with 6,000 games: a rank-1 table in group 7 plus one large
    cell, others zero."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(23)
        T = np.outer(rng.normal(0, 0.8, 8), rng.normal(0, 0.8, 8))
        cls.low = T.copy()
        T[2, 3] += 1.5
        cls.problem, cls.cc, cls.seen = planted(Layout(1, 8), 6000, 23, {7: T})

    def convex(self, kappa_tau):
        mu = np.full(25, 10.0)
        spec = lr.make_spec(self.problem.layout, "convex", 0, self.seen, 5.0, lr.threshold(self.seen, mu, kappa_tau) * mu, mu)
        dp = lr.cpu_pass(lr.data_problem(spec, self.problem))
        zero = np.zeros(lr.size(spec))
        phi, res = fit(spec, dp, zero, lr.diagonal(spec, self.cc, zero))
        self.assertNotEqual(res.status, 1, "not stopped by the iteration cap")
        return spec, dp, phi, res

    def test_convex_fit_meets_the_optimality_conditions(self):
        spec, dp, phi, _ = self.convex(0.5)
        G = logistic.loss_grad(lr.data_problem(spec, self.problem), lr.theta(spec, phi))[1]
        L, R = lr.decompose(spec, phi)
        r = lr.ranks(spec, phi)
        self.assertGreater(r[7], 0, "SVT active in the planted group")
        self.assertEqual(int(r.sum()), int(r[7]), "and inactive elsewhere")
        scale = np.abs(logistic.loss_grad(lr.data_problem(spec, self.problem), np.zeros(spec.layout.size))[1]).max()
        K = 8
        for g in range(25):
            Gg = G[spec.layout.group_slice(g)].reshape(K, K)
            Rs = np.triu(R[g], 1) + np.tril(lr.parts(spec, phi)[2][g]) if lane(g) else R[g]
            self.assertLess(np.abs(Gg + spec.mu[g] * Rs).max(), 1e-6 * scale, f"group {g}: data gradient + mu R = 0")
        cert = lr.certificate(spec, G)
        self.assertLessEqual(cert.max(), 1 + 1e-6)
        sv = lr.certificate_spectrum(spec, G, int(r.max()) + 1)
        np.testing.assert_array_equal(sv[:, 0], cert, "the spectrum starts with the certificate")
        np.testing.assert_allclose(sv[7, :int(r[7])], 1.0, atol=1e-6, err_msg="on L's support the values are 1")
        self.assertLess(sv[7, int(r[7])], 1.0, "and the next one is below 1")
        U, s, Vt = np.linalg.svd(L[7])
        k = int(r[7])
        np.testing.assert_allclose(U[:, :k].T @ (-lr.centre(spec, 7, G[spec.layout.group_slice(7)].reshape(K, K))) @ Vt[:k].T,
                                   spec.gamma[7] * np.eye(k), atol=1e-6 * spec.gamma[7], err_msg="U_L^T (-P G) V_L = gamma I")
        for g, (a, b, _) in enumerate(GROUPS):
            beta = lr.parts(spec, phi)[2][g]
            A = np.triu(beta, 1) - np.triu(beta, 1).T if lane(g) else beta
            s_b = np.linalg.svd(centre2(A, self.seen[a], self.seen[b]), compute_uv=False)
            self.assertEqual(r[g], int(np.sum(s_b > spec.gamma[g] / spec.mu[g])), f"group {g}: rank is the count of s > tau")
            sl = np.linalg.svd(L[g], compute_uv=False)
            self.assertEqual(r[g], int(np.sum(sl > 1e-9 * max(sl[0], 1e-300))), f"group {g}: rank of L")

    def test_hybrid_recovers_the_planted_low_rank_part_and_the_large_cell(self):
        spec, _, phi, _ = self.convex(0.8)
        np.testing.assert_array_equal(lr.ranks(spec, phi), np.eye(25, dtype=int)[7], "one direction, in the planted group")
        L, R = lr.decompose(spec, phi)
        U, _, _ = np.linalg.svd(L[7])
        V, _, _ = np.linalg.svd(centre2(self.low, self.seen[2], self.seen[3]))
        self.assertGreater(sp.principal_cos2(U[:, :1], V[:, :1])[0], 0.8)
        self.assertEqual(np.unravel_index(np.abs(R[7]).argmax(), (8, 8)), (2, 3), "the planted cell is R's largest")

    def test_factorized_at_a_rank_that_cannot_bind_reaches_the_convex_optimum(self):
        spec_c, dp, phi_c, res_c = self.convex(0.25)
        K = 8
        spec_f = lr.make_spec(spec_c.layout, "factorized", K, self.seen, 5.0, spec_c.gamma, spec_c.mu)
        spec_3 = spec_c._replace(gamma=np.full(25, 1e6))
        zero = np.zeros(lr.size(spec_3))
        theta3, _ = fit(spec_3, dp, zero, lr.diagonal(spec_3, self.cc, zero))
        moved = lr.move_main_effects(spec_c.layout, theta3, self.seen)
        phi0 = lr.pack(spec_f, moved[:spec_c.layout.strength_size], spectral_factors(spec_f, moved))
        phi_f, res_f = fit(spec_f, dp, phi0, lr.diagonal(spec_f, self.cc, phi0), 20000)
        self.assertNotEqual(res_f.status, 1)
        n = len(self.problem.y)
        self.assertLessEqual((res_f.fun - res_c.fun) / n, 1e-8, "H-F reaches H-C's objective")
        self.assertGreater(lr.ranks(spec_c, phi_c).max(), 1, "the convex optimum has rank above 1 somewhere")
        G = logistic.loss_grad(lr.data_problem(spec_f, self.problem), lr.theta(spec_f, phi_f))[1]
        self.assertLessEqual(lr.certificate(spec_f, G).max(), 1 + 1e-6, "and is certified")

    def test_a_padded_zero_column_is_a_saddle_the_certificate_exposes(self):
        layout, K = self.problem.layout, 8
        gamma = lr.factor_gamma(np.full(25, 10.0), 1.0)
        spec1 = lr.make_spec(layout, "lowrank", 1, self.seen, 5.0, gamma, np.zeros(25))
        dp = lr.cpu_pass(lr.data_problem(spec1, self.problem))
        start = lr.pack(spec1, np.zeros(layout.strength_size), np.random.default_rng(24).normal(0, 0.05, (25, 2, K, 1)))
        phi1, res1 = fit(spec1, dp, start, lr.diagonal(spec1, self.cc, start))
        spec2 = spec1._replace(k=2)
        s, f, _ = lr.parts(spec1, phi1)
        padded = lr.pack(spec2, s, np.concatenate([f, np.zeros_like(f)], axis=-1))
        F, grad = lr.objective(spec2, dp, padded)
        self.assertAlmostEqual(F, res1.fun, delta=1e-9 * abs(F))
        _, gf, _ = lr.parts(spec2, grad)
        balanced = np.abs(gamma[:, None, None, None] * lr.parts(spec2, padded)[1]).max()
        self.assertLess(np.abs(gf).max(), 1e-5 * balanced, "stationary at k = 2: the gradient is small against gamma P, "
                                                           "the penalty gradient the data gradient balances")
        np.testing.assert_array_equal(gf[..., 1], 0.0, "the zero column's gradient is exactly 0")
        G = logistic.loss_grad(lr.data_problem(spec2, self.problem), lr.theta(spec2, padded))[1]
        self.assertGreater(lr.certificate(spec2, G).max(), 1.0, "the certificate fails")
        perturbed = padded.copy()
        lr.parts(spec2, perturbed)[1][..., 1] = np.random.default_rng(25).normal(0, 1e-3, (25, 2, K))
        _, res = fit(spec2, dp, perturbed, lr.diagonal(spec2, self.cc, padded), maxiter=50)
        self.assertLess((res.fun - F) / len(self.problem.y), -1e-4, "a short fit from a nearby point lowers F")


class Certify(unittest.TestCase):
    """Checkpoint C2.1's optimality record (lr.certify) on Optimality's planted world: the duality gap bounds
    F - F* from above everywhere, the Newton decrements vanish at a solution and not at an early stop, the
    directional derivative and curvature are what finite differences give, and a binding cap and a saddle are
    told apart."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(23)
        T = np.outer(rng.normal(0, 0.8, 8), rng.normal(0, 0.8, 8))
        T[2, 3] += 1.5
        cls.problem, cls.cc, cls.seen = planted(Layout(1, 8), 6000, 23, {7: T})
        mu = np.full(25, 10.0)
        cls.spec_c = lr.make_spec(cls.problem.layout, "convex", 0, cls.seen, 5.0, lr.threshold(cls.seen, mu, 0.25) * mu, mu)
        cls.pr = lr.data_problem(cls.spec_c, cls.problem)
        cls.dp = staticmethod(lr.cpu_pass(cls.pr))
        zero = np.zeros(lr.size(cls.spec_c))
        cls.phi_c, cls.res_c = fit(cls.spec_c, lr.cpu_pass(cls.pr), zero, lr.diagonal(cls.spec_c, cls.cc, zero))
        cls.zero = zero

    def factorized(self, k=8, maxiter=20000):
        spec_f = lr.make_spec(self.spec_c.layout, "factorized", k, self.seen, 5.0, self.spec_c.gamma, self.spec_c.mu)
        spec_3 = self.spec_c._replace(gamma=np.full(25, 1e6))
        theta3, _ = fit(spec_3, self.dp, self.zero, lr.diagonal(spec_3, self.cc, self.zero))
        moved = lr.move_main_effects(self.spec_c.layout, theta3, self.seen)
        phi0 = lr.pack(spec_f, moved[:self.spec_c.layout.strength_size], spectral_factors(spec_f, moved))
        return (spec_f, *fit(spec_f, self.dp, phi0, lr.diagonal(spec_f, self.cc, phi0), maxiter))

    def test_convex_optimum_passes_and_the_gap_bounds_any_point(self):
        c = lr.certify(self.spec_c, self.phi_c, self.pr)
        F = abs(c["f"])
        self.assertEqual([g["rank"] for g in c["groups"]], lr.ranks(self.spec_c, self.phi_c).tolist())
        self.assertLessEqual(c["stationarity"]["decrement"] / F, 1e-12)
        self.assertLess(c["off_support"]["max"], 1.0)
        self.assertEqual(c["off_support"]["decrement"], 0.0)
        gap = c["duality_gap"]
        self.assertGreaterEqual(gap["gap"], -1e-12 * F, "weak duality, up to rounding")
        self.assertLessEqual(gap["gap_per_game"], 1e-8)
        self.assertLess(abs(gap["gap"] - gap["scaling_term"]), 0.5 * gap["scaling_term"] + 1e-9 * F,
                        "the gap at a solution is the first-order cost of scaling the dual point into the feasible set")
        for maxiter, seed in ((5, None), (40, None), (0, 1)):
            phi = self.phi_c + np.random.default_rng(seed).normal(0, 0.05, len(self.phi_c)) if seed else \
                fit(self.spec_c, self.dp, self.zero, lr.diagonal(self.spec_c, self.cc, self.zero), maxiter=maxiter)[0]
            ce = lr.certify(self.spec_c, phi, self.pr)
            self.assertGreaterEqual(ce["duality_gap"]["gap"], ce["f"] - self.res_c.fun - 1e-9 * F, "the gap bounds F - F*")
            self.assertGreater(ce["stationarity"]["decrement"] + ce["off_support"]["decrement"], 1e-12 * F,
                               "an unconverged point fails the decrement checks")

    def test_derivative_and_curvature_are_the_finite_differences_along_each_direction(self):
        spec_f, phi, _ = self.factorized(maxiter=60)
        c = lr.certify(spec_f, phi, self.pr)
        lay, K = spec_f.layout, 8
        th = lr.theta(spec_f, phi)
        sup = lr.support(spec_f, phi)
        L, _ = lr.decompose(spec_f, phi)
        checked = 0
        for g in (0, 7):
            U, s, V = sup[g]
            for E, rec in zip(lr.directions(U, V, lr.is_lane(g)), c["groups"][g]["on_support"]):
                v = np.zeros(lay.size)
                v[lay.group_slice(g)] = lr.stored(E, lr.is_lane(g)).ravel()
                t = 1e-3
                fp, fm, f0 = self.dp(th + t * v)[0], self.dp(th - t * v)[0], self.dp(th)[0]
                self.assertAlmostEqual((fp - fm) / (2 * t), rec["derivative"] - spec_f.gamma[g], delta=1e-5 * abs(rec["curvature"]))
                self.assertAlmostEqual((fp - 2 * f0 + fm) / t ** 2, rec["curvature"], delta=1e-3 * rec["curvature"])
                half = 0.5 if lr.is_lane(g) else 1.0
                grow = half * (np.linalg.svd(L[g] + t * E, compute_uv=False).sum() - np.linalg.svd(L[g], compute_uv=False).sum())
                self.assertAlmostEqual(grow, t, delta=1e-6, msg="the penalty grows by gamma t along E")
                checked += 1
        self.assertGreater(checked, 2)

    def test_factorized_at_a_cap_that_cannot_bind_is_certified(self):
        spec_f, phi_f, res_f = self.factorized()
        c = lr.certify(spec_f, phi_f, self.pr)
        cc = lr.certify(self.spec_c, self.phi_c, self.pr)
        F = abs(c["f"])
        self.assertEqual([g["rank"] for g in c["groups"]], [g["rank"] for g in cc["groups"]])
        self.assertEqual(c["off_support"]["cap_binds"], [])
        self.assertLessEqual(c["stationarity"]["decrement"] / F, 1e-12)
        self.assertLessEqual(c["off_support"]["decrement"] / F, 1e-12)
        self.assertGreaterEqual(c["duality_gap"]["gap"], res_f.fun - self.res_c.fun - 1e-9 * F,
                                "the gap bounds F_HF - F_HC, since the convex optimum bounds every factor form")
        self.assertGreaterEqual(c["balance_excess"], -1e-9 * F)
        self.assertLess(c["stationarity"]["max_deviation_over_floor"], 30,
                        "the on-support deviation sits within a small factor of the tight stop's float64 floor")

    def test_a_binding_cap_and_a_saddle_are_told_apart(self):
        spec_1, phi_1, res_1 = self.factorized(k=1)
        c1 = lr.certify(spec_1, phi_1, self.pr)
        self.assertGreater(len(c1["off_support"]["cap_binds"]), 0, "rank 1 cannot hold the convex optimum")
        self.assertLessEqual(c1["stationarity"]["decrement"] / abs(c1["f"]), 1e-12, "but the fit is stationary on its support")
        self.assertGreater(c1["duality_gap"]["gap"], res_1.fun - self.res_c.fun - 1e-9 * abs(c1["f"]))
        self.assertGreater(res_1.fun - self.res_c.fun, 1e-6 * len(self.problem.y), "and the cap costs objective")
        layout, K = self.problem.layout, 8
        gamma = lr.factor_gamma(np.full(25, 10.0), 1.0)
        spec1 = lr.make_spec(layout, "lowrank", 1, self.seen, 5.0, gamma, np.zeros(25))
        start = lr.pack(spec1, np.zeros(layout.strength_size), np.random.default_rng(24).normal(0, 0.05, (25, 2, K, 1)))
        phi1, _ = fit(spec1, self.dp, start, lr.diagonal(spec1, self.cc, start))
        spec2 = spec1._replace(k=2)
        s, f, _ = lr.parts(spec1, phi1)
        padded = lr.pack(spec2, s, np.concatenate([f, np.zeros_like(f)], axis=-1))
        c2 = lr.certify(spec2, padded, self.pr)
        self.assertLessEqual(c2["stationarity"]["decrement"] / abs(c2["f"]), 1e-12, "stationary on its support")
        self.assertGreater(c2["off_support"]["decrement"] / abs(c2["f"]), 1e-12, "a saddle: a direction below the cap would enter")


class PlantedRecovery(unittest.TestCase):
    """M5.1 at the empirical-Bayes factor penalty of each world (§4.7: gamma = sqrt(lambda), lanes
    sqrt(2 lambda), lambda = 1 / (16 tau2) from the world's own counting fit). The noise edge of a table is
    4 sqrt(K / n), the bulk edge of a K x K matrix of independent cell errors with standard deviation
    2 / sqrt(n), a cell's log-odds standard error near p = 1/2, at n the mean games per seen cell (§2.8).
    Structure is detectable only above it, and the factor penalty only shrinks, so a world without
    interactions must leave every fitted singular value below the edge, while a planted world must show
    exactly its planted rank above it."""

    def fit(self, tables, seed, k):
        problem, cc, seen = planted(Layout(1, 8), 6000, seed, tables)
        gamma = lr.factor_gamma(eb_lambda(problem), 1.0)
        spec = lr.make_spec(problem.layout, "lowrank", k, seen, 12.5, gamma, np.zeros(25))
        dp = lr.cpu_pass(lr.data_problem(spec, problem))
        start = lr.pack(spec, np.zeros(problem.layout.strength_size), np.random.default_rng(seed).normal(0, 0.05, (25, 2, 8, k)))
        phi, res = fit(spec, dp, start, lr.diagonal(spec, cc, start))
        self.assertNotEqual(res.status, 1)
        L, _ = lr.decompose(spec, phi)
        edge = np.array([4 * np.sqrt(seen[a].sum() / sp.cell_counts(problem.layout, cc, g)[np.ix_(seen[a], seen[b])].mean())
                         for g, (a, b, _) in enumerate(GROUPS)])
        return spec, L, edge, seen

    def test_planted_subspaces_are_recovered_and_no_rank_is_invented(self):
        rng = np.random.default_rng(26)
        tables = {0: rank1(rng, 8, 0.7, True), 7: rank1(rng, 8, 0.7, False), 20: rank1(rng, 8, 0.7, False)}
        spec, L, edge, seen = self.fit(tables, 27, 1)
        for g in range(25):
            s = np.linalg.svd(L[g], compute_uv=False)
            planted_rank = (2 if lane(g) else 1) if g in tables else 0
            self.assertEqual(int(np.sum(s > edge[g])), planted_rank, f"group {g}: dimensions above the noise edge")
        for g, T in tables.items():
            a, b, _ = GROUPS[g]
            r = 2 if lane(g) else 1
            U, _, Vt = np.linalg.svd(L[g])
            Ut, _, Vtt = np.linalg.svd(centre2(T, seen[a], seen[b]))
            self.assertGreater(sp.principal_cos2(U[:, :r], Ut[:, :r]).min(), 0.8, f"group {g}: column space")
            self.assertGreater(sp.principal_cos2(Vt[:r].T, Vtt[:r].T).min(), 0.8, f"group {g}: row space")

        _, L0, edge0, _ = self.fit({}, 28, 2)
        largest = max(np.linalg.svd(L0[g], compute_uv=False)[0] / edge0[g] for g in range(25))
        self.assertLess(largest, 1.0, "no fitted singular value reaches the noise edge without interactions")


class Determinism(unittest.TestCase):
    def test_objective_is_bit_identical_for_any_thread_count(self):
        w = World(1000, seed=29)
        with mock.patch.object(logistic, "CHUNK", 256):
            for form, k in FORMS_K:
                spec = w.spec(form, k)
                phi = w.phi(spec, 30)
                pr = lr.data_problem(spec, w.problem)
                F1, g1 = lr.objective(spec, lr.cpu_pass(pr, 1), phi)
                F2, g2 = lr.objective(spec, lr.cpu_pass(pr, 2), phi)
                self.assertEqual(F1, F2, form)
                np.testing.assert_array_equal(g1, g2, form)


class Validation(unittest.TestCase):
    def test_make_spec_rejects_every_illegal_combination(self):
        layout = Layout(1, 8)
        seen = np.ones((5, 8), bool)
        ok = dict(layout=layout, form="factorized", k=2, seen=seen, strength_lambda=1.0, gamma=np.ones(25), mu=np.ones(25))
        lr.make_spec(**ok)
        np.testing.assert_array_equal(lr.make_spec(**{**ok, "form": "lowrank", "mu": np.full(25, -3.0)}).mu, 0.0,
                                      "lowrank ignores mu and stores zeros")
        bad = [{"form": "hybrid"}, {"k": 0}, {"k": -1}, {"k": 2.0}, {"k": True}, {"form": "convex", "k": 2},
               {"form": "lowrank", "k": 0}, {"seen": seen.astype(int)}, {"seen": np.ones((5, 7), bool)},
               {"strength_lambda": 0.0}, {"strength_lambda": float("nan")}, {"gamma": np.ones(24)},
               {"gamma": np.r_[np.ones(24), 0.0]}, {"gamma": np.r_[np.ones(24), np.inf]}, {"mu": np.r_[np.ones(24), 0.0]},
               {"mu": np.ones(26)}, {"form": "convex", "k": 0, "mu": np.r_[np.ones(24), -1.0]},
               {"form": "lowrank", "mu": np.r_[np.ones(24), np.nan]}]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                lr.make_spec(**{**ok, **change})

    def test_data_problem_needs_lr3_blocks_and_puts_no_penalty_on_tables(self):
        w = World()
        spec = w.spec("lowrank", 1)
        pr = lr.data_problem(spec, w.problem._replace(penalty=np.ones(w.layout.size)))
        np.testing.assert_array_equal(pr.penalty[:w.layout.strength_size], spec.strength_lambda)
        np.testing.assert_array_equal(pr.penalty[w.layout.strength_size:], 0.0)
        with self.assertRaises(ValueError):
            lr.data_problem(spec, w.problem._replace(blocks=logistic.MODELS["LR2"]))

    def test_regularization_constructors(self):
        lam = np.arange(1.0, 26.0)
        expected = [3 * np.sqrt(2 * lam[g]) if g < 5 else 3 * np.sqrt(lam[g]) for g in range(25)]
        np.testing.assert_allclose(lr.factor_gamma(lam, 3.0), expected, rtol=1e-15)
        seen = np.zeros((5, 16), bool)
        for r, n in enumerate((4, 9, 16, 1, 0)):
            seen[r, :n] = True
        mu = np.full(25, 4.0)
        tau = lr.threshold(seen, mu, 0.5)
        self.assertAlmostEqual(tau[0], 0.5 * 2 * 2 / 2, places=14, msg="lane top: 2 sqrt(4) / sqrt(4)")
        self.assertAlmostEqual(tau[5], 0.5 * (2 + 3) / 2, places=14, msg="top vs enemy jungle")
        self.assertAlmostEqual(tau[24], 0.5 * (1 + 0) / 2, places=14, msg="adc with support, no support seen")


def mutant_table(Pt, Qt, is_lane):
    M = Pt @ Qt.T
    return M.T - M if is_lane else M


def mutant_adjoint(G, Pt, Qt, is_lane):
    if is_lane:
        return ORIGINAL["adjoint"](G, Pt, Qt, is_lane)
    return G.T @ Qt, G @ Pt


def mutant_factor_penalty(spec, factors):
    return ORIGINAL["factor_penalty"](spec, lr._tilde(spec, factors))


def mutant_huber(spec, g, beta):
    value, grad, L, s = ORIGINAL["huber"](spec, g, beta)
    if lane(g):
        value = 2 * (value - spec.mu[g] / 2 * np.sum(np.tril(beta) ** 2)) + spec.mu[g] / 2 * np.sum(np.tril(beta) ** 2)
    return value, grad, L, s


ORIGINAL = {"adjoint": lr._adjoint, "factor_penalty": lr._factor_penalty, "huber": lr._huber}
MUTANTS = {"lane sign flipped in the table map": ("_table", mutant_table),
           "Pi skipped": ("_project", lambda m, X: np.array(X, dtype=np.float64)),
           "bipartite adjoint transposed": ("_adjoint", mutant_adjoint),
           "penalty on P~ instead of P": ("_factor_penalty", mutant_factor_penalty),
           "lane 1/2 dropped from the Huber value": ("_huber", mutant_huber)}


class Mutations(unittest.TestCase):
    """Q1.4_M5 §9.8 item 12: each mutant fails at least one of the checks above."""

    def checks(self, w):
        out = {}
        for form, k in FORMS_K:
            spec, phi = mixed_convex(w) if form == "convex" else (w.spec(form, k), None)
            phi = w.phi(spec) if phi is None else phi
            out[f"{form} map"] = map_error(w, spec, phi)
            out[f"{form} objective"] = objective_error(w, spec, phi)
            out[f"{form} gradient"] = gradient_error(w, spec, phi, group_coords(spec, PAIR_G)[:4])
            if form != "convex":
                out[f"{form} centring"] = centre_error(w, spec, phi)
        out["lane convention"] = lane_huber_error(w)
        return out

    def test_the_unmutated_module_passes_every_check(self):
        failed = {name: v for name, v in self.checks(World(120, seed=31)).items() if v > 1.0}
        self.assertEqual(failed, {})

    def test_every_mutant_fails_a_check(self):
        w = World(120, seed=31)
        for name, (attr, mutant) in MUTANTS.items():
            with self.subTest(mutant=name), mock.patch.object(lr, attr, mutant):
                caught = [check for check, v in self.checks(w).items() if v > 1.0]
                self.assertTrue(caught, f"{name} passed every check")


if __name__ == "__main__":
    unittest.main()
