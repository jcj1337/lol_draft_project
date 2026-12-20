"""Matrix tools for M5.0, the SVD diagnostics of LR3's interaction tables (docs/research/Q1.4_M5.md §3, §8.4).

A table enters as a dense matrix on a block of champions: a cross-role or ally table as it is stored, a
lane table as the full antisymmetric matrix A = U - U^T built from its stored upper triangle. Main effects
(u 1^T + 1 v^T, or u 1^T - 1 u^T for a lane) are the gauge directions of Q1.4 §4.1: strengths absorb them,
so every analysis removes them first. Uniform removal is an orthogonal projection, which makes SVD
truncation of the remainder the best approximation modulo main effects in the Frobenius norm. Weighted
approximation fits weighted main effects and the low-rank term jointly, so it too is unchanged by any
gauge move. Rank r of a lane table is always even: its singular values come in equal pairs.
"""
from __future__ import annotations

import numpy as np

from src.logistic import GROUPS, ROLES, Layout

RIDGE = 1e-3


def is_lane(g: int) -> bool:
    return GROUPS[g][0] == GROUPS[g][1]


def table(layout: Layout, theta: np.ndarray, g: int) -> np.ndarray:
    """Group g's K x K table: as stored, or A = U - U^T for a lane from its strict upper triangle."""
    K = layout.champions
    T = np.asarray(theta[layout.group_slice(g)], dtype=np.float64).reshape(K, K)
    if is_lane(g):
        U = np.triu(T, 1)
        return U - U.T
    return T.copy()


def put_table(layout: Layout, theta: np.ndarray, g: int, M: np.ndarray) -> np.ndarray:
    """theta with group g's table replaced by M (a lane stores the strict upper triangle of M)."""
    out = np.array(theta, dtype=np.float64)
    out[layout.group_slice(g)] = (np.triu(M, 1) if is_lane(g) else M).ravel()
    return out


def role_counts(layout: Layout, column_counts: np.ndarray) -> np.ndarray:
    """Training games per (role, champion), summed over patches: (ROLES, K)."""
    P, K = layout
    return column_counts[:layout.strength_size].reshape(P, ROLES, K).sum(0)


def cell_counts(layout: Layout, column_counts: np.ndarray, g: int) -> np.ndarray:
    """Training games per cell of group g as a K x K matrix, symmetric for a lane."""
    K = layout.champions
    n = column_counts[layout.group_slice(g)].reshape(K, K)
    return np.triu(n, 1) + np.triu(n, 1).T if is_lane(g) else n.copy()


def block(g: int, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row and column champions of group g's block: the champions seen in each of its two roles."""
    a, b, _ = GROUPS[g]
    return np.flatnonzero(seen[a]), np.flatnonzero(seen[b])


def center(M: np.ndarray, lane: bool) -> tuple[np.ndarray, np.ndarray]:
    """(remainder, main effects) of a dense block under uniform least squares."""
    if lane:
        s = M.mean(1)
        main = s[:, None] - s[None, :]
    else:
        main = M.mean(1, keepdims=True) + M.mean(0, keepdims=True) - M.mean()
    return M - main, main


def svd(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD. LAPACK's divide-and-conquer driver (gesdd) occasionally fails to converge on nearly
    degenerate matrices such as a residual at rounding level; the QR-iteration driver (gesvd) then runs."""
    if not np.all(np.isfinite(M)):
        raise ValueError("matrix holds a non-finite value")
    try:
        return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd as scipy_svd
        return scipy_svd(M, full_matrices=False, lapack_driver="gesvd")


def singular_values(M: np.ndarray) -> np.ndarray:
    """Singular values only, with the same fallback as svd."""
    if not np.all(np.isfinite(M)):
        raise ValueError("matrix holds a non-finite value")
    try:
        return np.linalg.svd(M, compute_uv=False)
    except np.linalg.LinAlgError:
        from scipy.linalg import svdvals
        return svdvals(M, check_finite=False)


def truncate(U: np.ndarray, s: np.ndarray, Vt: np.ndarray, r: int) -> np.ndarray:
    return (U[:, :r] * s[:r]) @ Vt[:r]


def svt(U: np.ndarray, s: np.ndarray, Vt: np.ndarray, tau: float) -> np.ndarray:
    """Singular value soft-thresholding: every singular value lowered by tau, stopping at 0."""
    return (U * np.maximum(s - tau, 0.0)) @ Vt


def shares(s: np.ndarray) -> np.ndarray:
    """Cumulative squared-singular-value share s_r for r = 0, 1, ..., len(s)."""
    e = np.concatenate([[0.0], np.cumsum(s ** 2)])
    return e / e[-1] if e[-1] > 0 else e


def principal_cos2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared cosines of the principal angles between the column spans of A and B, largest first."""
    qa, _ = np.linalg.qr(A)
    qb, _ = np.linalg.qr(B)
    return np.clip(singular_values(qa.T @ qb), 0.0, 1.0) ** 2


def schur_pairs(A: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """P, Q (n x k) with P Q^T - Q P^T the best rank-2k approximation of the antisymmetric A, from its
    real Schur form A = Z T Z^T, whose diagonal blocks are [[0, b], [-b, 0]]. Each pair is split evenly,
    so |p_j| = |q_j| = sqrt(|b_j|): the balanced factors at which the factor penalty equals its bound.
    A pair's plane fixes its vectors only up to a rotation, which a rounding-level change in A can flip,
    so each pair is rotated to a canonical position: p_j along the plane's projection of a fixed ramp."""
    from scipy.linalg import schur
    T, Z = schur(A, output="real")
    n = len(A)
    pairs, i = [], 0
    while i < n - 1:
        b = T[i, i + 1]
        if abs(b) > 0 and abs(T[i + 1, i] + b) <= 1e-8 * (1 + abs(b)):
            pairs.append((abs(b), i, np.sign(b)))
            i += 2
        else:
            i += 1
    pairs.sort(key=lambda t: -t[0])
    P, Q = np.zeros((n, k)), np.zeros((n, k))
    ref = np.arange(n) - (n - 1) / 2
    for j, (b, i, sign) in enumerate(pairs[:k]):
        z1, z2 = Z[:, i], sign * Z[:, i + 1]
        t = np.arctan2(z2 @ ref, z1 @ ref)
        z1, z2 = np.cos(t) * z1 + np.sin(t) * z2, -np.sin(t) * z1 + np.cos(t) * z2
        P[:, j] = np.sqrt(b) * z1
        Q[:, j] = np.sqrt(b) * z2
    return P, Q


def spectral_start(C: np.ndarray, k: int, lane: bool) -> tuple[np.ndarray, np.ndarray]:
    """Balanced factors of the rank-k (lane: rank-2k) truncation of a centred block: P Q^T, or
    P Q^T - Q P^T for a lane (Q1.4_M5 §4.8)."""
    if lane:
        return schur_pairs(C, k)
    U, s, Vt = svd(C)
    r = min(k, len(s))
    P, Q = np.zeros((C.shape[0], k)), np.zeros((C.shape[1], k))
    P[:, :r] = U[:, :r] * np.sqrt(s[:r])
    Q[:, :r] = Vt[:r].T * np.sqrt(s[:r])
    return P, Q


def lowrank(P: np.ndarray, Q: np.ndarray, lane: bool) -> np.ndarray:
    return P @ Q.T - Q @ P.T if lane else P @ Q.T


def _solve_rows(G: np.ndarray, rhs: np.ndarray, ridge: np.ndarray) -> np.ndarray:
    return np.linalg.solve(G + np.diag(ridge), rhs[..., None])[..., 0]


def weighted_objective(T, W, M, P, Q, lane, ridge=RIDGE) -> float:
    """sum W (T - M)^2 over the block (lane: over x < y) plus the factor ridge."""
    E = W * (T - M) ** 2
    data = np.triu(E, 1).sum() if lane else E.sum()
    return float(data + ridge * (np.sum(P * P) + np.sum(Q * Q)))


def _unpack(x, m, n, k, lane):
    sizes = [m] + ([] if lane else [n]) + [m * k, n * k]
    parts = np.split(x, np.cumsum(sizes)[:-1])
    if lane:
        return parts[0], None, parts[1].reshape(m, k), parts[2].reshape(n, k)
    return parts[0], parts[1], parts[2].reshape(m, k), parts[3].reshape(n, k)


def _pack(a, b, P, Q, lane):
    return np.concatenate([a] + ([] if lane else [b]) + [P.ravel(), Q.ravel()])


def _fg(x, T, W, k, lane, ridge):
    """The weighted objective of every parameter at once and its gradient."""
    m, n = T.shape
    a_, b_, P_, Q_ = _unpack(x, m, n, k, lane)
    if lane:
        M = a_[:, None] - a_[None, :] + (P_ @ Q_.T - Q_ @ P_.T if k else 0.0)
        R = W * (M - T)
        f = 0.5 * np.sum(R * (M - T)) + ridge * (np.sum(P_ ** 2) + np.sum(Q_ ** 2))
        grads = [2 * R.sum(1), 2 * R @ Q_ + 2 * ridge * P_, -2 * R @ P_ + 2 * ridge * Q_]
    else:
        M = a_[:, None] + b_[None, :] + (P_ @ Q_.T if k else 0.0)
        R = W * (M - T)
        f = np.sum(R * (M - T)) + ridge * (np.sum(P_ ** 2) + np.sum(Q_ ** 2))
        grads = [2 * R.sum(1), 2 * R.sum(0), 2 * R @ Q_ + 2 * ridge * P_, 2 * R.T @ P_ + 2 * ridge * Q_]
    return float(f), np.concatenate([g.ravel() for g in grads])


def _polish(T, W, k, lane, a, b, P, Q, ridge, max_iter):
    """L-BFGS on every parameter at once, from the alternating solution, in coordinates scaled by a
    Gauss-Newton diagonal. Alternating updates slow to a crawl along directions that couple many rows
    when weights span orders of magnitude; a quasi-Newton step moves along them together. Returns the
    parameters, the objective, the final gradient norm, the iterations and the relative drop of the
    objective over the last tenth of the iterations."""
    from scipy.optimize import minimize
    m, n = T.shape
    x0 = _pack(a, b, P, Q, lane)
    d = np.concatenate([W.sum(1)] + ([] if lane else [W.sum(0)]) + [(W @ (Q ** 2) + ridge).ravel(), (W.T @ (P ** 2) + ridge).ravel()])
    d = np.sqrt(d + 1e-12)
    trace = []

    def fgs(y):
        f, g = _fg(y / d, T, W, k, lane, ridge)
        return f, g / d

    def callback(intermediate_result):
        trace.append(float(intermediate_result.fun))

    res = minimize(fgs, x0 * d, jac=True, method="L-BFGS-B", callback=callback,
                   options={"maxiter": max_iter, "maxfun": 2 * max_iter, "ftol": 1e-16, "gtol": 1e-14, "maxcor": 20})
    a_, b_, P_, Q_ = _unpack(res.x / d, m, n, k, lane)
    f, g = _fg(res.x / d, T, W, k, lane, ridge)
    tail = trace[-max(len(trace) // 10, 1)] if trace else f
    return a_, b_, P_, Q_, float(f), float(np.linalg.norm(g)), int(res.nit), (tail - f) / max(abs(f), 1e-300)


def weighted_approx(T: np.ndarray, W: np.ndarray, k: int, lane: bool, P=None, Q=None, ridge: float = RIDGE,
                    tol: float = 1e-10, max_sweeps: int = 400, polish: int = 10_000) -> dict:
    """Weighted main effects plus a rank-k (lane: rank-2k) term, minimizing sum W (T - M)^2. First exact
    block updates, so the objective never rises: a cross-role or ally block alternates rows and
    columns, each a batch of weighted least squares on [Q, 1] or [P, 1]; a lane couples p_x with every
    other row, so it updates one row at a time (Gauss-Seidel). Then an L-BFGS polish on all parameters.
    The start is the SVD solution unless P and Q are given. ridge keeps rows with almost no games well
    posed. Every step is equivariant under a gauge move of T, so the fitted main effects absorb it."""
    m, n = T.shape
    C, main = center(T, lane)
    if P is None:
        P, Q = spectral_start(C, k, lane) if k > 0 else (np.zeros((m, 0)), np.zeros((n, 0)))
    P, Q = P.copy(), Q.copy()
    tiny = 1e-9
    if lane:
        a = T.mean(1)
        b = None
    else:
        a = T.mean(1) - T.mean()
        b = T.mean(0)

    g_start = float(np.linalg.norm(_fg(_pack(a, b, P, Q, lane), T, W, k, lane, ridge)[1]))

    def model():
        mm = a[:, None] - a[None, :] if lane else a[:, None] + b[None, :]
        return mm + lowrank(P, Q, lane) if k > 0 else mm

    f = weighted_objective(T, W, model(), P, Q, lane, ridge)
    history = [f]
    ridge_pa = np.r_[np.full(k, ridge), tiny]
    for sweep in range(1, max_sweeps + 1):
        if lane:
            for x in range(m):
                w = W[x].copy()
                w[x] = 0.0
                Z = np.c_[Q, np.ones(m)]
                t = T[x] + a + Q[x] @ P.T if k > 0 else T[x] + a
                G = (Z * w[:, None]).T @ Z
                sol = np.linalg.solve(G + np.diag(ridge_pa), (Z * w[:, None]).T @ t)
                P[x], a[x] = sol[:k], sol[k]
                if k > 0:
                    t2 = -(T[x] - a[x] + a - P[x] @ Q.T)
                    G2 = (P * w[:, None]).T @ P
                    Q[x] = np.linalg.solve(G2 + ridge * np.eye(k), (P * w[:, None]).T @ t2)
        else:
            Z = np.c_[Q, np.ones(n)]
            G = (W @ (Z[:, :, None] * Z[:, None, :]).reshape(n, -1)).reshape(m, k + 1, k + 1)
            sol = _solve_rows(G, (W * (T - b[None, :])) @ Z, ridge_pa)
            P, a = sol[:, :k], sol[:, k]
            Z = np.c_[P, np.ones(m)]
            G = (W.T @ (Z[:, :, None] * Z[:, None, :]).reshape(m, -1)).reshape(n, k + 1, k + 1)
            sol = _solve_rows(G, (W * (T - a[:, None])).T @ Z, ridge_pa)
            Q, b = sol[:, :k], sol[:, k]
        f_new = weighted_objective(T, W, model(), P, Q, lane, ridge)
        history.append(f_new)
        done = abs(f - f_new) <= tol * max(abs(f_new), 1e-300)
        f = f_new
        if done:
            break
    monotone = bool(np.all(np.diff(history) <= 1e-9 * np.abs(np.array(history[1:])) + 1e-12))
    f_als = f
    grad_ratio, iters, last_drop = None, 0, None
    if polish and k > 0:
        a, b2, P, Q, f, grad_norm, iters, last_drop = _polish(T, W, k, lane, a, b, P, Q, ridge, polish)
        grad_ratio = grad_norm / g_start if g_start > 0 else 0.0
        b = b2 if not lane else b
        monotone &= f <= f_als * (1 + 1e-12) + 1e-12
    return {"M": model(), "P": P, "Q": Q, "objective": f, "objective_alternating": f_als, "sweeps": sweep,
            "polish_iterations": iters, "gradient_ratio": grad_ratio, "last_tenth_relative_drop": last_drop,
            "converged": bool(done or (grad_ratio is not None and grad_ratio < 1e-6)), "monotone": monotone}


def null_spectra(V: np.ndarray, lane: bool, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Singular values of `draws` centred pure-noise blocks, cell variance V: (draws, min dimension)."""
    out = []
    for _ in range(draws):
        Z = rng.standard_normal(V.shape) * np.sqrt(V)
        if lane:
            Z = np.triu(Z, 1)
            Z = Z - Z.T
        out.append(singular_values(center(Z, lane)[0]))
    return np.array(out)


def parallel_count(s: np.ndarray, null: np.ndarray, q: float = 0.95) -> tuple[int, np.ndarray]:
    """Horn's sequential count: leading observed singular values above the q-quantile of the null's
    same-index singular value, stopping at the first that is not."""
    cut = np.quantile(null, q, axis=0)
    above = s[:len(cut)] > cut
    return int(np.argmin(above) if not above.all() else len(cut)), cut


def max_rule_count(s: np.ndarray, null: np.ndarray, q: float = 0.95) -> int:
    """A conservative variant: leading observed singular values above the q-quantile of the null's
    largest one. Once r strong dimensions are taken out, the next observed singular value behaves like
    the largest of the remaining noise, not like the noise's (r+1)-th, so the same-index comparison can
    count one or two noise dimensions as structure; this rule cannot."""
    cut = np.quantile(null[:, 0], q)
    above = s > cut
    return int(np.argmin(above) if not above.all() else len(s))


def noise_variance(n: np.ndarray, lam: float) -> np.ndarray:
    """Variance of LR3's ridge estimate of a zero effect in a cell with n games, one cell at a time:
    data precision n/4, shrinkage (n/4)/(n/4 + lam), noise variance 4/n before shrinkage."""
    return (n / 4) / (n / 4 + lam) ** 2
