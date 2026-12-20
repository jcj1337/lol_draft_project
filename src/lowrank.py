"""Low-rank and hybrid interaction models of stage 1.4, M5.1, M5.2 and M5.2F (docs/research/Q1.4_M5.md
§4, §5 and §9.1).

Every model writes LR3's coefficient vector theta (src/logistic.py) as a function of its own parameters
phi, so a model's data term is LR3's pass at theta(phi) and its gradient is the pullback of LR3's
gradient (§9.1). FORMS names the three ways a table is built:

    lowrank     L = P~ Q~^T (bipartite) or M - M^T with M = P~ Q~^T (lane), factor penalty      M5.1
    factorized  L + R with L as lowrank and R a full table under a ridge                     H-F, M5.2F
    convex      theta's own tables beta under the spectral Huber penalty of §2.7              H-C, M5.2

phi is one float64 vector: the P x 5 x K strengths in theta's order, then for a form with factors P_g and
Q_g (K x k each, row-major) for g = 0..24 in GROUPS order, then for a form with tables 25 K^2 cells in
theta's table layout. So the convex form's phi is laid out exactly as theta.

P~ = Pi_a P and Q~ = Pi_b Q, where Pi_r zeroes the rows of champions unseen in role r and subtracts the
mean over the seen ones. Pi_r is an orthogonal projection, so L has zero row and column means over seen
champions and reads 0 for unseen ones, and strength stays in the strength block (§2.5, §4.2). The factor
penalty acts on the raw P and Q, so the part Pi removes decays to 0 (§4.7).

The lane convention of §2.6: a lane table stores the strict upper triangle U of A = U - U^T, every lane
norm is of the full A, and every lane penalty counts each unordered pair once, which halves it. With it,
the hybrid's lane penalty is (gamma/2)||L||_* + (mu/4)||R||_F^2, its threshold is tau = gamma/mu for every
group, and tau above every singular value gives LR3's ridge (mu/2)||beta||^2 for every group kind.

The factor penalty is a nuclear-norm penalty at balanced factors (§2.6). certificate() is the
spectral-norm check of §4.8 on the data gradient: a value at most 1 at a stationary point certifies the
global optimum of the nuclear-norm problem. balance() is the necessary condition of §4.9, with the lane's
second condition P^T Q + Q^T P = 0 from its symplectic invariance orbit.
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import numpy as np

from src import logistic
from src.logistic import GROUPS, ROLES, Layout, Problem

LR3 = logistic.MODELS["LR3"]
TINY = 1e-300
RANK_TOLERANCE = 1e-9


class Form(NamedTuple):
    """Whether a model has factors, and how its own tables are penalized (None, "ridge" or "huber")."""
    factors: bool
    tables: str | None


FORMS = {"lowrank": Form(True, None), "factorized": Form(True, "ridge"), "convex": Form(False, "huber")}


class Spec(NamedTuple):
    """One model at one penalty. seen (ROLES, K) bool; gamma and mu (25,) per group."""
    layout: Layout
    form: str
    k: int
    seen: np.ndarray
    strength_lambda: float
    gamma: np.ndarray
    mu: np.ndarray


def is_lane(g: int) -> bool:
    return GROUPS[g][0] == GROUPS[g][1]


def make_spec(layout: Layout, form: str, k: int, seen, strength_lambda: float, gamma, mu) -> Spec:
    """A validated Spec. lowrank ignores mu and stores zeros."""
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}; expected one of {sorted(FORMS)}")
    f = FORMS[form]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an int, got {k!r}")
    if f.factors and k < 1:
        raise ValueError(f"{form} needs k >= 1, got {k}")
    if not f.factors and k != 0:
        raise ValueError(f"{form} has no factors and needs k == 0, got {k}")
    seen = np.asarray(seen)
    if seen.dtype != bool or seen.shape != (ROLES, layout.champions):
        raise ValueError(f"seen must be a bool array of shape {(ROLES, layout.champions)}, got {seen.dtype} {seen.shape}")
    strength_lambda = float(strength_lambda)
    if not (np.isfinite(strength_lambda) and strength_lambda > 0):
        raise ValueError(f"strength_lambda must be finite and positive, got {strength_lambda}")
    gamma, mu = np.asarray(gamma, dtype=np.float64), np.asarray(mu, dtype=np.float64)
    for name, x in (("gamma", gamma), ("mu", mu)):
        if x.shape != (len(GROUPS),) or not np.all(np.isfinite(x)):
            raise ValueError(f"{name} must be {len(GROUPS)} finite values, got shape {x.shape}")
    if np.any(gamma <= 0):
        raise ValueError("gamma must be positive in every group")
    if f.tables is None:
        mu = np.zeros(len(GROUPS))
    elif np.any(mu <= 0):
        raise ValueError(f"{form} needs mu positive in every group")
    return Spec(layout, form, int(k), seen.copy(), strength_lambda, gamma.copy(), mu.copy())


def _bounds(spec: Spec) -> tuple[int, int, int]:
    """Ends of the strength, factor and table blocks of phi."""
    f, K = FORMS[spec.form], spec.layout.champions
    s = spec.layout.strength_size
    p = s + (2 * len(GROUPS) * K * spec.k if f.factors else 0)
    return s, p, p + (len(GROUPS) * K * K if f.tables else 0)


def size(spec: Spec) -> int:
    return _bounds(spec)[2]


def parts(spec: Spec, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Views of phi: strengths (P*5*K,), factors (25, 2, K, k) with [g, 0] = P_g and [g, 1] = Q_g, and
    tables (25, K, K); None for a block the form lacks."""
    f, K = FORMS[spec.form], spec.layout.champions
    s, p, t = _bounds(spec)
    factors = phi[s:p].reshape(len(GROUPS), 2, K, spec.k) if f.factors else None
    tables = phi[p:t].reshape(len(GROUPS), K, K) if f.tables else None
    return phi[:s], factors, tables


def pack(spec: Spec, strengths, factors=None, tables=None) -> np.ndarray:
    """phi from its blocks; a missing factor or table block is zero."""
    phi = np.zeros(size(spec))
    s, f, t = parts(spec, phi)
    s[:] = strengths
    if f is not None and factors is not None:
        f[:] = factors
    if t is not None and tables is not None:
        t[:] = tables
    return phi


def _project(m: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Pi X: rows of unseen champions (m = 0) zeroed, the mean over seen rows subtracted from the rest."""
    total = m.sum()
    if total == 0:
        return np.zeros_like(X)
    return m[:, None] * (X - (m @ X) / total)


def _weights(spec: Spec) -> np.ndarray:
    return spec.seen.astype(np.float64)


def centre(spec: Spec, g: int, M: np.ndarray) -> np.ndarray:
    """P_g(M) = Pi_a M Pi_b for a full K x K matrix M."""
    a, b, _ = GROUPS[g]
    m = _weights(spec)
    return _project(m[a], _project(m[b], M.T).T)


def _tilde(spec: Spec, factors: np.ndarray) -> np.ndarray:
    """P~ and Q~ of every group, shaped like factors."""
    m = _weights(spec)
    out = np.empty_like(factors)
    for g, (a, b, _) in enumerate(GROUPS):
        out[g, 0] = _project(m[a], factors[g, 0])
        out[g, 1] = _project(m[b], factors[g, 1])
    return out


def _table(Pt: np.ndarray, Qt: np.ndarray, lane: bool) -> np.ndarray:
    """The full table: P~ Q~^T, or M - M^T with M = P~ Q~^T for a lane, exactly antisymmetric."""
    M = Pt @ Qt.T
    return M - M.T if lane else M


def _adjoint(G: np.ndarray, Pt: np.ndarray, Qt: np.ndarray, lane: bool) -> tuple[np.ndarray, np.ndarray]:
    """The gradient on (P~, Q~) of a table whose stored cells have gradient G."""
    if lane:
        Gu = np.triu(G, 1)
        H = Gu - Gu.T
        return H @ Qt, -(H @ Pt)
    return G @ Qt, G.T @ Pt


def stored(L: np.ndarray, lane: bool) -> np.ndarray:
    """A full table in theta's layout: itself, or its strict upper triangle for a lane."""
    return np.triu(L, 1) if lane else L


def full(T: np.ndarray, lane: bool) -> np.ndarray:
    """A stored table as a full matrix: itself, or U - U^T from its strict upper triangle for a lane."""
    if lane:
        U = np.triu(T, 1)
        return U - U.T
    return T


def theta(spec: Spec, phi: np.ndarray) -> np.ndarray:
    """LR3's coefficient vector implied by phi."""
    layout = spec.layout
    strengths, factors, tables = parts(spec, phi)
    out = np.empty(layout.size)
    out[:layout.strength_size] = strengths
    out_tables = out[layout.strength_size:].reshape(len(GROUPS), layout.champions, layout.champions)
    if factors is None:
        out_tables[:] = tables
        return out
    ft = _tilde(spec, factors)
    for g in range(len(GROUPS)):
        out_tables[g] = stored(_table(ft[g, 0], ft[g, 1], is_lane(g)), is_lane(g))
    if tables is not None:
        out_tables += tables
    return out


def pullback(spec: Spec, phi: np.ndarray, grad_theta: np.ndarray) -> np.ndarray:
    """The gradient on phi of a function of theta(phi) whose gradient on theta is grad_theta."""
    layout = spec.layout
    K = layout.champions
    _, factors, tables = parts(spec, phi)
    out = np.zeros(size(spec))
    out_s, out_f, out_t = parts(spec, out)
    out_s[:] = grad_theta[:layout.strength_size]
    G = grad_theta[layout.strength_size:].reshape(len(GROUPS), K, K)
    if factors is not None:
        m = _weights(spec)
        ft = _tilde(spec, factors)
        for g, (a, b, _) in enumerate(GROUPS):
            dP, dQ = _adjoint(G[g], ft[g, 0], ft[g, 1], is_lane(g))
            out_f[g, 0] = _project(m[a], dP)
            out_f[g, 1] = _project(m[b], dQ)
    if tables is not None:
        out_t[:] = G
    return out


def _svt(B: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """SVT_tau(B) and the singular values of B."""
    U, s, Vt = _svd(B)
    return (U * np.maximum(s - tau, 0.0)) @ Vt, s


def svt(B: np.ndarray, tau: float) -> np.ndarray:
    """Singular value soft-thresholding, U diag(max(s - tau, 0)) V^T: the prox of tau ||.||_*."""
    return _svt(B, tau)[0]


def _svd(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD by LAPACK's gesdd, falling back to gesvd when gesdd fails to converge, as
    scripts/q1_4/spectral.svd does."""
    if not np.all(np.isfinite(M)):
        raise ValueError("matrix holds a non-finite value")
    try:
        return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        from scipy.linalg import svd as scipy_svd
        return scipy_svd(M, full_matrices=False, lapack_driver="gesvd")


def omega(s: np.ndarray, gamma: float, mu: float) -> np.ndarray:
    """The spectral Huber function of §2.7 at each singular value: mu s^2/2 up to tau = gamma/mu, then
    gamma s - gamma^2/(2 mu)."""
    tau = gamma / mu
    return np.where(s <= tau, 0.5 * mu * s * s, gamma * s - gamma * gamma / (2 * mu))


def _huber(spec: Spec, g: int, beta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """H-C's penalty on one stored table: its value, its gradient on the stored cells, the full L and
    the singular values of the centred table P_g(beta) (lane: of P_g(A))."""
    gamma, mu = spec.gamma[g], spec.mu[g]
    tau = gamma / mu
    if is_lane(g):
        U = np.triu(beta, 1)
        A = U - U.T
        low = beta - U
        B = centre(spec, g, A)
        L, s = _svt(B, tau)
        L = (L - L.T) / 2
        value = 0.5 * (omega(s, gamma, mu).sum() + 0.5 * mu * np.sum((A - B) ** 2)) + 0.5 * mu * np.sum(low * low)
        return float(value), mu * np.triu(A - L, 1) + mu * low, L, s
    B = centre(spec, g, beta)
    L, s = _svt(B, tau)
    value = omega(s, gamma, mu).sum() + 0.5 * mu * np.sum((beta - B) ** 2)
    return float(value), mu * (beta - L), L, s


def _factor_penalty(spec: Spec, factors: np.ndarray) -> tuple[float, np.ndarray]:
    """sum_g (gamma_g/2)(||P_g||^2 + ||Q_g||^2) on the raw factors, and its gradient."""
    gamma = spec.gamma[:, None, None, None]
    return float(0.5 * np.sum(gamma * factors * factors)), gamma * factors


def penalty(spec: Spec, phi: np.ndarray) -> tuple[float, np.ndarray]:
    """The model's penalty on factors and tables, and its gradient on phi. Strengths carry none here:
    their ridge is in the data pass (data_problem)."""
    _, factors, tables = parts(spec, phi)
    value = 0.0
    grad = np.zeros(size(spec))
    _, grad_f, grad_t = parts(spec, grad)
    if factors is not None:
        v, gr = _factor_penalty(spec, factors)
        value += v
        grad_f[:] = gr
    form = FORMS[spec.form]
    if form.tables == "ridge":
        mu = spec.mu[:, None, None]
        value += float(0.5 * np.sum(mu * tables * tables))
        grad_t[:] = mu * tables
    elif form.tables == "huber":
        for g in range(len(GROUPS)):
            v, gr, _, _ = _huber(spec, g, tables[g])
            value += v
            grad_t[g] = gr
    return value, grad


def data_problem(spec: Spec, problem: Problem) -> Problem:
    """problem with LR3's four blocks and the data pass's penalty: strength_lambda on strengths, 0 on
    every table cell."""
    if tuple(problem.blocks) != LR3:
        raise ValueError(f"a low-rank model reads LR3's blocks {LR3}, got {problem.blocks}")
    if problem.layout != spec.layout:
        raise ValueError(f"problem layout {problem.layout} differs from the spec's {spec.layout}")
    return problem._replace(penalty=logistic.penalty_vector(spec.layout, spec.strength_lambda, np.zeros(len(GROUPS))))


def cpu_pass(problem: Problem, threads: int = 1) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """theta -> logistic.loss_grad(problem, theta, threads)."""
    def data_pass(theta_: np.ndarray) -> tuple[float, np.ndarray]:
        return logistic.loss_grad(problem, theta_, threads)
    return data_pass


def objective(spec: Spec, data_pass, phi: np.ndarray) -> tuple[float, np.ndarray]:
    """F(phi) = F_pass(theta(phi)) + penalty(phi) and its gradient. data_pass is any callable theta ->
    (F, gradient on theta) whose table cells carry no penalty."""
    f, g = data_pass(theta(spec, phi))
    pv, pg = penalty(spec, phi)
    return f + pv, pullback(spec, phi, g) + pg


def decompose(spec: Spec, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(L, R), each (25, K, K) full matrices, lanes full antisymmetric. lowrank: R = 0. factorized: R is
    the full form of the stored residual. convex: L = SVT_tau(P_g(beta)), R = beta - L."""
    K = spec.layout.champions
    _, factors, tables = parts(spec, phi)
    L, R = np.zeros((len(GROUPS), K, K)), np.zeros((len(GROUPS), K, K))
    form = FORMS[spec.form]
    if factors is not None:
        ft = _tilde(spec, factors)
        for g in range(len(GROUPS)):
            L[g] = _table(ft[g, 0], ft[g, 1], is_lane(g))
    for g in range(len(GROUPS)):
        if form.tables == "ridge":
            R[g] = full(tables[g], is_lane(g))
        elif form.tables == "huber":
            L[g] = _huber(spec, g, tables[g])[2]
            R[g] = full(tables[g], is_lane(g)) - L[g]
    return L, R


def _singular_values(M: np.ndarray) -> np.ndarray:
    return _svd(M)[1]


def ranks(spec: Spec, phi: np.ndarray) -> np.ndarray:
    """Each group's fitted matrix rank: convex counts singular values of P_g(beta) above tau; factor
    forms count singular values of L above RANK_TOLERANCE times the largest."""
    out = np.zeros(len(GROUPS), dtype=int)
    if FORMS[spec.form].factors:
        L, _ = decompose(spec, phi)
        for g in range(len(GROUPS)):
            s = _singular_values(L[g])
            out[g] = int(np.sum(s > RANK_TOLERANCE * max(s[0], TINY)))
        return out
    _, _, tables = parts(spec, phi)
    for g in range(len(GROUPS)):
        s = _huber(spec, g, tables[g])[3]
        out[g] = int(np.sum(s > spec.gamma[g] / spec.mu[g]))
    return out


def _gradient_table(spec: Spec, g: int, grad_theta: np.ndarray) -> np.ndarray:
    """The centred data gradient of group g's table: P_g(G), or P_g(Gu - Gu^T) for a lane."""
    K = spec.layout.champions
    G = grad_theta[spec.layout.group_slice(g)].reshape(K, K)
    return centre(spec, g, full(G, True) if is_lane(g) else G)


def certificate(spec: Spec, grad_theta: np.ndarray) -> np.ndarray:
    """sigma_max of the centred data gradient over gamma, per group (§4.8). grad_theta is the data
    pass's gradient on theta, which carries no table penalty."""
    return np.array([_singular_values(_gradient_table(spec, g, grad_theta))[0] / spec.gamma[g]
                     for g in range(len(GROUPS))])


def certificate_spectrum(spec: Spec, grad_theta: np.ndarray, count: int) -> np.ndarray:
    """(25, count): the count largest singular values of each group's centred data gradient over gamma. The first
    is the certificate. At a solution the values on L's support equal 1 and the rest are below it, so the
    split separates stationarity on the support from optimality off it (§4.8)."""
    return np.array([_singular_values(_gradient_table(spec, g, grad_theta))[:count] / spec.gamma[g] for g in range(len(GROUPS))])


def balance(spec: Spec, phi: np.ndarray) -> np.ndarray:
    """(||P^T P - Q^T Q||_F + [lane] ||P^T Q + Q^T P||_F) / ||P^T P||_F per group on the raw factors; zeros
    for the convex form."""
    out = np.zeros(len(GROUPS))
    _, factors, _ = parts(spec, phi)
    if factors is None:
        return out
    for g in range(len(GROUPS)):
        P, Q = factors[g]
        gap = np.linalg.norm(P.T @ P - Q.T @ Q)
        if is_lane(g):
            gap += np.linalg.norm(P.T @ Q + Q.T @ P)
        out[g] = gap / max(np.linalg.norm(P.T @ P), TINY)
    return out


def diagonal(spec: Spec, column_counts: np.ndarray, phi_ref: np.ndarray) -> np.ndarray:
    """A fixed diagonal preconditioner on phi (§4.9): n/4 + lambda_S on strengths; Gauss-Newton row
    curvatures (n/4) Q~_ref^2 + gamma on factors (lane: with the symmetric count matrix); n/4 + mu on
    table cells, LR3's own form."""
    layout = spec.layout
    K = layout.champions
    d = np.zeros(size(spec))
    d_s, d_f, d_t = parts(spec, d)
    d_s[:] = column_counts[:layout.strength_size] / 4 + spec.strength_lambda
    counts = column_counts[layout.strength_size:].reshape(len(GROUPS), K, K)
    _, factors, _ = parts(spec, phi_ref)
    if factors is not None:
        ft = _tilde(spec, factors)
        for g in range(len(GROUPS)):
            n = np.triu(counts[g], 1) + np.triu(counts[g], 1).T if is_lane(g) else counts[g]
            d_f[g, 0] = (n / 4) @ (ft[g, 1] ** 2) + spec.gamma[g]
            d_f[g, 1] = (n.T / 4) @ (ft[g, 0] ** 2) + spec.gamma[g]
    if d_t is not None:
        d_t[:] = counts / 4 + spec.mu[:, None, None]
    return d


def move_main_effects(layout: Layout, theta_: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """theta with each table's uniform main effects over its seen block moved into the strengths of
    every patch by the gauge moves of src/logistic.py: u = row mean - grand mean and v = column mean on
    a bipartite block, u = row mean of A on a lane block, zero for unseen champions. Every logit is
    unchanged, and each table's seen block is left with zero row and column means."""
    P, K = layout
    out = np.array(theta_, dtype=np.float64)
    S = out[:layout.strength_size].reshape(P, ROLES, K)
    tables = out[layout.strength_size:].reshape(len(GROUPS), K, K)
    for g, (a, b, enemy) in enumerate(GROUPS):
        rows, cols = np.flatnonzero(seen[a]), np.flatnonzero(seen[b])
        if not len(rows) or not len(cols):
            continue
        u, v = np.zeros(K), np.zeros(K)
        if a == b:
            u[rows] = full(tables[g], True)[np.ix_(rows, rows)].mean(1)
            tables[g] -= np.triu(u[:, None] - u[None, :], 1)
            S[:, a] += u
        else:
            M = tables[g][np.ix_(rows, cols)]
            u[rows] = M.mean(1) - M.mean()
            v[cols] = M.mean(0)
            tables[g] -= u[:, None] + v[None, :]
            S[:, a] += u
            S[:, b] += -v if enemy else v
    return out


def factor_gamma(group_lambda, kappa_f: float) -> np.ndarray:
    """gamma_g = kappa_F sqrt(lambda_g) for bipartite tables and kappa_F sqrt(2 lambda_g) for lanes (§4.7)."""
    lam = np.asarray(group_lambda, dtype=np.float64)
    lane = np.array([is_lane(g) for g in range(len(GROUPS))])
    return kappa_f * np.sqrt(np.where(lane, 2 * lam, lam))


def threshold(seen: np.ndarray, mu, kappa_tau: float) -> np.ndarray:
    """tau_g = kappa_tau (sqrt(K_a) + sqrt(K_b)) / sqrt(mu_g), K_r the champions seen in role r; a lane
    has a = b, so 2 sqrt(K_r) / sqrt(mu_g) on the full antisymmetric matrix (§5.4)."""
    root = np.sqrt(np.asarray(seen).sum(1))
    edge = np.array([root[a] + root[b] for a, b, _ in GROUPS])
    return kappa_tau * edge / np.sqrt(np.asarray(mu, dtype=np.float64))
