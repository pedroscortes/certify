"""Two-node localised certificate with a data-chosen prior scale (certificate.py unchanged).

Construction: for the claim
j -> k and each null element Sigma_r(a, s),
    M_n = (1 - eta) Lambda_n + eta N_n,   Lambda_n = exp{(a^2 / (2 s^2)) sum_t (X_kt^2 - X_jt^2)}  (mirror image / null),
    N_n = m_n / prod_t N(X_t; 0, Sigma_r(a, s))                                                 (inverse-Wishart / null),
E_n = inf over (a, s) of M_n, bounded below by the one-dimensional search of certificate.decide.

Prior scale. The first n0 = 3 rows are used only to set Psi = g I, g = (sum over those rows of X_j^2 + X_k^2) / (2 n0),
and are then discarded: both terms run over rows n0 + 1, ..., n. Validity: given the first n0 rows, Psi is fixed, and for
each null element both terms are nonnegative martingales with mean one in the rows that follow (Theorem 4(a)); Ville's
inequality holds conditionally on the first rows and hence unconditionally. The procedure is exactly equivariant under a
common rescaling of (X_j, X_k) (g and S_n scale together, and the null contains every scale), so its law does not depend
on sigma. Times are reported in total rows n (including the n0 rows).
"""
import math
import numpy as np
from numba import njit
from .certificate import log_marginal, decide

N0 = 3
INF = math.inf


@njit(cache=True)
def run_path_sf(rng, l11, l21, l22, nmax, stop_first, nu, eta, thr, n0):
    """X = (l11 z1, l21 z1 + l22 z2). Returns (tau_jk, tau_kj, g), 0 = not certified by nmax (total rows)."""
    G = 0.0
    for t in range(n0):
        z1 = rng.standard_normal(); z2 = rng.standard_normal()
        x = l11 * z1; y = l21 * z1 + l22 * z2
        G += x * x + y * y
    g = G / (2.0 * n0)
    T11 = T12 = T22 = 0.0
    tjk = 0
    tkj = 0
    w1 = w2 = -INF
    for n in range(n0 + 1, nmax + 1):
        z1 = rng.standard_normal(); z2 = rng.standard_normal()
        x = l11 * z1; y = l21 * z1 + l22 * z2
        T11 += x * x; T12 += x * y; T22 += y * y
        m = n - n0
        s11, s12, s22 = T11 / m, T12 / m, T22 / m
        lm = log_marginal(m, s11, s12, s22, g, 0.0, g, nu)
        if tjk == 0:
            r = decide(m, s11, s12, s22, lm, eta, thr, 200, 0.0, w1)
            w1 = r[6]
            if r[2]:
                tjk = n
        if tkj == 0:
            r = decide(m, s22, s12, s11, lm, eta, thr, 200, 0.0, w2)
            w2 = r[6]
            if r[2]:
                tkj = n
        if (stop_first and (tjk or tkj)) or (tjk and tkj):
            break
    return tjk, tkj, g


@njit(cache=True)
def run_paths_sf(rng, R, l11, l21, l22, nmax, stop_first, nu, eta, thr, n0):
    out = np.zeros((R, 2), dtype=np.int64)
    gs = np.zeros(R)
    for r in range(R):
        a, b, g = run_path_sf(rng, l11, l21, l22, nmax, stop_first, nu, eta, thr, n0)
        out[r, 0] = a
        out[r, 1] = b
        gs[r] = g
    return out, gs


def times_from_rows(X, n0=N0, alpha=0.05, eta=0.1, nu=3.0):
    """Reference implementation on a data matrix (rows = observations), via the streaming class of certificate.py.
    Returns (tau_jk, tau_kj) in total rows (0 = not certified)."""
    from .certificate import TwoNodeCertificate
    X = np.asarray(X, float)
    g = float((X[:n0] ** 2).sum()) / (2 * n0)
    c = TwoNodeCertificate(alpha=alpha, eta=eta, psi=(g, 0.0, g), nu=nu)
    for xj, xk in X[n0:]:
        c.update(xj, xk)
    return (c.tau_jk + n0 if c.tau_jk else 0), (c.tau_kj + n0 if c.tau_kj else 0)
