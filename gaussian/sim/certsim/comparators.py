"""Comparators for two nodes. S = second moments divided by n, effect of node 1 on node 2, order (1, 2).

Fixed-sample likelihood ratio set: Strieder and Drton (2023, JCI 11, arXiv:2309.04298), Theorem 4.1, d = 2. With
Q_f = S11 + S22 - S12^2/S11, Q_r = S11 + S22 - S12^2/S22, Q_min = min(Q_f, Q_r),
    lambda(psi; 1<2) = 2 n log[ (Q_f + S11 (psi - bhat)^2) / Q_min ],   lambda(0; 2<1) = 2 n log(Q_r / Q_min),
    C = {psi : lambda(psi; 1<2) <= chi2_{2,1-alpha}}  union  {0 : lambda(0; 2<1) <= chi2_{1,1-alpha}}.
The alternative is the equal-variance model M (their statistic (7)), not the positive definite cone.

`sfhd21` is Theorem 1 of Strieder, Freidling, Haffner and Drton (2021), called LRT2 there, whose alternative is the cone:
replace Q_min by 2 sqrt(det S).

Split universal inference: Theorem 4.5 of the 2023 paper (Theorem 2 of the 2021 paper): the maximum likelihood estimate
over M from the second half, likelihood ratio on the first half, threshold 2 log(1/alpha).

Direction rule derived from a set: claim 1 -> 2 when 0 is not in C(1->2) (C nonempty), claim 2 -> 1 when 0 is not in C(2->1).
"""
import math
import numpy as np
from numba import njit
from scipy.stats import chi2, norm


def wishart(rng, n, Sig, R):
    """S11, S12, S22, det S of R exact draws of the second-moment matrix of n observations (Bartlett; n >= 2)."""
    L = np.linalg.cholesky(Sig)
    a, z, d = np.sqrt(rng.chisquare(n, R)), rng.standard_normal(R), np.sqrt(rng.chisquare(n - 1, R))
    A11, A21, A22 = L[0, 0] * a, L[1, 0] * a + L[1, 1] * z, L[1, 1] * d
    return A11**2 / n, A11 * A21 / n, (A21**2 + A22**2) / n, (A11 * A22 / n) ** 2


def _interval(bh, h2):
    h = np.sqrt(np.where(h2 >= 0, h2, np.nan))
    return bh - h, bh + h


def sd23_set(n, s11, s12, s22, alpha=0.05, cut_zero=None):
    """(lo, hi, zero). cut_zero: critical value for the reversed graph (default chi2_{1,1-alpha})."""
    c2, c1 = chi2.ppf(1 - alpha, 2), chi2.ppf(1 - alpha, 1) if cut_zero is None else cut_zero
    qf, qr = s11 + s22 - s12**2 / s11, s11 + s22 - s12**2 / s22
    qm = np.minimum(qf, qr)
    lo, hi = _interval(s12 / s11, (qm * np.exp(c2 / (2 * n)) - qf) / s11)
    inside0 = (lo <= 0) & (hi >= 0)
    return lo, hi, inside0 | (2 * n * np.log(qr / qm) <= c1)


def sfhd21_set(n, s11, s12, s22, det, alpha=0.05):
    c2, c1 = chi2.ppf(1 - alpha, 2), chi2.ppf(1 - alpha, 1)
    qf, qr, q0 = s11 + s22 - s12**2 / s11, s11 + s22 - s12**2 / s22, 2 * np.sqrt(det)
    lo, hi = _interval(s12 / s11, (q0 * np.exp(c2 / (2 * n)) - qf) / s11)
    # psi = 0 is tested by the reversed model only (their Theorem 1)
    return lo, hi, 2 * n * np.log(qr / q0) <= c1


def ev_mle(s11, s12, s22):
    """MLE of Sigma over the equal-variance model: (Sigma11, Sigma12, Sigma22); forward iff S11 < S22."""
    fwd = s11 < s22
    b, a = s12 / s11, s12 / s22
    v = np.where(fwd, s11 + s22 - s12**2 / s11, s11 + s22 - s12**2 / s22) / 2
    return (np.where(fwd, v, v * (1 + a * a)), np.where(fwd, v * b, v * a), np.where(fwd, v * (1 + b * b), v))


def split_ui_set(k, S0, S1, alpha=0.05):
    """S0 = second moments of the k evaluation observations, S1 = those of the estimation half."""
    a11, a12, a22 = S0
    m11, m12, m22 = ev_mle(*S1)
    dM = m11 * m22 - m12**2
    tr = (m22 * a11 - 2 * m12 * a12 + m11 * a22) / dM
    # l0(MLE) = -k/2 (log det + tr) + const; sup over s at fixed psi = -k log(Q/2) - k + const
    q = 2 * np.exp(0.5 * np.log(dM) + 0.5 * tr - 1 + math.log(1 / alpha) / k)
    qf, qr = a11 + a22 - a12**2 / a11, a11 + a22 - a12**2 / a22
    lo, hi = _interval(a12 / a11, (q - qf) / a11)
    return lo, hi, qr <= q


def learn_then_wald(n, s11, s12, s22, alpha=0.05):
    """Direction by maximum likelihood (forward iff S11 < S22). Forward: Wald interval with residual degrees of
    freedom n - 1 (no intercept). Reversed: the report is the value 0."""
    fwd = s11 < s22
    bh = s12 / s11
    se = np.sqrt((s22 - s12**2 / s11) / ((n - 1) * s11))
    h = norm.ppf(1 - alpha / 2) * se
    return np.where(fwd, bh - h, np.nan), np.where(fwd, bh + h, np.nan), ~fwd


def decisions(set_fn):
    """Given the two sets (1->2, 2->1) as (lo, hi, zero), return boolean arrays (claim 1->2, claim 2->1)."""
    (l1, h1, z1), (l2, h2, z2) = set_fn
    return ~z1 & ~np.isnan(l1), ~z2 & ~np.isnan(l2)


@njit(cache=True)
def lr_direction(n, s11, s12, s22):
    """2 n (K_r - K_f): positive values favour 1 -> 2. K_r - K_f = log(Q_r / Q_f)."""
    return 2 * n * math.log((s11 + s22 - s12 * s12 / s22) / (s11 + s22 - s12 * s12 / s11))


def lr_direction_v(n, s11, s12, s22):
    return 2 * n * np.log((s11 + s22 - s12**2 / s22) / (s11 + s22 - s12**2 / s11))
