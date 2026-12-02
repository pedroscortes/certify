"""Effect range of Result 2 at d = 2 (closed form).

R_n = {psi : m_n / sup over models with effect psi of the likelihood < 1/alpha}, effect of node 1 on node 2.
R_n = I_n union Z_n, I_n an open interval around the least-squares coefficient, Z_n empty or {0}.
All functions are vectorised over the second moments.
"""
import numpy as np
from scipy.special import gammaln


def log_marginal_v(n, s11, s12, s22, det, psi0=1.0, nu=3.0):
    """Vectorised log m_n for Psi = psi0 * I; det = det S supplied without cancellation."""
    z = 0.5 * (nu + n)
    d = psi0 * psi0 + n * psi0 * (s11 + s22) + n * n * det
    return (-n * np.log(np.pi) + gammaln(z) + gammaln(z - 0.5) - gammaln(0.5 * nu) - gammaln(0.5 * nu - 0.5)
            + nu * np.log(psi0) - z * np.log(d))


def effect_range(n, s11, s12, s22, det=None, alpha=0.05, psi0=1.0, nu=3.0):
    """Returns (lo, hi, zero): the interval I_n = (lo, hi) (nan if empty) and whether 0 belongs to R_n."""
    s11, s12, s22 = (np.asarray(v, float) for v in (s11, s12, s22))
    D = np.maximum(s11 * s22 - s12**2, 0.0) if det is None else det
    lm = log_marginal_v(n, s11, s12, s22, D, psi0, nu)
    q = 2 * np.exp((np.log(1 / alpha) - lm) / n - 1 - np.log(2 * np.pi))
    h2 = (q - s11 - D / s11) / s11
    h = np.sqrt(np.where(h2 > 0, h2, np.nan))
    bh = s12 / s11
    return bh - h, bh + h, (s22 + D / s22) < q


def diameter(lo, hi, zero):
    """Distance between the extreme points of (interval) union ({0} if zero); 0 for an empty set."""
    e = np.isnan(lo)
    d = np.where(e, 0.0, hi - lo)
    return np.where(~e & zero, np.maximum(hi, 0) - np.minimum(lo, 0), d)


def covers(psi, lo, hi, zero):
    """psi = 0 is covered by Z_n or by the interval (0 in I_n implies Z_n = {0}); psi != 0 only by the interval."""
    inside = (psi > lo) & (psi < hi)
    return inside | zero if psi == 0 else inside
