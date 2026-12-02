"""Effect range T4 (inverse-Wishart numerator, supremum denominator) for d = 2 and d = 3,
with a scale-free prior and centring for an unknown mean. Comparators at d = 3: Strieder and Drton 2023 Theorem 4.1 and the
two-step report. The d = 3 search follows ../sim_d3/range_d3.py; d = 2 uses range.py.

Target: total effect of node i on node j. Set representation (7 floats): intervals (lo, hi) for the order classes
A = (i, j, m), B = (m, i, j), C = (i, m, j) (nan = empty; at d = 2 only the first slot is used) and a flag for the isolated
value 0 (some order with j before i is not excluded).

Scale-free prior. Of the two defaults compared, conditioning on the first
n0 = 3 rows is implemented: g = tr(sum of x x' over those rows) / (n0 d), numerator IW(g I, nu) and denominator on the
remaining rows. Reasons: it is exactly scale equivariant (the 25-point mixture is not), it was within 3 percent of the
oracle-scale diameter against 8 percent for the mixture at d = 3, and it costs no log 25 in log E; validity holds
conditionally on the first rows. Price: three rows.
Centring: the Helmert rows sqrt((t-1)/t) (X_t - mean of X_1..X_{t-1}) are iid N(0, Sigma); with an unknown mean the
range is computed from them (n - 1 rows). An EMPTY set rejects the whole equal-variance class (under the class this has
probability at most alpha at all n together); it is reported as "class rejected" and is not counted as a width.
"""
import math
import numpy as np
from numba import njit
from scipy.stats import chi2
from .range import effect_range

NAN, INF = math.nan, math.inf
SLACK = 1e-11
N0 = 3


# ---------------------------------------------------------------- d = 3 kernel (port)
@njit(cache=True)
def reg(S, a, b, c):
    Saa = S[a, a]
    q = S[a, b] / Saa
    Vb = S[b, b] - S[a, b] * q
    beta = (S[b, c] - q * S[a, c]) / Vb
    Vc = S[c, c] - S[a, c] ** 2 / Saa - Vb * beta * beta
    return Saa, q, Vb, beta, Vc


@njit(cache=True)
def T_order(S, a, b, c):
    Saa, q, Vb, beta, Vc = reg(S, a, b, c)
    return Saa + Vb + Vc


@njit(cache=True)
def _g(x, c, rho, V):
    return c * math.sqrt(x) + math.sqrt(max((rho - x) * (1 + x / V), 0.0))


@njit(cache=True)
def half_width_C(c, rho, V):
    """Upper bound on max_{0<=x<=rho} c sqrt(x) + sqrt((rho-x)(1+x/V)) (concave): tangent bound at the last bisection point,
    capped by the closed form sqrt(rho) sqrt(c^2 + 1 + rho/V)."""
    lo, hi = 0.0, rho
    x = rho * c * c / (1 + c * c)
    best = max(_g(0.0, c, rho, V), _g(rho, c, rho, V))
    up = INF
    if c == 0.0:
        x = max(0.0, 0.5 * (rho - V))
        if x == 0.0:
            return math.sqrt(rho), math.sqrt(rho)
    for it in range(80):
        if not (lo < x < hi):
            x = 0.5 * (lo + hi)
        P = (rho - x) * (1 + x / V)
        if not (x > 0 and P > 0):
            break
        val = c * math.sqrt(x) + math.sqrt(P)
        der = 0.5 * c / math.sqrt(x) + 0.5 * (rho / V - 1 - 2 * x / V) / math.sqrt(P)
        best = max(best, val)
        up = min(up, val + (der * (rho - x) if der > 0 else -der * x))
        if up - best <= 1e-13 * best:
            break
        if der > 0:
            lo = x
        else:
            hi = x
        x = 0.5 * (lo + hi)
        if hi - lo <= 1e-16 * rho:
            break
    cap = math.sqrt(rho) * math.sqrt(c * c + 1 + rho / V)
    return min(up, cap), best


@njit(cache=True)
def level_set(S, i, j, cut, cut0, out):
    """{psi : T(psi) < cut} for the orders with i before j, plus 0 if an order with j before i has T < cut0.
    Requires S positive definite (n >= 3); otherwise the whole line is returned."""
    m = 3 - i - j
    for k in range(6):
        out[k] = NAN
    det = (S[0, 0] * (S[1, 1] * S[2, 2] - S[1, 2] ** 2) - S[0, 1] * (S[0, 1] * S[2, 2] - S[1, 2] * S[0, 2])
           + S[0, 2] * (S[0, 1] * S[1, 2] - S[1, 1] * S[0, 2]))
    if not (det > 0 and S[0, 0] > 0 and S[1, 1] > 0 and S[2, 2] > 0):
        out[0], out[1], out[6] = -INF, INF, 1.0
        return
    cut = cut * (1 + SLACK)
    cut0 = cut0 * (1 + SLACK)
    Si, q, Vb, be, Vc = reg(S, i, j, m)
    rho = cut - (Si + Vb + Vc)
    if rho > 0:
        h = math.sqrt(rho / Si)
        out[0], out[1] = q - h, q + h
    Sm, q, Vb, be, Vc = reg(S, m, i, j)
    rho = cut - (Sm + Vb + Vc)
    if rho > 0:
        h = math.sqrt(rho / Vb)
        out[2], out[3] = be - h, be + h
    Si, q, Vb, be, Vc = reg(S, i, m, j)
    rho = cut - (Si + Vb + Vc)
    if rho > 0:
        h = half_width_C(abs(be), rho, Vb)[0] / math.sqrt(Si)
        ce = S[i, j] / Si
        out[4], out[5] = ce - h, ce + h
    z = min(T_order(S, j, i, m), T_order(S, j, m, i), T_order(S, m, j, i))
    out[6] = 1.0 if z < cut0 else 0.0


@njit(cache=True)
def T_min(S):
    return min(T_order(S, 0, 1, 2), T_order(S, 0, 2, 1), T_order(S, 1, 0, 2),
               T_order(S, 1, 2, 0), T_order(S, 2, 0, 1), T_order(S, 2, 1, 0))


@njit(cache=True)
def _lgam3(z):
    return 1.5 * math.log(math.pi) + math.lgamma(z) + math.lgamma(z - 0.5) + math.lgamma(z - 1.0)


@njit(cache=True)
def det3(A):
    return (A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] ** 2) - A[0, 1] * (A[0, 1] * A[2, 2] - A[1, 2] * A[0, 2])
            + A[0, 2] * (A[0, 1] * A[1, 2] - A[1, 1] * A[0, 2]))


@njit(cache=True)
def log_m3(S, n, nu, psi0):
    """log marginal likelihood of n zero-mean rows with second moments S (divided by n), Sigma ~ IW(psi0 I, nu)."""
    z = 0.5 * (nu + n)
    P = n * S
    for a in range(3):
        P[a, a] += psi0
    return (-1.5 * n * math.log(math.pi) + _lgam3(z) - _lgam3(0.5 * nu) + 1.5 * nu * math.log(psi0) - z * math.log(det3(P)))


@njit(cache=True)
def t4_d3(S, n, i, j, alpha, nu, psi0, out):
    """Theorem 4 set at d = 3: E_n(psi) < 1/alpha iff T(psi) < cut."""
    c = 3 / (2 * math.pi) * math.exp(2 / (3.0 * n) * (math.log(1 / alpha) - log_m3(S.copy(), n, nu, psi0)) - 1)
    level_set(S, i, j, c, c, out)


@njit(cache=True)
def sd23_d3(S, i, j, n, c3, c2, out):
    """Strieder and Drton 2023, Theorem 4.1 (fixed n): 3 n log(T / T_min) below the chi-square quantiles (3 df, 2 df for 0)."""
    t = T_min(S)
    level_set(S, i, j, t * math.exp(c3 / (3.0 * n)), t * math.exp(c2 / (3.0 * n)), out)


@njit(cache=True)
def two_step_d3(S, i, j, n, out):
    """Maximum likelihood order, then the 95 percent Wald interval (1.96) for the coefficient of i in the regression of j on
    i and the predecessors of i; {0} if j precedes i."""
    for k in range(7):
        out[k] = NAN
    perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    best, bp = INF, perms[0]
    for p in perms:
        t = T_order(S, p[0], p[1], p[2])
        if t < best:
            best, bp = t, p
    pi, pj = 0, 0
    for k in range(3):
        if bp[k] == i:
            pi = k
        if bp[k] == j:
            pj = k
    out[6] = 0.0
    if pj < pi:
        out[6] = 1.0
    elif pi == 0:
        be = S[i, j] / S[i, i]
        h = 1.96 * math.sqrt((S[j, j] - S[i, j] * be) / (S[i, i] * (n - 1)))
        out[0], out[1] = be - h, be + h
    else:
        Sm, q, V, be, Vc = reg(S, bp[0], i, j)
        h = 1.96 * math.sqrt(Vc / (V * (n - 2)))
        out[0], out[1] = be - h, be + h


# ---------------------------------------------------------------- common set utilities
@njit(cache=True)
def diam(out):
    """Distance between the extreme points (0 included when flagged); 0 for an empty or one-point set."""
    lo, hi = INF, -INF
    for k in (0, 2, 4):
        if out[k] == out[k]:
            lo = min(lo, out[k])
            hi = max(hi, out[k + 1])
    if out[6] > 0:
        lo = min(lo, 0.0)
        hi = max(hi, 0.0)
    return hi - lo if hi >= lo else 0.0


@njit(cache=True)
def is_empty(out):
    for k in (0, 2, 4):
        if out[k] == out[k]:
            return False
    return not out[6] > 0


@njit(cache=True)
def covers(out, psi):
    if psi == 0.0 and out[6] > 0:
        return True
    for k in (0, 2, 4):
        if out[k] < psi < out[k + 1]:
            return True
    return False


def as_union(out):
    iv = sorted([(out[k], out[k + 1]) for k in (0, 2, 4) if not math.isnan(out[k])])
    res = []
    for lo, hi in iv:
        if res and lo < res[-1][1]:
            res[-1] = (res[-1][0], max(hi, res[-1][1]))
        else:
            res.append((lo, hi))
    if out[6] > 0 and not any(lo < 0 < hi for lo, hi in res):
        res.append((0.0, 0.0))
    return sorted(res)


# ---------------------------------------------------------------- scale-free T4 for d = 2 and 3
def t4_scale_free(W_first, W_rest, n_rest, i, j, alpha=0.05, nu=None, n0=N0):
    """T4 with the prior scale from the first n0 rows. W_first, W_rest: scatter matrices (sums of x x') of the first n0 rows and
    of the n_rest following rows (zero-mean or Helmert rows). Returns the 7-slot set."""
    d = W_rest.shape[0]
    g = np.trace(W_first) / (n0 * d)
    S = W_rest / (n_rest * g)
    out = np.empty(7)
    if d == 3:
        t4_d3(S, n_rest, i, j, alpha, 4.0 if nu is None else nu, 1.0, out)
    elif d == 2:
        P = S if (i, j) == (0, 1) else S[::-1, ::-1]
        lo, hi, z = effect_range(n_rest, P[0, 0], P[0, 1], P[1, 1], alpha=alpha, psi0=1.0, nu=3.0 if nu is None else nu)
        out[:] = NAN
        out[0], out[1] = float(lo), float(hi)
        out[6] = 1.0 if bool(z) else 0.0
    else:
        raise ValueError("d must be 2 or 3")
    return out


def t4_from_data(X, i, j, alpha=0.05, centre=True, n0=N0, nu=None):
    """T4 range (scale-free, centred if centre) from a data matrix, at its last row."""
    from .ancestral import helmert
    Y = helmert(X) if centre else np.asarray(X, float)
    W1 = Y[:n0].T @ Y[:n0]
    W2 = Y[n0:].T @ Y[n0:]
    out = t4_scale_free(W1, W2, Y.shape[0] - n0, i, j, alpha, nu, n0)
    return dict(set=as_union(out), empty=bool(is_empty(out)), diameter=float(diam(out)), raw=out,
                reading="class rejected (no equal-variance model fits)" if is_empty(out) else "range")


def wishart(rng, n, A, R):
    """(R, d, d) SCATTER matrices (sums) of n draws of N(0, A A'), Bartlett decomposition, n >= d."""
    d = A.shape[0]
    B = np.zeros((R, d, d))
    for a in range(d):
        B[:, a, a] = np.sqrt(rng.chisquare(n - a, R))
        for b in range(a):
            B[:, a, b] = rng.standard_normal(R)
    L = np.linalg.cholesky(A @ A.T)
    X = L @ B
    return X @ X.transpose(0, 2, 1)


def model3(edges, s=1.0, scale=None):
    """edges {(a, b): weight of a -> b}; returns A with X = A e, e ~ N(0, I) (equal variances s), optionally rows rescaled."""
    M = np.zeros((3, 3))
    for (a, b), w in edges.items():
        M[b, a] = w
    A = math.sqrt(s) * np.linalg.inv(np.eye(3) - M)
    if scale is not None:
        A = np.diag(scale) @ A
    return A


CHI = {a: (chi2.ppf(1 - a, 3), chi2.ppf(1 - a, 2)) for a in (0.05, 0.1)}
