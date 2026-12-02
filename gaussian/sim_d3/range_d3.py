"""Effect ranges for d = 3 in the equal-variance linear Gaussian class (unknown order, unknown common variance).

Input everywhere: S = second moments divided by n (3 x 3), target = total effect of node i on node j, m = third node.
A range is returned as up to three intervals (one per order class with i before j) and a flag for the isolated value 0
(some order with j before i is not excluded). Classes: A = (i, j, m), B = (m, i, j), C = (i, m, j).

Constrained fit. T(psi) = min of tr(N S N') over N = I - M with effect psi; max log-likelihood = -(nd/2)(1 + log(2 pi T/d)).
Class A, B: T = T0 + (psi - c)^2 / g (closed form). Class C (u = effect of i on m minus its
least-squares value): T = T0 + min_u { S_ii u^2 + (psi - c - bm u)^2 / (g + u^2/Vm) }, stationary points = roots of a quintic.
Every set used here (Theorem 4, Strieder-Drton 2023 Thm 4.1 and 4.5) is {psi : T(psi) < cut}. With rho = cut - T0 and
z = sqrt(S_ii) u, the class C part is the image of a connected set, hence an INTERVAL centred at c, of half-width
    sqrt(g) * max_{0<=x<=rho} { |bm| sqrt(x) + sqrt((rho - x)(1 + x/Vm)) },      x = z^2,
a CONCAVE function of x, so the tangent at any point of [0, rho] bounds the maximum from above. The code returns that upper
bound, so the set can only be enlarged by rounding or by an unconverged search.
"""
import math
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from numba import njit
from scipy.stats import chi2

NAN, INF = math.nan, math.inf
D = 3
SLACK = 1e-11          # relative enlargement of every cut (rounding)


@njit(cache=True)
def reg(S, a, b, c):
    """Sequential least squares in the order (a, b, c): Saa, qhat (b on a), Vb, beta (c on b given a), Vc."""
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
    """(upper bound, attained value) of max_{0<=x<=rho} c sqrt(x) + sqrt((rho-x)(1+x/V)); c >= 0, rho > 0, V > 0.
    Concave in x: bisection on the derivative, then the tangent bound at the last point."""
    lo, hi = 0.0, rho
    x = rho * c * c / (1 + c * c)                       # maximiser for V = infinity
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
        # relative derivative small: accept a Newton-free bisection step
        x = 0.5 * (lo + hi)
        if hi - lo <= 1e-16 * rho:
            break
    # global cap, always valid (Cauchy-Schwarz with 1 + x/V <= 1 + rho/V)
    cap = math.sqrt(rho) * math.sqrt(c * c + 1 + rho / V)
    return min(up, cap), best


@njit(cache=True)
def level_set(S, i, j, cut, cut0, out):
    """{psi : T(psi) < cut} for the orders with i before j, plus 0 if an order with j before i has T < cut0.
    out (7,): loA, hiA, loB, hiB, loC, hiC, zero (nan = empty)."""
    m = 3 - i - j
    cut = cut * (1 + SLACK)
    cut0 = cut0 * (1 + SLACK)
    for k in range(6):
        out[k] = NAN
    # A: (i, j, m)
    Si, q, Vb, be, Vc = reg(S, i, j, m)
    rho = cut - (Si + Vb + Vc)
    if rho > 0:
        h = math.sqrt(rho / Si)
        out[0], out[1] = q - h, q + h
    # B: (m, i, j)
    Sm, q, Vb, be, Vc = reg(S, m, i, j)
    rho = cut - (Sm + Vb + Vc)
    if rho > 0:
        h = math.sqrt(rho / Vb)
        out[2], out[3] = be - h, be + h
    # C: (i, m, j)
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


# ---------------------------------------------------------------- profile (test statistic) at a given psi
def profile_T(S, i, j, psi):
    """T(psi): per class (A, B, C) and the unconstrained value of the orders with j before i. Class C: roots of the quintic
    S u D^2 - b (delta - b u) D - (delta - b u)^2 u / V = 0, D = g + u^2/V; plus a certified lower bound (cells)."""
    m = 3 - i - j
    Si, q, Vb, be, Vc = reg(S, i, j, m)
    A = Si + Vb + Vc + Si * (psi - q) ** 2
    Sm, q, Vb, be, Vc = reg(S, m, i, j)
    B = Sm + Vb + Vc + Vb * (psi - be) ** 2
    Si, q, V, b, Vc = reg(S, i, m, j)
    T0, g, dl = Si + V + Vc, 1 / Si, psi - S[i, j] / Si

    def F(u):
        return Si * u * u + (dl - b * u) ** 2 / (g + u * u / V)
    P = np.polynomial.Polynomial
    u, DD, e = P([0, 1.0]), P([g, 0, 1 / V]), P([dl, -b])
    rts = (Si * u * DD * DD - b * e * DD - e * e * u / V).roots()
    rts = np.append(rts[np.abs(rts.imag) < 1e-6 * (1 + np.abs(rts))].real, 0.0)
    C = T0 + F(rts).min()
    # certified lower bound: |u| <= sqrt(F(0)/Si); bound each term on each cell
    um = math.sqrt(F(0.0) / Si) * (1 + 1e-9) + 1e-300
    best = F(rts).min()
    low = _cells(Si, b, dl, g, V, um, best)
    return A, B, C, T0 + low, min(T_order(S, j, i, m), T_order(S, j, m, i), T_order(S, m, j, i))


def _cells(Si, b, dl, g, V, um, best, rounds=40, tol=1e-9):
    lo, hi = np.linspace(-um, um, 65)[:-1], np.linspace(-um, um, 65)[1:]
    low = best
    for _ in range(rounds):
        u2lo = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(lo**2, hi**2))
        u2hi = np.maximum(lo**2, hi**2)
        e1, e2 = dl - b * lo, dl - b * hi
        e2lo = np.where(e1 * e2 <= 0, 0.0, np.minimum(e1**2, e2**2))
        lb = Si * u2lo + e2lo / (g + u2hi / V)
        if lb.min() >= best * (1 - tol) or len(lo) > 400000:
            return min(lb.min(), best)
        keep = lb < best * (1 - tol)
        lo, hi = lo[keep], hi[keep]
        mid = 0.5 * (lo + hi)
        lo, hi = np.r_[lo, mid], np.r_[mid, hi]
    return min(lb.min(), best)


# ---------------------------------------------------------------- Theorem 4
def lgam3(z):
    return 1.5 * math.log(math.pi) + math.lgamma(z) + math.lgamma(z - 0.5) + math.lgamma(z - 1.0)


@njit(cache=True)
def _lgam3(z):
    return 1.5 * math.log(math.pi) + math.lgamma(z) + math.lgamma(z - 0.5) + math.lgamma(z - 1.0)


@njit(cache=True)
def det3(A):
    return (A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] ** 2) - A[0, 1] * (A[0, 1] * A[2, 2] - A[1, 2] * A[0, 2])
            + A[0, 2] * (A[0, 1] * A[1, 2] - A[1, 1] * A[0, 2]))


@njit(cache=True)
def log_m(S, n, nu, psi0):
    """log marginal likelihood of n zero-mean observations, Sigma ~ IW(psi0 I, nu), nu > 2."""
    z = 0.5 * (nu + n)
    P = n * S
    for a in range(3):
        P[a, a] += psi0
    return (-1.5 * n * math.log(math.pi) + _lgam3(z) - _lgam3(0.5 * nu) + 1.5 * nu * math.log(psi0)
            - z * math.log(det3(P)))


@njit(cache=True)
def cut_thm4(S, n, alpha, nu, psi0):
    """E_n(psi) < 1/alpha iff T(psi) < cut."""
    return 3 / (2 * math.pi) * math.exp(2 / (3.0 * n) * (math.log(1 / alpha) - log_m(S, n, nu, psi0)) - 1)


@njit(cache=True)
def range_thm4(S, i, j, n, alpha, nu, psi0, out):
    c = cut_thm4(S, n, alpha, nu, psi0)
    level_set(S, i, j, c, c, out)


# ---------------------------------------------------------------- Theorem 3
KMAX = 60


def thm3_radius(n, alpha, single=False, d=3):
    """r such that M_n(Sigma) < 1/alpha implies |W - I| < r entrywise, W = R S R', R Sigma R' = I.
    M_n >= phi(Z_q) + (d(d+1)/2 - 1) phi(0) for every q; mixture truncated at KMAX scales (only lowers M_n)."""
    nq = d * (d + 1)
    if single:
        L = math.log(nq / alpha)
        w, lam = np.array([1.0]), np.array([min(0.25, math.sqrt(L / (2 * n)))])
    else:
        k = np.arange(KMAX)
        w = 1.0 / ((k + 1) * (k + 2))
        lam = np.minimum(0.25, np.sqrt(np.log(nq / (alpha * w)) * 2.0 ** (-(k + 2))))
    lw = np.log(w / nq) - 2 * n * lam**2
    p0 = 2 * np.exp(lw).sum()
    target = 1 / alpha - (nq / 2 - 1) * p0

    def ok(z):
        x = lw + lam * z
        mx = x.max()
        return mx < 40 and (np.exp(x) + np.exp(lw - lam * z)).sum() < target
    lo, hi = 0.0, 1.0
    while ok(hi):
        hi *= 2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return hi / n * (1 + 1e-9)


def thm3_logM(W, n, alpha, single=False, d=3):
    """log M_n at a parameter with whitened second moments W."""
    nq = d * (d + 1)
    if single:
        L = math.log(nq / alpha)
        w, lam = np.array([1.0]), np.array([min(0.25, math.sqrt(L / (2 * n)))])
    else:
        k = np.arange(KMAX)
        w = 1.0 / ((k + 1) * (k + 2))
        lam = np.minimum(0.25, np.sqrt(np.log(nq / (alpha * w)) * 2.0 ** (-(k + 2))))
    Z = n * np.array([W[0, 0] - 1, W[1, 1] - 1, W[2, 2] - 1, W[0, 1], W[0, 2], W[1, 2]])
    x = (np.log(w / nq) - 2 * n * lam**2)[:, None, None] + lam[:, None, None] * np.array([1, -1])[None, :, None] * Z[None, None, :]
    mx = x.max()
    return mx + math.log(np.exp(x - mx).sum())


@njit(cache=True)
def thm3_order(S, a, b, c, r, ncell=200):
    """Outer bounds for a contributor in the order (a, b, c) with |W - I| <= r entrywise, r < 1,
    W = second moments of the residuals divided by s. Returns (feasible, dq, d1, d21):
    |q - qhat| <= dq, |cross(e_c, X_a)|/S_aa <= d1, |beta - betahat| <= d21.
    All bounds are nondecreasing in s, so only the largest cell of s that passes the necessary conditions matters."""
    Saa, q, Vb, be, Vc = reg(S, a, b, c)
    slo = max(Saa, max(Vb, Vc)) / (1 + r) * (1 - 1e-12)
    shi = Saa / (1 - r) * (1 + 1e-12)
    if slo > shi:
        return False, 0.0, 0.0, 0.0
    lr = math.log(shi / slo) / ncell
    for k in range(ncell):
        su = shi * math.exp(-lr * k) * (1 + 1e-12)
        sl = shi * math.exp(-lr * (k + 1)) * (1 - 1e-12)
        r2 = su * (1 + r) - Vb
        r3 = su * (1 + r) - Vc
        if r2 < 0 or r3 < 0:
            return False, 0.0, 0.0, 0.0
        g12 = min(r * su, math.sqrt(r2 * Saa))
        dq = g12 / Saa
        if Vb + g12 * g12 / Saa < sl * (1 - r):
            continue
        c1 = min(r * su, math.sqrt(r3 * Saa))
        c21 = min(r * su + dq * c1, math.sqrt(r3 * Vb))
        if Vc + c1 * c1 / Saa + c21 * c21 / Vb < sl * (1 - r):
            continue
        return True, dq, c1 / Saa, c21 / Vb
    return False, 0.0, 0.0, 0.0


@njit(cache=True)
def range_thm3(S, i, j, r, out):
    """Outer approximation (superset) of the Theorem 3 set, entry radius r. r >= 1: no bound on s, whole line."""
    m = 3 - i - j
    for k in range(6):
        out[k] = NAN
    if r >= 1:
        out[0], out[1], out[6] = -INF, INF, 1.0
        return
    f, dq, d1, d21 = thm3_order(S, i, j, m, r)
    if f:
        q = S[i, j] / S[i, i]
        out[0], out[1] = q - dq, q + dq
    f, dq, d1, d21 = thm3_order(S, m, i, j, r)
    if f:
        be = reg(S, m, i, j)[3]
        out[2], out[3] = be - d21, be + d21
    f, dq, d1, d21 = thm3_order(S, i, m, j, r)
    if f:
        be = reg(S, i, m, j)[3]
        ce = S[i, j] / S[i, i]
        h = d1 + (abs(be) + d21) * dq
        out[4], out[5] = ce - h, ce + h
    z = thm3_order(S, j, i, m, r)[0] or thm3_order(S, j, m, i, r)[0] or thm3_order(S, m, j, i, r)[0]
    out[6] = 1.0 if z else 0.0


# ---------------------------------------------------------------- comparators (fixed n)
CHI = {a: (chi2.ppf(1 - a, 3), chi2.ppf(1 - a, 2)) for a in (0.05, 0.1)}


@njit(cache=True)
def range_sd23(S, i, j, n, c3, c2, out):
    """Strieder and Drton 2023, Theorem 4.1 (d = 3): 2 * sup over the class minus 2 * sup over the null = 3 n log(T/Tmin)."""
    t = T_min(S)
    level_set(S, i, j, t * math.exp(c3 / (3.0 * n)), t * math.exp(c2 / (3.0 * n)), out)


@njit(cache=True)
def mle_sigma_inv(S):
    """Inverse covariance and log determinant of the maximum likelihood fit over the class (best of 6 orders)."""
    perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    best, bp = INF, perms[0]
    for p in perms:
        t = T_order(S, p[0], p[1], p[2])
        if t < best:
            best, bp = t, p
    a, b, c = bp
    Saa, q, Vb, be, Vc = reg(S, a, b, c)
    N = np.zeros((3, 3))
    N[a, a] = N[b, b] = N[c, c] = 1.0
    N[b, a] = -q
    N[c, b] = -be
    N[c, a] = -(S[a, c] / Saa - be * q)
    s = best / 3
    return N.T @ N / s, 3 * math.log(s), bp[0], bp[1], bp[2]


@njit(cache=True)
def range_slrt(S0, S1, k, i, j, alpha, out):
    """Split likelihood ratio (Wasserman, Ramdas and Balakrishnan 2020; Strieder and Drton 2023, Theorem 4.5):
    maximum likelihood fit over the class on S1, likelihood ratio on the k observations of S0, threshold 1/alpha."""
    Om, ld, a, b, c = mle_sigma_inv(S1)
    tr = 0.0
    for x in range(3):
        for y in range(3):
            tr += Om[x, y] * S0[x, y]
    # l0 = -k/2 (3 log 2pi + ld + tr); sup null = -(3k/2)(1 + log(2 pi T/3)); keep iff l0 - sup <= log(1/alpha)
    cut = 3 * math.exp((2 / float(k) * math.log(1 / alpha) + ld + tr) / 3 - 1)
    level_set(S0, i, j, cut, cut, out)


@njit(cache=True)
def range_dual(S, i, j, n, c3, c2, out):
    """Strieder and Drton 2024, Theorem 3.2, closed form: classical fit for Omega = Sigma^{-1} in the reversed orders; the
    effect of i on j is minus the direct coefficient of j in the regression of i on the nodes after i. Orders as in level_set."""
    m = 3 - i - j
    d = det3(S)
    O = np.empty((3, 3))
    for a in range(3):
        for b in range(3):
            a1, a2, b1, b2 = (a + 1) % 3, (a + 2) % 3, (b + 1) % 3, (b + 2) % 3
            O[a, b] = (S[a1, b1] * S[a2, b2] - S[a1, b2] * S[a2, b1]) / d
    K = T_min(O)
    cut, cut0 = K * math.exp(c3 / (3.0 * n)) * (1 + SLACK), K * math.exp(c2 / (3.0 * n)) * (1 + SLACK)
    for k in range(6):
        out[k] = NAN
    # (i, j, m): reversed order m, j, i, effect = -(coef of j in i on (m, j))
    Oa, q, Vb, be, Vc = reg(O, m, j, i)
    rho = cut - (Oa + Vb + Vc)
    if rho >= 0:
        h = math.sqrt(rho / Vb)
        out[0], out[1] = -be - h, -be + h
    # (m, i, j): reversed j, i, m, effect = -(coef of j in i on j)
    Oa, q, Vb, be, Vc = reg(O, j, i, m)
    rho = cut - (Oa + Vb + Vc)
    if rho >= 0:
        h = math.sqrt(rho / Oa)
        out[2], out[3] = -q - h, -q + h
    # (i, m, j): reversed j, m, i, effect = -(coef of j in i on (j, m))
    Oa, q, Vb, be, Vc = reg(O, m, j, i)          # coefficient of j given m
    T0 = T_order(O, j, m, i)
    rho = cut - T0
    if rho >= 0:
        h = math.sqrt(rho / Vb)
        out[4], out[5] = -be - h, -be + h
    z = min(T_order(O, m, i, j), T_order(O, i, m, j), T_order(O, i, j, m))
    out[6] = 1.0 if z <= cut0 else 0.0


@njit(cache=True)
def two_step(S, i, j, n, out):
    """Maximum likelihood order, then the 95 percent Wald interval (1.96) for the coefficient of i in the regression of j
    on i and the predecessors of i; {0} if j precedes i."""
    for k in range(7):
        out[k] = NAN
    Om, ld, a, b, c = mle_sigma_inv(S)
    pi, pj = 0, 0
    p = (a, b, c)
    for k in range(3):
        if p[k] == i:
            pi = k
        if p[k] == j:
            pj = k
    out[6] = 0.0
    if pj < pi:
        out[6] = 1.0
    elif pi == 0:
        be = S[i, j] / S[i, i]
        h = 1.96 * math.sqrt((S[j, j] - S[i, j] * be) / (S[i, i] * (n - 1)))
        out[0], out[1] = be - h, be + h
    else:
        Sm, q, V, be, Vc = reg(S, p[0], i, j)
        h = 1.96 * math.sqrt(Vc / (V * (n - 2)))
        out[0], out[1] = be - h, be + h


@njit(cache=True)
def diam(out):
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
def covers(out, psi):
    if psi == 0.0 and out[6] > 0:
        return True
    for k in (0, 2, 4):
        if out[k] < psi < out[k + 1]:
            return True
    return False


def as_union(out):
    """Sorted disjoint components [(lo, hi), ...]; the isolated value 0 appears as (0.0, 0.0)."""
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


METHODS = ("T4", "T3", "T3fix", "SD23", "SLRT", "Dual", "2step")


@njit(cache=True)
def run_all(S0, S1, k, n, i, j, psi, alpha, nu, psi0, r3, r3f, c3, c2, skip3):
    """S0, S1 (R, 3, 3): second moments of the two halves (k and n-k observations). Returns diam, cover (R, 7) and
    ncomp: number of nonempty parts."""
    R = S0.shape[0]
    di = np.empty((R, 7))
    co = np.empty((R, 7), dtype=np.bool_)
    out = np.empty(7)
    for t in range(R):
        S = (k * S0[t] + (n - k) * S1[t]) / n
        range_thm4(S, i, j, n, alpha, nu, psi0, out); di[t, 0] = diam(out); co[t, 0] = covers(out, psi)
        range_thm3(S, i, j, r3, out); di[t, 1] = diam(out); co[t, 1] = covers(out, psi)
        range_thm3(S, i, j, r3f, out); di[t, 2] = diam(out); co[t, 2] = covers(out, psi)
        range_sd23(S, i, j, n, c3, c2, out); di[t, 3] = diam(out); co[t, 3] = covers(out, psi)
        range_slrt(S0[t], S1[t], k, i, j, alpha, out); di[t, 4] = diam(out); co[t, 4] = covers(out, psi)
        range_dual(S, i, j, n, c3, c2, out); di[t, 5] = diam(out); co[t, 5] = covers(out, psi)
        two_step(S, i, j, n, out); di[t, 6] = diam(out); co[t, 6] = covers(out, psi)
    return di, co


def wishart(rng, n, A, R):
    """(R, 3, 3) second moments (divided by n) of n draws of N(0, A A'), Bartlett, n >= 3."""
    B = np.zeros((R, 3, 3))
    for a in range(3):
        B[:, a, a] = np.sqrt(rng.chisquare(n - a, R))
        for b in range(a):
            B[:, a, b] = rng.standard_normal(R)
    L = np.linalg.cholesky(A @ A.T)
    X = L @ B
    return X @ X.transpose(0, 2, 1) / n


def model(edges, s=1.0):
    """edges {(a, b): weight of a -> b}. Returns A with X = A e."""
    M = np.zeros((3, 3))
    for (a, b), w in edges.items():
        M[b, a] = w
    return math.sqrt(s) * np.linalg.inv(np.eye(3) - M)
