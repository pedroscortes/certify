"""Two-node equal-variance certificate (Result 1).

Claim j -> k is tested against the null R = {k -> j, or no edge}, i.e. Sigma_r(a, s) = s^2 [[1+a^2, a], [a, 1]]
in the order (j, k). For each null element

    M_n = (1 - eta) * Lambda_n + eta * N_n,
    log Lambda_n = (n / 2) (a^2 / s^2) (S_kk - S_jj)           (likelihood of the mirror forward model / null),
    log N_n      = log m_n - log prod N(X_t; 0, Sigma_r(a, s))  (inverse-Wishart(Psi, nu) mixture / null),

and E_n = inf over (a, s) of M_n. The infimum equals the maximum over one weight w in [0, 1) of an explicit concave
lower bound (Proposition 11 and P-2), found by bisection on logit(w). Each trial weight gives a lower bound LOW on
log E_n and, at its minimiser, an upper bound UP. The claim is certified when LOW minus a rounding margin reaches
log(1/alpha); nothing has to converge for validity.

State per stream: n and three sums. All arithmetic per step is O(1).
"""
import math
import numpy as np
from numba import njit

INF = math.inf
LOGPI = math.log(math.pi)
LOG2PI = math.log(2 * math.pi)

# status codes
UNDECIDED, JK, KJ, REJECT = 0, 1, 2, 3
STATUS = {0: "undecided", 1: "j->k", 2: "k->j", 3: "model rejected (both certified)"}


@njit(cache=True)
def log_marginal(n, sjj, sjk, skk, pjj, pjk, pkk, nu):
    """log m_n: zero-mean Gaussian likelihood integrated over Sigma ~ IW(Psi, nu). S = second moments (sums / n)."""
    z = 0.5 * (nu + n)
    dP = pjj * pkk - pjk * pjk
    dS = max(sjj * skk - sjk * sjk, 0.0)
    det = dP + n * (pjj * skk + pkk * sjj - 2 * pjk * sjk) + n * n * dS
    return (-n * LOGPI + math.lgamma(z) + math.lgamma(z - 0.5) - math.lgamma(0.5 * nu) - math.lgamma(0.5 * nu - 0.5)
            + 0.5 * nu * math.log(dP) - z * math.log(det))


@njit(cache=True)
def _eval(l, n, sjj, sjk, skk, A, eta):
    """(feasible, lower bound e, log x, log y, a, t) at logit weight l; A = log m_n + n log(2 pi)."""
    c = math.exp(l) if l > -INF else 0.0
    sp = skk + c * (skk - sjj)
    if not sp > 0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    a = sjk / sp
    Q = sjj + skk - a * sjk
    if not Q > 0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    t = 2.0 / Q
    if l == -INF:
        w, v, H = 0.0, 1.0, 0.0
    else:
        lw = -math.log1p(math.exp(-l)) if l > -700 else l
        lv = -math.log1p(math.exp(l)) if l < 700 else -l
        w, v = math.exp(lw), math.exp(lv)
        H = -(w * lw if w > 0 else 0.0) - (v * lv if v > 0 else 0.0)
    e = w * math.log1p(-eta) + v * (math.log(eta) + A + n * (1.0 + math.log(0.5 * Q))) + H
    lx = math.log1p(-eta) + 0.5 * n * t * a * a * (skk - sjj)
    ly = math.log(eta) + A - n * math.log(t) + 0.5 * n * t * (sjj - 2 * a * sjk + (1 + a * a) * skk)
    return True, e, lx, ly, a, t


@njit(cache=True)
def _lae(x, y):
    m = max(x, y)
    return m + math.log1p(math.exp(-abs(x - y)))


@njit(cache=True)
def eps_n(n, sjj, skk):
    return 10 * 2.2e-16 * n * (1 + abs(math.log(sjj)) + abs(math.log(skk))) * math.log(n + 2.0)


@njit(cache=True)
def decide(n, sjj, sjk, skk, logm, eta, thr, itmax=200, gap=0.0, l0=-INF):
    """Decide log E_n >= thr for the claim j -> k. Returns (LOW, UP, stop, n_eval, a, s2, l_best).
    thr = inf runs the search to convergence and returns the bracket (used in tests).
    (a, s2) is the null element at the best weight. l0 is the first trial weight (logit): any value gives valid
    bounds, so the best weight of the previous n may be used (warm start); -inf (w = 0) is the pseudocode default."""
    if not (skk > 0 and sjj > 0):
        return -INF, INF, False, 0, 0.0, 0.0, -INF
    A = logm + n * LOG2PI
    eps = eps_n(n, sjj, skk)
    low, up = -INF, INF
    lo, hi, l, l_best = -500.0, 500.0, l0, -INF
    a_best, s2_best = 0.0, 0.0
    ev = 0
    for _ in range(itmax):
        ok, e, lx, ly, a, t = _eval(l, n, sjj, sjk, skk, A, eta)
        ev += 1
        if not ok:
            hi = l
        else:
            if e > low:
                low, a_best, s2_best, l_best = e, a, 1.0 / t, l
            up = min(up, _lae(lx, ly))
            if low - eps >= thr:
                return low, up, True, ev, a_best, s2_best, l_best
            if up < thr and thr < INF:
                return low, up, False, ev, a_best, s2_best, l_best
            if up - low <= gap:
                break
            if l == -INF:
                l = max(-30.0, min(30.0, lx - ly))
                continue
            if lx - ly - l > 0:
                lo = l
            else:
                hi = l
        trial = lx - ly if (ok and ev <= 3) else 0.5 * (lo + hi)
        l = trial if lo < trial < hi else 0.5 * (lo + hi)
        if hi - lo < 1e-13 * max(1.0, abs(l)):
            break
    return low, up, low - eps >= thr, ev, a_best, s2_best, l_best


def log_e_bracket(n, sjj, sjk, skk, psi=(1.0, 0.0, 1.0), nu=3.0, eta=0.1, claim="jk"):
    """Converged bracket [LOW, UP] for log E_n of one claim, psi = (psi_jj, psi_jk, psi_kk)."""
    lm = log_marginal(n, sjj, sjk, skk, *psi, nu)
    if claim == "jk":
        r = decide(n, sjj, sjk, skk, lm, eta, INF)
    elif claim == "kj":
        r = decide(n, skk, sjk, sjj, lm, eta, INF)   # same m_n, indices exchanged
    else:
        raise ValueError(claim)
    return r[0], r[1]


class TwoNodeCertificate:
    """Streaming use. update(x_j, x_k) returns the current status; certified claims are kept (a certificate is
    valid at any stopping time, so it is never withdrawn). Status 3 means both claims were certified, which is
    reported as a rejection of the model class and not as a direction."""

    def __init__(self, alpha=0.05, eta=0.1, psi=(1.0, 0.0, 1.0), nu=3.0):
        if not (0 < alpha < 1 and 0 < eta < 1 and nu > 1 and psi[0] * psi[2] > psi[1] ** 2 and psi[0] > 0):
            raise ValueError("need alpha, eta in (0,1), nu > 1, Psi positive definite")
        self.alpha, self.eta, self.psi, self.nu = alpha, eta, tuple(map(float, psi)), float(nu)
        self.thr = math.log(1 / alpha)
        self.n, self.T = 0, [0.0, 0.0, 0.0]
        self.tau_jk = self.tau_kj = None
        self.bracket_jk = self.bracket_kj = (0.0, 0.0)   # log E_0 = 0

    def update(self, xj, xk):
        self.n += 1
        n, T = self.n, self.T
        T[0] += xj * xj; T[1] += xj * xk; T[2] += xk * xk
        jj, jk, kk = T[0] / n, T[1] / n, T[2] / n
        lm = log_marginal(n, jj, jk, kk, *self.psi, self.nu)
        r = decide(n, jj, jk, kk, lm, self.eta, self.thr)
        self.bracket_jk = r[:2]
        if r[2] and self.tau_jk is None:
            self.tau_jk = n
        r = decide(n, kk, jk, jj, lm, self.eta, self.thr)
        self.bracket_kj = r[:2]
        if r[2] and self.tau_kj is None:
            self.tau_kj = n
        return self.status

    @property
    def status(self):
        return (JK if self.tau_jk is not None else 0) + (KJ if self.tau_kj is not None else 0)


@njit(cache=True)
def run_path(rng, l11, l21, l22, nmax, stop_first, psi, nu, eta, thr):
    """Simulate X = (l11 z1, l21 z1 + l22 z2) and monitor both claims at every n up to nmax.
    Returns (tau_jk, tau_kj), 0 meaning not certified. stop_first: stop at the first certificate."""
    T11 = T12 = T22 = 0.0
    tjk = 0
    tkj = 0
    w1 = w2 = -INF
    for n in range(1, nmax + 1):
        z1 = rng.standard_normal()
        z2 = rng.standard_normal()
        x = l11 * z1
        y = l21 * z1 + l22 * z2
        T11 += x * x; T12 += x * y; T22 += y * y
        s11, s12, s22 = T11 / n, T12 / n, T22 / n
        lm = log_marginal(n, s11, s12, s22, psi[0], psi[1], psi[2], nu)
        if tjk == 0:
            r = decide(n, s11, s12, s22, lm, eta, thr, 200, 0.0, w1)
            w1 = r[6]
            if r[2]:
                tjk = n
        if tkj == 0:
            r = decide(n, s22, s12, s11, lm, eta, thr, 200, 0.0, w2)
            w2 = r[6]
            if r[2]:
                tkj = n
        if (stop_first and (tjk or tkj)) or (tjk and tkj):
            break
    return tjk, tkj


@njit(cache=True)
def run_paths(rng, R, l11, l21, l22, nmax, stop_first, psi, nu, eta, thr):
    out = np.zeros((R, 2), dtype=np.int64)
    for r in range(R):
        a, b = run_path(rng, l11, l21, l22, nmax, stop_first, psi, nu, eta, thr)
        out[r, 0] = a
        out[r, 1] = b
    return out


def K_forward(b):
    """inf over reversed models of KL(forward b || rival)."""
    b = np.asarray(b, float)
    return np.log1p(b**4 / (2 * (1 + b**2)))


def sigma_forward(b, s=1.0, var_ratio=1.0):
    """Covariance in the order (j, k) of X_j = e_j, X_k = b X_j + e_k, Var e_j = s^2, Var e_k = var_ratio s^2."""
    return s * s * np.array([[1.0, b], [b, b * b + var_ratio]])


def sigma_reversed(a, s=1.0):
    return s * s * np.array([[1 + a * a, a], [a, 1.0]])


def chol(S):
    L = np.linalg.cholesky(np.asarray(S, float))
    return L[0, 0], L[1, 0], L[1, 1]
