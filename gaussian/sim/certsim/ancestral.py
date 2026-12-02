"""Ancestral certificate for d nodes (equal error variances), used at d = 3 in the simulations.

Model X = M X + e, e ~ N(0, s I), M acyclic, M[k, a] = weight of a -> k. Claim A(i, j): i is an ancestor of j. Its null is
the union of the order models with j before i. Exact null maxima for all claims from one forward and one backward subset
recursion (Prop 2): with v_k(T) the residual variance per observation of X_k on X_T,
    f(T) = min_{k in T} f(T \\ k) + v_k(T \\ k),   g(T) = min_{k not in T} g(T + k) + v_k(T),
    c_M = f(V),  c_A(i,j) = min_{T contains j, not i} f(T) + g(T),  c_P(i,j) = min_{T not containing j} f(T) + v_j(T \\ i) + g(T + j),
    log sup_N L_n = -(n d / 2) (1 + log(2 pi c_N / d)).
Numerators: the order mixture m_om (uniform over the d! orders; s ~ IG(a0, b0), rows of weights ~ N(0, s I), closed form per
order) or the inverse-Wishart(psi0 I, nu) mixture. E_ij = m_n / sup over the null; claim certified when E_ij >= 1/alpha.
Theorem 3: with probability at least 1 - alpha, simultaneously for all n and all claims, every certified claim is true and
E_M < 1/alpha (class not rejected). No correction for multiplicity. Known zero mean; for an unknown mean feed the Helmert
rows sqrt((t-1)/t) (X_t - mean of X_1..X_{t-1}) (iid N(0, Sigma), one row fewer).
Output at n: certified ancestral pairs (a strict partial order if the class is not rejected at n), undecided pairs, and
"class rejected" when E_M >= 1/alpha. Certified claims are kept (running maxima); the running set is "true on the event" only
its transitive closure may contain cycles off the model.
"""
import itertools
import math
import numpy as np
from numba import njit

INF = math.inf
LOG2PI = math.log(2 * math.pi)


@njit(cache=True)
def _logdet_sub(S, T, d, idx):
    """log det S[T, T] by Cholesky (T a bitmask); -inf... returned as nan if not positive definite."""
    m = 0
    for a in range(d):
        if T >> a & 1:
            idx[m] = a
            m += 1
    L = np.zeros((m, m))
    ld = 0.0
    for p in range(m):
        for q in range(p + 1):
            s = S[idx[p], idx[q]]
            for r in range(q):
                s -= L[p, r] * L[q, r]
            if p == q:
                if not s > 0:
                    return math.nan
                L[p, p] = math.sqrt(s)
                ld += 2 * math.log(L[p, p])
            else:
                L[p, q] = s / L[q, q]
    return ld


@njit(cache=True)
def null_costs(S):
    """(c_M, c_A[d, d], c_P[d, d]) for second moments S (d x d, positive definite). c_A[i, j]: claim 'i ancestor of j'."""
    d = S.shape[0]
    nT = 1 << d
    idx = np.empty(d, dtype=np.int64)
    L = np.zeros(nT)
    for T in range(1, nT):
        L[T] = _logdet_sub(S, T, d, idx)
    R = np.full((d, nT), math.nan)
    for T in range(nT):
        for k in range(d):
            if not (T >> k & 1):
                R[k, T] = math.exp(L[T | (1 << k)] - L[T])
    f = np.full(nT, INF)
    g = np.full(nT, INF)
    f[0] = 0.0
    g[nT - 1] = 0.0
    for T in range(1, nT):
        for k in range(d):
            if T >> k & 1:
                v = f[T ^ (1 << k)] + R[k, T ^ (1 << k)]
                if v < f[T]:
                    f[T] = v
    for T in range(nT - 2, -1, -1):
        for k in range(d):
            if not (T >> k & 1):
                v = g[T | (1 << k)] + R[k, T]
                if v < g[T]:
                    g[T] = v
    anc = np.full((d, d), INF)
    par = np.full((d, d), INF)
    for T in range(nT):
        for j in range(d):
            for i in range(d):
                if i == j:
                    continue
                if (T >> j & 1) and not (T >> i & 1):
                    v = f[T] + g[T]
                    if v < anc[i, j]:
                        anc[i, j] = v
                if not (T >> j & 1):
                    v = f[T] + R[j, T & ~(1 << i)] + g[T | (1 << j)]
                    if v < par[i, j]:
                        par[i, j] = v
    return f[nT - 1], anc, par


@njit(cache=True)
def _solve_quad(G, v):
    """v' G^{-1} v and log det G for a small positive definite G (Cholesky)."""
    m = G.shape[0]
    L = np.zeros((m, m))
    ld = 0.0
    for p in range(m):
        for q in range(p + 1):
            s = G[p, q]
            for r in range(q):
                s -= L[p, r] * L[q, r]
            if p == q:
                L[p, p] = math.sqrt(s)
                ld += 2 * math.log(L[p, p])
            else:
                L[p, q] = s / L[q, q]
    z = np.zeros(m)
    for p in range(m):
        s = v[p]
        for r in range(p):
            s -= L[p, r] * z[r]
        z[p] = s / L[p, p]
    return (z * z).sum(), ld


@njit(cache=True)
def logm_order(W, n, orders, a0, b0):
    """log of the order-mixture marginal likelihood of n zero-mean rows with scatter W; orders: (d!, d) int array."""
    d = W.shape[0]
    K = orders.shape[0]
    vals = np.empty(K)
    A = a0 + n * d / 2.0
    for o in range(K):
        Rs = 0.0
        ld = 0.0
        for x in range(d):
            k = orders[o, x]
            if x == 0:
                Rs += W[k, k]
                continue
            G = np.empty((x, x))
            v = np.empty(x)
            for p in range(x):
                v[p] = W[orders[o, p], k]
                for q in range(x):
                    G[p, q] = W[orders[o, p], orders[o, q]] + (1.0 if p == q else 0.0)
            qf, l = _solve_quad(G, v)
            Rs += W[k, k] - qf
            ld += l
        vals[o] = (-n * d / 2.0 * LOG2PI - ld / 2 + math.lgamma(A) - math.lgamma(a0) + a0 * math.log(b0)
                   - A * math.log(b0 + Rs / 2))
    m = vals.max()
    return m + math.log(np.exp(vals - m).sum()) - math.log(K)


@njit(cache=True)
def _lgd(x, d):
    s = d * (d - 1) / 4.0 * math.log(math.pi)
    for a in range(d):
        s += math.lgamma(x - a / 2.0)
    return s


@njit(cache=True)
def logm_iw(W, n, nu, psi0):
    """log marginal likelihood, Sigma ~ IW(psi0 I, nu), nu > d - 1."""
    d = W.shape[0]
    x = (nu + n) / 2.0
    P = W.copy()
    for a in range(d):
        P[a, a] += psi0
    idx = np.empty(d, dtype=np.int64)
    ld = _logdet_sub(P, (1 << d) - 1, d, idx)
    return -n * d / 2.0 * math.log(math.pi) + _lgd(x, d) - _lgd(nu / 2.0, d) + nu * d / 2.0 * math.log(psi0) - x * ld


@njit(cache=True)
def log_e_all(W, n, orders, numerator, a0, b0, nu, psi0):
    """(log E_M, log E^A[d, d], log E^P[d, d]) at n with scatter W. numerator 0: order mixture, 1: inverse Wishart."""
    d = W.shape[0]
    S = W / n
    full, anc, par = null_costs(S)
    lm = logm_order(W, n, orders, a0, b0) if numerator == 0 else logm_iw(W, n, nu, psi0)
    base = lm + n * d / 2.0 * LOG2PI + n * d / 2.0
    eA = np.full((d, d), -INF)
    eP = np.full((d, d), -INF)
    for i in range(d):
        for j in range(d):
            if i != j:
                eA[i, j] = base + n * d / 2.0 * math.log(anc[i, j] / d)
                eP[i, j] = base + n * d / 2.0 * math.log(par[i, j] / d)
    return base + n * d / 2.0 * math.log(full / d), eA, eP


def all_orders(d):
    return np.array(list(itertools.permutations(range(d))), dtype=np.int64)


@njit(cache=True)
def run_path(rng, Lc, nmax, orders, numerator, a0, b0, nu, psi0, thr, target_i, target_j, stop_on_target, looks):
    """One path X = Lc z (Lc: d x d). Monitored at the looks (sorted int array; use arange(d, nmax+1) for every n).
    Returns (tA[d, d], tP[d, d], t_reject): first certification times (0 = never) of ancestral and parent claims and of the
    class rejection. Stops at nmax, or when the target ancestral claim is certified if stop_on_target."""
    d = Lc.shape[0]
    W = np.zeros((d, d))
    tA = np.zeros((d, d), dtype=np.int64)
    tP = np.zeros((d, d), dtype=np.int64)
    trej = 0
    li = 0
    z = np.empty(d)
    for n in range(1, nmax + 1):
        for a in range(d):
            z[a] = rng.standard_normal()
        x = np.zeros(d)
        for a in range(d):
            for b in range(d):
                x[a] += Lc[a, b] * z[b]
        for a in range(d):
            for b in range(d):
                W[a, b] += x[a] * x[b]
        if li >= looks.size or n != looks[li]:
            continue
        li += 1
        if n < d:
            continue
        eM, eA, eP = log_e_all(W, n, orders, numerator, a0, b0, nu, psi0)
        if trej == 0 and eM >= thr:
            trej = n
        for i in range(d):
            for j in range(d):
                if i != j:
                    if tA[i, j] == 0 and eA[i, j] >= thr:
                        tA[i, j] = n
                    if tP[i, j] == 0 and eP[i, j] >= thr:
                        tP[i, j] = n
        if stop_on_target and tA[target_i, target_j] > 0:
            break
    return tA, tP, trej


def certify(X, alpha=0.05, numerator="order", a0=1.0, b0=1.0, nu=None, psi0=1.0, centre=False):
    """Certificate on a data matrix (n x d) at its last row, with running maxima over all n >= d.
    Returns dict: certified ancestral pairs, certified parent pairs, undecided pairs, class rejected (at some n), and
    whether the certified ancestral set at the last n is a strict partial order."""
    X = np.asarray(X, float)
    if centre:
        X = helmert(X)
    n, d = X.shape
    orders = all_orders(d)
    num = 0 if numerator == "order" else 1
    nu = float(d + 1) if nu is None else float(nu)
    thr = math.log(1 / alpha)
    W = np.zeros((d, d))
    cA = np.zeros((d, d), bool)
    cP = np.zeros((d, d), bool)
    rej = False
    eA = eP = None
    for t in range(n):
        W += np.outer(X[t], X[t])
        if t + 1 >= d:
            eM, eA, eP = log_e_all(W, t + 1, orders, num, a0, b0, nu, psi0)
            rej |= eM >= thr
            cA |= eA >= thr
            cP |= eP >= thr
    last = (eA >= thr) if eA is not None else cA
    po = not np.any(last & last.T)
    anc = [(i, j) for i in range(d) for j in range(d) if cA[i, j]]
    und = [(i, j) for i in range(d) for j in range(i + 1, d) if not cA[i, j] and not cA[j, i]]
    return dict(n=n, ancestral=anc, parent=[(i, j) for i in range(d) for j in range(d) if cP[i, j]], undecided=und,
                class_rejected=bool(rej), partial_order_at_last_n=bool(po))


def helmert(X):
    """Rows sqrt((t-1)/t) (X_t - mean of the first t - 1 rows), t = 2..n: iid N(0, Sigma) if X is iid N(mu, Sigma)."""
    X = np.asarray(X, float)
    t = np.arange(1, X.shape[0])[:, None]
    prev = np.cumsum(X, 0)[:-1] / t
    return np.sqrt(t / (t + 1.0)) * (X[1:] - prev)


def model_cov(M, s=1.0):
    A = np.linalg.inv(np.eye(len(M)) - M)
    return s * A @ A.T


def edges(d, *e):
    """M from (a, k, w) triples: weight w of a -> k."""
    M = np.zeros((d, d))
    for a, k, w in e:
        M[k, a] = w
    return M


def separation(M, s=1.0):
    """K_ij = inf over the null of KL(Sigma || .) for all ancestral claims (exact, Prop 2 at S = Sigma)."""
    S = model_cov(M, s)
    d = len(M)
    full, anc, par = null_costs(S)
    ld = np.linalg.slogdet(S)[1]
    k = lambda c: 0.5 * d * np.log(c / d) - 0.5 * ld
    return k(anc), k(par)
