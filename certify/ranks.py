"""Error laws, the dictionary of fixed conditional bets on the 16 x 16 rank cells, sequential ranks and exact slope order."""
import math
import os
import numpy as np
from numba import njit

M0 = 16
TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
EG = 0.5772156649015329


def sample_law(name, rng, n):
    """Standardised error laws."""
    if name == 'gauss': return rng.standard_normal(n)
    if name == 't5': return rng.standard_t(5, n) / np.sqrt(5 / 3)
    if name == 'laplace': return rng.laplace(0, 1 / np.sqrt(2), n)
    if name == 'uniform': return rng.uniform(-np.sqrt(3), np.sqrt(3), n)
    if name == 'logistic': return rng.logistic(0, np.sqrt(3) / np.pi, n)
    if name == 'gumbel': return (rng.gumbel(0, 1, n) - EG) * np.sqrt(6) / np.pi
    if name == 'exp': return rng.exponential(1, n) - 1
    if name == 'cauchy': return rng.standard_cauchy(n)
    raise KeyError(name)


def build_dictionary(seed=20261125):
    """Legendre tilts on the 16 x 16 cells (log densities, one row per bet)."""
    rng = np.random.default_rng(seed)
    x = (np.arange(M0) + .5) / M0 * 2 - 1
    V = np.vander(x, 5, increasing=True); Q, _ = np.linalg.qr(V); Q = Q * np.sign(Q[-1]) * np.sqrt(M0)
    P = Q[:, 1:]
    feats = [(1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2), (2, 3), (3, 2)]
    F = np.array([np.outer(P[:, j - 1], P[:, k - 1]) for j, k in feats]); ix = {f: i for i, f in enumerate(feats)}
    th = []

    def e(*z):
        v = np.zeros(8)
        for f, s in z: v[ix[f]] = s
        return v / np.linalg.norm(v)
    dirs = []
    for f in feats:
        for s in (1, -1): dirs.append(e((f, s)))
    for f, g in (((1, 3), (3, 1)), ((1, 2), (2, 1))):
        for s in (1, -1):
            for t in (1, -1): dirs.append(e((f, s), (g, t)))
    for d in dirs:
        for r in (.08, .16, .32, .64, 1.2): th.append(r * d)
    odd = np.array([[j % 2, k % 2] for j, k in feats]); tr = [ix[(k, j)] for j, k in feats]
    for _ in range(12):
        g = rng.standard_normal(8); g /= np.linalg.norm(g)
        for r in (.15, .4):
            for s in (1, -1):
                for t in (1, -1):
                    h = r * g * np.where(odd[:, 0] == 1, s, 1) * np.where(odd[:, 1] == 1, t, 1)
                    th.append(h); th.append(h[tr])
    th = np.array(th)
    L = np.tensordot(th, F, axes=(1, 0)); L = L - np.log(np.exp(L).mean(axis=(1, 2)))[:, None, None]
    return L.reshape(len(th), -1)


def build_lingam_dictionary(seed=7, ndraw=150000):
    """Smoothed cell histograms of LiNGAM copulas at three slopes and four reflections (log densities)."""
    from scipy.stats import rankdata
    rng = np.random.default_rng(seed); out = []
    S = ['laplace', 'uniform', 'exp', 'gauss']
    for fj in S:
        for fk in S:
            if fj == fk == 'gauss': continue
            ej = sample_law(fj, rng, ndraw); ek = sample_law(fk, rng, ndraw)
            for b in (.25, .5, 1., 2.):
                xk = b * ej + ek; u = (rankdata(xk) - .5) / ndraw; cu = (u * M0).astype(int)
                a0 = b / (1 + b * b)
                for a in (a0, a0 * .6, a0 * 1.35):
                    r = ej - a * xk; v = (rankdata(r) - .5) / ndraw; cv = (v * M0).astype(int)
                    H = np.bincount(cu * M0 + cv, minlength=256).astype(float).reshape(16, 16) + 2.; H /= H.sum()
                    for k in range(4):
                        G = H[::-1] if k & 1 else H; G = G[:, ::-1] if k & 2 else G
                        out.append(np.log(G * 256))
    return np.array(out).reshape(len(out), -1)


def _tables():
    f = os.path.join(TABLE_DIR, "lingam_dict.npy")      # cached on first use
    if os.path.exists(f):
        B = np.load(f)
    else:
        os.makedirs(TABLE_DIR, exist_ok=True)
        np.save(f, build_lingam_dictionary().astype(np.float32)); B = np.load(f)
    A = build_dictionary()
    LT = np.vstack([A, B.astype(float)]).T.copy()
    WD = np.r_[np.full(len(A), .25 / len(A)), np.full(len(B), .5 / len(B))]
    q = np.exp(LT).reshape(16, 16, -1)
    LT = np.ascontiguousarray(np.log(q / q.mean(0, keepdims=True)).reshape(256, -1))   # conditional bets: mean over u is 1
    return LT, np.log(WD), math.log(.25 / 16)


LT, LW_D, LW_H = _tables()
MS = np.array([2, 4, 8, 16]); AL = np.array([.5, 2., 8., 32.]); D = LT.shape[1]


@njit(cache=True)
def _less(a, b, P, Q, PH):
    l = P[a] * Q[b]; r = P[b] * Q[a]
    if l < r: return True
    if l > r: return False
    return PH[a] < PH[b]


@njit(cache=True)
def msort(P, Q, PH):
    """Stable merge sort of indices by (P/Q exactly, then PH); Q > 0."""
    n = P.size
    idx = np.arange(n); tmp = np.empty(n, np.int64)
    w = 1
    while w < n:
        for lo in range(0, n, 2 * w):
            mid = min(lo + w, n); hi = min(lo + 2 * w, n)
            a, b, k = lo, mid, lo
            while a < mid and b < hi:
                if _less(idx[b], idx[a], P, Q, PH):
                    tmp[k] = idx[b]; b += 1
                else:
                    tmp[k] = idx[a]; a += 1
                k += 1
            while a < mid: tmp[k] = idx[a]; a += 1; k += 1
            while b < hi: tmp[k] = idx[b]; b += 1; k += 1
        idx, tmp = tmp, idx
        w *= 2
    return idx


@njit(cache=True)
def below(ri, rt, ei, et):
    return ri < rt or (ri == rt and ei < et)


@njit(cache=True)
def seq_u(rk, xi):
    n = rk.size; U = np.empty(n)
    for t in range(n):
        r = 0
        for i in range(t):
            if rk[i] < rk[t]: r += 1
        U[t] = (r + xi[t]) / (t + 1)
    return U


def to_int(x):
    """(integer-valued doubles, True) if the values lie on a decimal or smallest-gap lattice with |values| < 2^25 after
    centring at the median; else (x, False)."""
    x = np.asarray(x, float)
    for d in range(9):
        y = x * 10.0**d; r = np.round(y)
        if np.all(np.abs(y - r) <= 1e-6):
            r = r - np.round(np.median(r))
            if np.abs(r).max() < 2**25: return r, True
            break
    u = np.unique(x)
    if u.size > 1:
        gp = np.diff(u); gp = gp[gp > 1e-9 * (u[-1] - u[0])]; h = gp.min(); y = (x - u[0]) / h; r = np.round(y)
        if np.all(np.abs(y - r) <= 1e-6) and r.max() < 2**25: return r - np.round(np.median(r)), True
    return x, False


def unit(x):
    """Recording unit: smallest gap between distinct values."""
    u = np.unique(x); g = np.diff(u); g = g[g > 1e-9 * (u[-1] - u[0])] if u.size > 1 else g
    return float(g.min()) if g.size else 0.
