"""Fixed-n and group-sequential comparators: the smooth rank statistic S_M (and rank HSIC) inverted exactly over the slope,
with distribution-free null quantiles from iid uniform pairs; the class is rejected when inf_a S_n(a) exceeds c_n.
"""
import math
import numpy as np
from numba import njit

ALPHA = 0.05


def grid4(nmax, n0=20):
    """G4 = round(20 * 2^(j/4)), j = 0, 1, ...: four points per doubling."""
    out = []; j = 0
    while True:
        n = int(round(n0 * 2 ** (j / 4)))
        if n > nmax: break
        out.append(n); j += 1
    return out


def jindex(n, n0=20):
    return int(round(4 * math.log2(n / n0)))


_BAS = {}


def basis(n, M=4):
    """n x M array: orthonormal discrete polynomials of degree 1..M on scores (r + 1/2)/n, sum zero, sum of squares n."""
    k = (n, M)
    if k not in _BAS:
        x = (np.arange(n) + 0.5) / n * 2 - 1
        V = np.vander(x, M + 1, increasing=True); Q, _ = np.linalg.qr(V)
        Q = Q[:, 1:] * np.sign(Q[-1, 1:]) * math.sqrt(n)
        _BAS[k] = np.ascontiguousarray(Q)
    return _BAS[k]


_KER = {}


def rank_kernel(n):
    """Gaussian kernel on rank scores (r + 1/2)/n, median-heuristic bandwidth: (kernel, doubly centred kernel, bandwidth)."""
    if n not in _KER:
        s = (np.arange(n) + 0.5) / n
        d = np.abs(s[:, None] - s[None, :])
        sig = float(np.median(d[np.triu_indices(n, 1)]))
        Kr = np.exp(-d ** 2 / (2 * sig ** 2))
        Kc = Kr - Kr.mean(0)[None, :] - Kr.mean(1)[:, None] + Kr.mean()
        _KER[n] = (np.ascontiguousarray(Kr), np.ascontiguousarray(Kc), sig)
    return _KER[n]


# ---------------------------------------------------------------- statistics at a given rank configuration
@njit(cache=True)
def _smooth_from_ranks(ru, rv, phi, Mmax):
    """S_M for M = 1..Mmax from integer ranks ru (of x_k) and rv (of residuals), 0-based."""
    n = ru.size; T = np.zeros((Mmax, Mmax))
    for i in range(n):
        for p in range(Mmax):
            a = phi[ru[i], p]
            for q in range(Mmax):
                T[p, q] += a * phi[rv[i], q]
    out = np.zeros(Mmax)
    for M in range(1, Mmax + 1):
        s = 0.
        for p in range(M):
            for q in range(M): s += T[p, q] * T[p, q]
        out[M - 1] = s / n
    return out


@njit(cache=True)
def _hsic_from_ranks(ru, rv, Kc, Kr):
    n = ru.size; s = 0.
    for i in range(n):
        for m in range(n):
            s += Kc[ru[i], ru[m]] * Kr[rv[i], rv[m]]
    return s / n


def ranks(v):
    r = np.empty(v.size, np.int64); r[np.argsort(v, kind="mergesort")] = np.arange(v.size); return r


# ---------------------------------------------------------------- exact inversion
@njit(cache=True)
def _breakpoints(xj, xk):
    n = xj.size; P = n * (n - 1) // 2
    s = np.empty(P); I = np.empty(P, np.int32); L = np.empty(P, np.int32); z = 0; ties = 0
    for i in range(n):
        for l in range(i + 1, n):
            dk = xk[i] - xk[l]
            if dk == 0.0:
                ties += 1; s[z] = np.inf
            else:
                s[z] = (xj[i] - xj[l]) / dk
            I[z] = i; L[z] = l; z += 1
    return s, I, L, ties


@njit(cache=True)
def _resync(xj, xk, a, pos):
    r = xj - a * xk; o = np.argsort(r, kind="mergesort")
    for k in range(o.size): pos[o[k]] = k


@njit(cache=True)
def _skip(s, o, z):
    """Last index of the run of breakpoints equal (in floating point) to s[o[z]]."""
    v = s[o[z]]
    while z + 1 < o.size and s[o[z + 1]] == v: z += 1
    return z


@njit(cache=True)
def _smooth_sweep(xj, xk, ru, phi, Mmax, s, I, L, o):
    """Infimum over slopes of S_M (M = 1..Mmax); returns (infs, argmin slopes, resyncs, final-state check)."""
    n = xj.size; P = o.size
    pos = ru.copy()
    T = np.zeros((Mmax, Mmax))
    for i in range(n):
        for p in range(Mmax):
            for q in range(Mmax): T[p, q] += phi[ru[i], p] * phi[pos[i], q]
    best = np.full(Mmax, np.inf); amin = np.full(Mmax, -np.inf)
    nres = 0
    z = -1
    while z < P:
        if z >= 0:
            e = o[z]; i = I[e]; l = L[e]; pi = pos[i]; pl = pos[l]
            if pi - pl == 1 or pl - pi == 1:
                for p in range(Mmax):
                    dp = phi[ru[i], p] - phi[ru[l], p]
                    for q in range(Mmax): T[p, q] += dp * (phi[pl, q] - phi[pi, q])
                pos[i] = pl; pos[l] = pi
            else:
                nres += 1
                z = _skip(s, o, z)
                e = o[z]
                am = 0.5 * (s[e] + s[o[z + 1]]) if z + 1 < P else s[e] + 1.0
                _resync(xj, xk, am, pos)
                T[:, :] = 0.
                for m in range(n):
                    for p in range(Mmax):
                        for q in range(Mmax): T[p, q] += phi[ru[m], p] * phi[pos[m], q]
        for M in range(1, Mmax + 1):
            v = 0.
            for p in range(M):
                for q in range(M): v += T[p, q] * T[p, q]
            v /= n
            if v < best[M - 1]:
                best[M - 1] = v
                if z < 0: amin[M - 1] = -np.inf
                elif z + 1 < P: amin[M - 1] = 0.5 * (s[o[z]] + s[o[z + 1]])
                else: amin[M - 1] = s[o[z]] + 1.0
        z += 1
    ok = 1
    for i in range(n):
        if pos[i] != n - 1 - ru[i]: ok = 0
    return best, amin, nres, ok


@njit(cache=True)
def _hsic_sweep(xj, xk, ru, Kc, Kr, s, I, L, o):
    n = xj.size; P = o.size
    pos = ru.copy()
    h = 0.
    for i in range(n):
        for m in range(n): h += Kc[ru[i], ru[m]] * Kr[pos[i], pos[m]]
    best = h; amin = -np.inf; nres = 0
    z = 0
    while z < P:
        e = o[z]; i = I[e]; l = L[e]; pi = pos[i]; pl = pos[l]
        if pi - pl == 1 or pl - pi == 1:
            d = 0.
            for m in range(n):
                if m != i and m != l:
                    d += (Kc[ru[i], ru[m]] - Kc[ru[l], ru[m]]) * (Kr[pl, pos[m]] - Kr[pi, pos[m]])
            h += 2.0 * d
            pos[i] = pl; pos[l] = pi
        else:
            nres += 1
            z = _skip(s, o, z)
            e = o[z]
            am = 0.5 * (s[e] + s[o[z + 1]]) if z + 1 < P else s[e] + 1.0
            _resync(xj, xk, am, pos)
            h = 0.
            for a_ in range(n):
                for m in range(n): h += Kc[ru[a_], ru[m]] * Kr[pos[a_], pos[m]]
        if h < best:
            best = h
            amin = 0.5 * (s[o[z]] + s[o[z + 1]]) if z + 1 < P else s[o[z]] + 1.0
        z += 1
    ok = 1
    for i in range(n):
        if pos[i] != n - 1 - ru[i]: ok = 0
    return best / n, amin, nres, ok


def inf_stats(xj, xk, Mmax=4, hsic=False):
    """Exact infimum over a in R of S_M(a), M = 1..Mmax (and of rank HSIC if hsic=True) for the null R_k.
    Returns dict(smooth=array(Mmax), a_smooth=array, hsic=float or nan, a_hsic, resyncs, ok)."""
    xj = np.ascontiguousarray(xj, float); xk = np.ascontiguousarray(xk, float); n = xj.size
    s, I, L, ties = _breakpoints(xj, xk)
    if ties:
        raise ValueError("ties in x_k: out of scope for the fixed-n inversion")
    o = np.argsort(s, kind="quicksort")
    ru = ranks(xk); phi = basis(n, Mmax)
    b, am, nres, ok = _smooth_sweep(xj, xk, ru, phi, Mmax, s, I, L, o)
    out = dict(smooth=b, a_smooth=am, resyncs=int(nres), ok=bool(ok), hsic=math.nan, a_hsic=math.nan)
    if hsic:
        Kr, Kc, _ = rank_kernel(n)
        h, ah, nr2, ok2 = _hsic_sweep(xj, xk, ru, Kc, Kr, s, I, L, o)
        out.update(hsic=float(h), a_hsic=float(ah), resyncs=out["resyncs"] + int(nr2), ok=out["ok"] and bool(ok2))
    return out


# ---------------------------------------------------------------- null distribution (distribution-free) and boundaries
@njit(cache=True)
def _null_block(B, ns, Mmax, phis, offs, seed, Nmax):
    """B iid-uniform paths of length Nmax; S_M (M = 1..Mmax) at each prefix n in ns (sorted); phis stacked bases."""
    np.random.seed(seed)
    out = np.empty((B, ns.size, Mmax))
    for b in range(B):
        u = np.random.random(Nmax); v = np.random.random(Nmax)
        for k in range(ns.size):
            n = ns[k]; ou = np.argsort(u[:n]); ov = np.argsort(v[:n])
            ru = np.empty(n, np.int64); rv = np.empty(n, np.int64)
            for r in range(n): ru[ou[r]] = r; rv[ov[r]] = r
            phi = phis[offs[k]:offs[k] + n]
            out[b, k] = _smooth_from_ranks(ru, rv, phi, Mmax)
    return out


def null_sim(ns, B, seed, Mmax=4):
    ns = np.asarray(sorted(ns), np.int64)
    phis = np.vstack([basis(int(n), Mmax) for n in ns]); offs = np.r_[0, np.cumsum(ns)[:-1]].astype(np.int64)
    return _null_block(int(B), ns, Mmax, phis, offs, int(seed), int(ns.max()))


def hsic_null(n, B, seed):
    Kr, Kc, _ = rank_kernel(n); g = np.random.default_rng(seed); ru = np.arange(n)
    return np.array([_hsic_from_ranks(ru, g.permutation(n), Kc, Kr) for _ in range(B)])


def crit(null, level, conf_z=2.326):
    """Conservative (1 - level) quantile: order statistic at the upper 99 percent binomial bound of the index."""
    x = np.sort(np.asarray(null)); B = x.size
    k = int(math.ceil(B * (1 - level) + conf_z * math.sqrt(B * level * (1 - level))))
    return float(x[min(k, B - 1)])


def obf_spend(t, level):
    """Lan-DeMets O'Brien-Fleming-type spending for a one-sided level: 2 - 2 Phi(z_{1-level/2} / sqrt(t))."""
    from scipy.stats import norm
    return float(2 - 2 * norm.cdf(norm.ppf(1 - level / 2) / math.sqrt(t)))


def gs_bounds(null_cols, ns, level, kind):
    """Boundaries for looks at ns from the joint null sample: 'bonf' (level/K per look) or 'obf' (alpha spending, n_k / n_K)."""
    K = len(ns); X = np.asarray(null_cols)
    if kind == "bonf":
        return [crit(X[:, k], level / K) for k in range(K)]
    B = X.shape[0]; alive = np.ones(B, bool); c = []; prev = 0.0
    for k in range(K):
        sp = obf_spend(ns[k] / ns[-1], level); inc = max(sp - prev, 0.0); prev = sp
        allowed = int(math.floor(inc * B - 2.326 * math.sqrt(max(inc * B, 1e-12))))
        xs = np.sort(X[alive, k])[::-1]
        ck = xs[allowed] if 0 <= allowed < xs.size else (xs[0] if xs.size else np.inf)   # exactly 'allowed' exceed (no ties)
        if allowed < 0: ck = xs[0] if xs.size else np.inf
        c.append(float(ck)); alive &= ~(X[:, k] > ck)
    return c


def gs_first(stat_cols, bounds):
    """First look index at which stat > bound (-1 never)."""
    S = np.asarray(stat_cols); hit = S > np.asarray(bounds)[None, :]
    f = np.where(hit.any(1), hit.argmax(1), -1)
    return f
