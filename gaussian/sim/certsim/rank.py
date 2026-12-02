"""Rank certificate for two variables with unknown error laws.

Null for the claim 'j causes k': R_k = {x_k independent of x_j - a x_k for some a}. Randomised sequential ranks U_t of x_k
(lexicographic in (x_k, label)) and V_t(a) of the residuals x_j - a x_k (lexicographic in (residual, eta)); conditional bets
on a 16 x 16 grid (Dirichlet histograms on 2, 4, 8, 16 grids and a dictionary of Legendre tilts and LiNGAM copulas, each bet
integrating to one over u for every v); E_n = inf over a in R of E_n(a); claim when E_n >= 1/alpha.

Exact infimum with ties:
E_n(.) is piecewise constant; it is evaluated on every open cell between breakpoints AND at every breakpoint (state at the
breakpoint by the lexicographic rule). Breakpoints a = (x_j,t - x_j,i) / (x_k,t - x_k,i) are compared EXACTLY: data on a
lattice are mapped to integers (|values| < 2^25 after centring at the median), slopes are kept as (p, q) with q > 0 and
compared by p1 q2 vs p2 q1, exact in float64 since every product is below 2^52. Data that are not on a lattice are compared
as floating slopes p / q (ties then have probability zero). A certificate is issued only by the exact search; the list of
candidate slopes only decides when to run it.

Both directions: each at alpha/2 by default (at independence, Gaussian pairs and lines both nulls hold).
Reading of a certificate: 'the reversed linear model with independent errors is excluded'.

Dequantisation (OPTIONAL, off by default). Rounding of both recorded variables takes the law out of the null in general,
and rounded Gaussian pairs then produce directions. Two options: 'null-response' adds independent
U(-h/2, h/2) noise (h the recording unit) to the effect variable of each null model separately (x_j when testing j -> k):
the null law stays in R (validity exact) and residual ties disappear; 'both' adds noise to both variables (a diagnostic;
not a test of the recorded-data null).
"""
import math
import os
import numpy as np
from numba import njit

M0 = 16
TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
EG = 0.5772156649015329


def sample_law(name, rng, n):
    """Standardised laws used to build the LiNGAM dictionary (port of sim_unknown_shape/laws.py)."""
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
    f = os.path.join(TABLE_DIR, "lingam_dict.npy")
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


# ---------------------------------------------------------------- bets
@njit(cache=True)
def mix(ld, lh, lwd, lwh):
    m = -1e300
    for i in range(ld.size):
        if ld[i] + lwd[i] > m: m = ld[i] + lwd[i]
    for v in lh.ravel():
        if v + lwh > m: m = v + lwh
    s = 0.
    for i in range(ld.size):
        z = ld[i] + lwd[i] - m
        if z > -40: s += np.exp(z)
    for v in lh.ravel(): s += np.exp(v + lwh - m)
    return m + np.log(s)


@njit(cache=True)
def add_point(u, v, ld, lh, cnt, LT, MS, AL):
    cu = min(int(u * 16), 15); cv = min(int(v * 16), 15)
    row = LT[cu * 16 + cv]
    for d in range(ld.size): ld[d] += row[d]
    for im in range(MS.size):
        m = MS[im]; c = (cu * m // 16) * m + (cv * m // 16)
        for ia in range(AL.size):
            lh[im, ia] += np.log(m * (cnt[im, c] + AL[ia]) / (cnt[im, 256 + (cv * m // 16)] + AL[ia] * m))
        cnt[im, c] += 1; cnt[im, 256 + (cv * m // 16)] += 1


@njit(cache=True)
def move(ld, lh, cnt, cu, c1, c2, LT, MS, AL):
    r1 = LT[cu * 16 + c1]; r2 = LT[cu * 16 + c2]
    for d in range(ld.size): ld[d] += r2[d] - r1[d]
    for im in range(MS.size):
        m = MS[im]; b1 = (cu * m // 16) * m + (c1 * m // 16); b2 = (cu * m // 16) * m + (c2 * m // 16)
        if b1 != b2:
            v1 = 256 + (c1 * m // 16); v2 = 256 + (c2 * m // 16)
            for ia in range(AL.size):
                lh[im, ia] += np.log((cnt[im, b2] + AL[ia]) / (cnt[im, b1] - 1 + AL[ia])) + (np.log((cnt[im, v1] - 1 + AL[ia] * m) / (cnt[im, v2] + AL[ia] * m)) if v1 != v2 else 0.0)
            cnt[im, b1] -= 1; cnt[im, b2] += 1; cnt[im, v1] -= 1; cnt[im, v2] += 1


# ---------------------------------------------------------------- exact ordering of slopes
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


@njit(cache=True)
def state_at(a, xj, U, xk, eta, zeta, n, LT, MS, AL, D):
    ld = np.zeros(D); lh = np.zeros((MS.size, AL.size)); cnt = np.zeros((MS.size, 272))
    for t in range(n):
        rt = xj[t] - a * xk[t]; r = 0
        for i in range(t):
            if below(xj[i] - a * xk[i], rt, eta[i], eta[t]): r += 1
        add_point(U[t], (r + zeta[t]) / (t + 1), ld, lh, cnt, LT, MS, AL)
    return ld, lh, cnt


@njit(cache=True)
def exact_inf(xj, U, xk, eta, zeta, n, exact, LT, MS, AL, D, lwd, lwh):
    """(inf over a of log E_n(a), a minimiser, 1 if the minimiser is a breakpoint). exact: slopes compared as integer
    fractions (data on a lattice, already integers); otherwise as floating ratios."""
    cap = 64; K = 0
    eP = np.empty(cap); eQ = np.empty(cap); ePH = np.empty(cap, np.int64); eT = np.empty(cap, np.int64); eC = np.empty(cap, np.int64)
    cv0 = np.empty(n, np.int64)
    for t in range(n):
        r = 0
        sp = np.empty(t); sq = np.empty(t); ph = np.empty(t, np.int64); sg = np.empty(t, np.int64); q0 = 0
        for i in range(t):
            dk = xk[t] - xk[i]
            if dk == 0.0:
                if below(xj[i], xj[t], eta[i], eta[t]): r += 1
                continue
            dj = xj[t] - xj[i]
            if exact:
                if dk > 0:
                    sp[q0] = dj; sq[q0] = dk
                else:
                    sp[q0] = -dj; sq[q0] = -dk
            else:
                sp[q0] = dj / dk; sq[q0] = 1.0
            if dk > 0:     # i below t for a < a0, above for a > a0; at a0 below iff eta_i < eta_t
                r += 1; sg[q0] = -1; ph[q0] = 0 if eta[i] > eta[t] else 1
            else:          # i above t for a < a0, below for a > a0; at a0 below iff eta_i < eta_t
                sg[q0] = 1; ph[q0] = 0 if eta[i] < eta[t] else 1
            q0 += 1
        o = msort(sp[:q0], sq[:q0], ph[:q0])
        c = min(int((r + zeta[t]) / (t + 1) * 16), 15); cv0[t] = c
        for z in range(q0):
            qq = o[z]
            r += sg[qq]
            c2 = min(int((r + zeta[t]) / (t + 1) * 16), 15)
            if c2 != c:
                if K == cap:
                    cap *= 2
                    eP2 = np.empty(cap); eP2[:K] = eP[:K]; eP = eP2
                    eQ2 = np.empty(cap); eQ2[:K] = eQ[:K]; eQ = eQ2
                    e3 = np.empty(cap, np.int64); e3[:K] = ePH[:K]; ePH = e3
                    e4 = np.empty(cap, np.int64); e4[:K] = eT[:K]; eT = e4
                    e5 = np.empty(cap, np.int64); e5[:K] = eC[:K]; eC = e5
                eP[K] = sp[qq]; eQ[K] = sq[qq]; ePH[K] = ph[qq]; eT[K] = t; eC[K] = c2; K += 1; c = c2
    ld = np.zeros(D); lh = np.zeros((MS.size, AL.size)); cnt = np.zeros((MS.size, 272))
    for t in range(n): add_point(U[t], (cv0[t] + .5) / 16, ld, lh, cnt, LT, MS, AL)
    best = mix(ld, lh, lwd, lwh); pt = 0
    if K == 0: return best, 0.0, 0
    P = eP[:K]; Q = eQ[:K]; PH = ePH[:K]
    o = msort(P, Q, PH)
    abest = P[o[0]] / Q[o[0]] - 1.0
    cur = cv0.copy(); z = 0
    while z < K:
        g0 = o[z]
        # ph = 0 events of this breakpoint, then the state AT the breakpoint
        while z < K and P[o[z]] * Q[g0] == P[g0] * Q[o[z]] and PH[o[z]] == 0:
            e = o[z]; t = eT[e]; move(ld, lh, cnt, min(int(U[t] * 16), 15), cur[t], eC[e], LT, MS, AL); cur[t] = eC[e]; z += 1
        v = mix(ld, lh, lwd, lwh)
        if v < best: best = v; abest = P[g0] / Q[g0]; pt = 1
        while z < K and P[o[z]] * Q[g0] == P[g0] * Q[o[z]]:
            e = o[z]; t = eT[e]; move(ld, lh, cnt, min(int(U[t] * 16), 15), cur[t], eC[e], LT, MS, AL); cur[t] = eC[e]; z += 1
        v = mix(ld, lh, lwd, lwh)
        if v < best:
            best = v; pt = 0
            a0 = P[g0] / Q[g0]
            abest = .5 * (a0 + P[o[z]] / Q[o[z]]) if z < K else a0 + 1.0
    return best, abest, pt


@njit(cache=True)
def certify(xj, xk, rk, xi, eta, zeta, sc, thr, nmin, exact, LT, MS, AL, D, lwd, lwh):
    """First n >= nmin with exact inf >= thr (every n monitored), else -1; and the number of exact searches."""
    N = xj.size; U = seq_u(rk, xi)
    cap = 400; ca = np.empty(cap); LD = np.zeros((cap, D)); LH = np.zeros((cap, MS.size, AL.size)); CN = np.zeros((cap, MS.size, 272)); nc = 0
    for gq in (0., .1, .25, .4, .55, .7, .85, 1., 1.2, -.1, -.25, -.5, -.75, -1.):
        ld, lh, cn = state_at(gq * sc, xj, U, xk, eta, zeta, nmin - 1, LT, MS, AL, D)
        ca[nc] = gq * sc; LD[nc] = ld; LH[nc] = lh; CN[nc] = cn; nc += 1
    nex = 0; last = 0
    for n in range(nmin, N + 1):
        t = n - 1
        for c in range(nc):
            rt = xj[t] - ca[c] * xk[t]; r = 0
            for i in range(t):
                if below(xj[i] - ca[c] * xk[i], rt, eta[i], eta[t]): r += 1
            add_point(U[t], (r + zeta[t]) / (t + 1), LD[c], LH[c], CN[c], LT, MS, AL)
        ok = True
        if mix(LD[last], LH[last], lwd, lwh) < thr: ok = False
        else:
            for c in range(nc):
                if mix(LD[c], LH[c], lwd, lwh) < thr: ok = False; last = c; break
        if ok:
            nex += 1
            v, a, p = exact_inf(xj, U, xk, eta, zeta, n, exact, LT, MS, AL, D, lwd, lwh)
            if v >= thr: return n, nex
            if nc == cap: nc -= 1
            ld, lh, cn = state_at(a, xj, U, xk, eta, zeta, n, LT, MS, AL, D)
            ca[nc] = a; LD[nc] = ld; LH[nc] = lh; CN[nc] = cn; last = nc; nc += 1
    return -1, nex


# ---------------------------------------------------------------- user level
def to_int(x):
    """(integer-valued doubles, True) if x 10^d is integral to 1e-6 for some d <= 8 with |values - median| < 2^25, or if the
    values sit on a lattice of their smallest gap (a positive affine map, which leaves ranks and the certificate unchanged);
    else (x, False)."""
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
    u = np.unique(x); g = np.diff(u); g = g[g > 1e-9 * (u[-1] - u[0])] if u.size > 1 else g
    return float(g.min()) if g.size else 0.


def one(xj, xk, seed, alpha=0.05, nmin=10, final=False):
    """Test of R_k (claim 'j causes k'). Returns (first certified n or -1, number of exact searches, data were on a lattice,
    final exact log inf (nan unless final))."""
    xj, ij = to_int(xj); xk, ik = to_int(xk); exact = bool(ij and ik)
    if not exact:
        xj, xk = np.asarray(xj, float), np.asarray(xk, float)
    n = xj.size; g = np.random.default_rng(seed)
    lab, xi, ze, eta = g.uniform(size=(4, n))
    rk = np.empty(n, np.int64); rk[np.lexsort((lab, xk))] = np.arange(n)
    sj = np.median(np.abs(xj - np.median(xj))) or xj.std() or 1.; sk = np.median(np.abs(xk - np.median(xk))) or xk.std() or 1.
    t, nex = certify(xj, xk, rk, xi, eta, ze, sj / sk, math.log(1 / alpha), nmin, exact, LT, MS, AL, D, LW_D, LW_H)
    v = math.nan
    if final:
        v = exact_inf(xj, seq_u(rk, xi), xk, eta, ze, n, exact, LT, MS, AL, D, LW_D, LW_H)[0]
    return int(t), int(nex), exact, v


def both(xc, xe, seed, alpha=0.05, split=True, dequantise="none", nmin=10):
    """Both directions. split: each at alpha/2 (joint level alpha also at independence and Gaussian pairs).
    Outcome AGREE ('c causes e' certified only), DISAGREE, BOTH (both linear independent-error models excluded), UNDECIDED."""
    a = alpha / 2 if split else alpha
    xc, xe = np.asarray(xc, float), np.asarray(xe, float)
    seed = list(np.atleast_1d(seed))
    g = np.random.default_rng(seed + [99])
    if dequantise == "both":
        xc = xc + unit(xc) * g.uniform(-.5, .5, xc.size); xe = xe + unit(xe) * g.uniform(-.5, .5, xe.size)
        f = one(xc, xe, seed + [0], a, nmin); r = one(xe, xc, seed + [1], a, nmin)
    elif dequantise == "null-response":
        f = one(xc + unit(xc) * g.uniform(-.5, .5, xc.size), xe, seed + [0], a, nmin)   # null of c -> e: e causes c
        r = one(xe + unit(xe) * g.uniform(-.5, .5, xe.size), xc, seed + [1], a, nmin)
    elif dequantise == "none":
        f = one(xc, xe, seed + [0], a, nmin); r = one(xe, xc, seed + [1], a, nmin)
    else:
        raise ValueError(dequantise)
    out = {(1, 0): "AGREE", (0, 1): "DISAGREE", (1, 1): "BOTH", (0, 0): "UNDECIDED"}[(int(f[0] > 0), int(r[0] > 0))]
    return dict(out=out, t_ce=f[0], t_ec=r[0], exact=f[2] and r[2], searches=f[1] + r[1])
