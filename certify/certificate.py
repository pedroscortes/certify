"""Rank certificate with a mixture prior: the covered Dirichlet-row prior (grids m = 2^k, weights 1/(k(k+1)), concentrations
1/2 and 4^i with a tail bound above 4^I_MAX, grid bound mbar(n)), the implemented prior, and their half-half mixture (hybrid).
"""
import math
import numpy as np
from numba import njit
from . import ranks as K
from .ranks import msort, below, seq_u, to_int, unit

I_MAX = 16


def mbar(n):
    m = 16
    while 4 * (2 * m) ** 2 <= n:
        m *= 2
    return m


def n_on(m):
    return 1 if m <= 16 else 4 * m * m


class Prior:
    def __init__(self, name, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd):
        self.name = name; self.RES = int(RES)
        self.G = np.asarray(G, np.int64); self.GON = np.asarray(GON, np.int64)
        self.cg = np.asarray(cg, np.int64); self.cal = np.asarray(cal, float); self.clw = np.asarray(clw, float)
        self.tlw = np.asarray(tlw, float); self.tal = np.asarray(tal, float)
        self.LT = np.ascontiguousarray(LT, dtype=float); self.lwd = np.asarray(lwd, float); self.D = self.LT.shape[1]
        assert self.RES >= 16 and self.RES & (self.RES - 1) == 0 and self.G.max() <= self.RES
        tot = np.exp(self.lwd).sum() + np.exp(self.clw).sum() + np.exp(self.tlw[np.isfinite(self.tlw)]).sum()
        self.total_weight = float(tot)      # at most one

    def args(self):
        return (self.RES, self.G, self.GON, self.cg, self.cal, self.clw, self.tlw, self.tal, self.LT, self.lwd, self.D)


def implemented():
    """Implemented prior: grids 2..16 from n = 1, concentrations 0.5, 2, 8, 32, and the dictionary of fixed bets."""
    G = K.MS.copy(); cg, cal, clw = [], [], []
    for g in range(G.size):
        for al in K.AL:
            cg.append(g); cal.append(al); clw.append(K.LW_H)
    return Prior("implemented", 16, G, np.ones(G.size, np.int64), cg, cal, clw, np.full(G.size, -np.inf), np.ones(G.size), K.LT, K.LW_D)


def _f(i):
    return 1.0 / ((i + 1) * math.log(i + 2) ** 2)


def _S_upper(N=10**6):
    # sum_{i <= N} f(i) + int_N^inf dx/((x+1) log^2(x+1)) >= sum_i f(i)  (f decreasing, f(x) <= 1/((x+1) log^2(x+1)))
    i = np.arange(N + 1, dtype=float)
    return float(np.sum(1.0 / ((i + 1) * np.log(i + 2) ** 2)) + 1.0 / math.log(N + 1))


S_UP = _S_upper()
TAIL_LOW = 1.0 / math.log(I_MAX + 3)    # sum_{i > I} f(i) >= int_{I+1}^inf dx/((x+2) log^2(x+2)) = 1/log(I+3)


def covered_components(N, scale=1.0, g_offset=0):
    """(grids, GON, comp grid, comp alpha, comp log weight, tail log weight, tail alpha) of the covered prior truncated at mbar(N)."""
    mm = mbar(N); G = []; k = 1
    while 2 ** k <= mm:
        G.append(2 ** k); k += 1
    cg, cal, clw, tlw, tal = [], [], [], [], []
    for g, m in enumerate(G):
        kk = int(round(math.log2(m))); wm = scale / (kk * (kk + 1))
        cg.append(g + g_offset); cal.append(0.5); clw.append(math.log(wm * 0.5))
        for i in range(I_MAX + 1):
            cg.append(g + g_offset); cal.append(4.0 ** i); clw.append(math.log(wm * 0.5 * _f(i) / S_UP))
        tlw.append(math.log(wm * 0.5 * TAIL_LOW / S_UP)); tal.append(4.0 ** (I_MAX + 1))
    return G, [n_on(m) for m in G], cg, cal, clw, tlw, tal


def covered(N):
    G, GON, cg, cal, clw, tlw, tal = covered_components(N)
    return Prior("covered", max(16, max(G)), G, GON, cg, cal, clw, tlw, tal, np.zeros((256, 0)), np.zeros(0))


def hybrid(N):
    """1/2 implemented + 1/2 covered(N); grids 2..16 share counts."""
    G, GON, cg, cal, clw, tlw, tal = covered_components(N, scale=0.5)
    cg2, cal2, clw2 = list(cg), list(cal), list(clw)
    for g in range(4):                    # implemented histogram components on grids 2, 4, 8, 16 (indices 0..3 of G)
        for al in K.AL:
            cg2.append(g); cal2.append(al); clw2.append(K.LW_H + math.log(0.5))
    return Prior("hybrid", max(16, max(G)), G, GON, cg2, cal2, clw2, tlw, tal, K.LT, K.LW_D + math.log(0.5))


PRIORS = dict(implemented=lambda N: implemented(), covered=covered, hybrid=hybrid)


# ---------------------------------------------------------------- bets
@njit(cache=True)
def mixG(ld, lh, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D):
    m = -1e300
    for i in range(D):
        if ld[i] + lwd[i] > m: m = ld[i] + lwd[i]
    for k in range(cg.size):
        if GON[cg[k]] <= n and lh[k] + clw[k] > m: m = lh[k] + clw[k]
    for g in range(G.size):
        if GON[g] <= n and tlw[g] > -1e300:
            v = tlw[g] - n * (n - 1.0) / (2.0 * G[g] * tal[g])
            if v > m: m = v
    s = 0.
    for i in range(D):
        z = ld[i] + lwd[i] - m
        if z > -40: s += np.exp(z)
    for k in range(cg.size):
        if GON[cg[k]] <= n: s += np.exp(lh[k] + clw[k] - m)
    for g in range(G.size):
        if GON[g] <= n and tlw[g] > -1e300:
            s += np.exp(tlw[g] - n * (n - 1.0) / (2.0 * G[g] * tal[g]) - m)
    return m + np.log(s)


@njit(cache=True)
def add_cell(cu, cv, ld, lh, cnt, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D):
    """Add a point in cell (cu, cv) of the RES x RES grid."""
    f = RES // 16
    row = LT[(cu // f) * 16 + cv // f]
    for d in range(D): ld[d] += row[d]
    off = RES * RES
    for k in range(cg.size):
        g = cg[k]; m = G[g]; c = (cu * m // RES) * m + (cv * m // RES); vv = off + (cv * m // RES)
        lh[k] += np.log1p((m * cnt[g, c] - cnt[g, vv]) / (cnt[g, vv] + cal[k] * m))
    for g in range(G.size):
        m = G[g]; c = (cu * m // RES) * m + (cv * m // RES); vv = off + (cv * m // RES)
        cnt[g, c] += 1; cnt[g, vv] += 1


@njit(cache=True)
def move_cell(ld, lh, cnt, cu, c1, c2, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D):
    """Point with first cell cu moves from second cell c1 to c2."""
    f = RES // 16
    if c1 // f != c2 // f:
        r1 = LT[(cu // f) * 16 + c1 // f]; r2 = LT[(cu // f) * 16 + c2 // f]
        for d in range(D): ld[d] += r2[d] - r1[d]
    off = RES * RES
    for k in range(cg.size):
        g = cg[k]; m = G[g]; v1 = c1 * m // RES; v2 = c2 * m // RES
        if v1 != v2:
            b1 = (cu * m // RES) * m + v1; b2 = (cu * m // RES) * m + v2; al = cal[k]
            lh[k] += np.log1p((cnt[g, b2] - cnt[g, b1] + 1.0) / (cnt[g, b1] - 1.0 + al)) + np.log1p((cnt[g, off + v1] - 1.0 - cnt[g, off + v2]) / (cnt[g, off + v2] + al * m))
    for g in range(G.size):
        m = G[g]; v1 = c1 * m // RES; v2 = c2 * m // RES
        if v1 != v2:
            b1 = (cu * m // RES) * m + v1; b2 = (cu * m // RES) * m + v2
            cnt[g, b1] -= 1; cnt[g, b2] += 1; cnt[g, off + v1] -= 1; cnt[g, off + v2] += 1


@njit(cache=True)
def ucell(u, RES):
    return min(int(u * RES), RES - 1)


@njit(cache=True)
def stateG(a, xj, U, xk, eta, zeta, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D):
    ld = np.zeros(D); lh = np.zeros(cg.size); cnt = np.zeros((G.size, RES * RES + RES))
    for t in range(n):
        rt = xj[t] - a * xk[t]; r = 0
        for i in range(t):
            if below(xj[i] - a * xk[i], rt, eta[i], eta[t]): r += 1
        add_cell(ucell(U[t], RES), ucell((r + zeta[t]) / (t + 1), RES), ld, lh, cnt, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
    return ld, lh, cnt


@njit(cache=True)
def exact_infG(xj, U, xk, eta, zeta, n, exact, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D):
    """(inf over a of log E_n(a), a minimiser, 1 if the minimiser is a breakpoint); exact: slopes compared as integer fractions."""
    cap = 64; K_ = 0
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
            if dk > 0:
                r += 1; sg[q0] = -1; ph[q0] = 0 if eta[i] > eta[t] else 1
            else:
                sg[q0] = 1; ph[q0] = 0 if eta[i] < eta[t] else 1
            q0 += 1
        o = msort(sp[:q0], sq[:q0], ph[:q0])
        c = ucell((r + zeta[t]) / (t + 1), RES); cv0[t] = c
        for z in range(q0):
            qq = o[z]
            r += sg[qq]
            c2 = ucell((r + zeta[t]) / (t + 1), RES)
            if c2 != c:
                if K_ == cap:
                    cap *= 2
                    eP2 = np.empty(cap); eP2[:K_] = eP[:K_]; eP = eP2
                    eQ2 = np.empty(cap); eQ2[:K_] = eQ[:K_]; eQ = eQ2
                    e3 = np.empty(cap, np.int64); e3[:K_] = ePH[:K_]; ePH = e3
                    e4 = np.empty(cap, np.int64); e4[:K_] = eT[:K_]; eT = e4
                    e5 = np.empty(cap, np.int64); e5[:K_] = eC[:K_]; eC = e5
                eP[K_] = sp[qq]; eQ[K_] = sq[qq]; ePH[K_] = ph[qq]; eT[K_] = t; eC[K_] = c2; K_ += 1; c = c2
    ld = np.zeros(D); lh = np.zeros(cg.size); cnt = np.zeros((G.size, RES * RES + RES))
    for t in range(n): add_cell(ucell(U[t], RES), cv0[t], ld, lh, cnt, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
    best = mixG(ld, lh, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D); pt = 0
    if K_ == 0: return best, 0.0, 0
    P = eP[:K_]; Q = eQ[:K_]; PH = ePH[:K_]
    o = msort(P, Q, PH)
    abest = P[o[0]] / Q[o[0]] - 1.0
    cur = cv0.copy(); z = 0
    while z < K_:
        g0 = o[z]
        while z < K_ and P[o[z]] * Q[g0] == P[g0] * Q[o[z]] and PH[o[z]] == 0:
            e = o[z]; t = eT[e]; move_cell(ld, lh, cnt, ucell(U[t], RES), cur[t], eC[e], RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D); cur[t] = eC[e]; z += 1
        v = mixG(ld, lh, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
        if v < best: best = v; abest = P[g0] / Q[g0]; pt = 1
        while z < K_ and P[o[z]] * Q[g0] == P[g0] * Q[o[z]]:
            e = o[z]; t = eT[e]; move_cell(ld, lh, cnt, ucell(U[t], RES), cur[t], eC[e], RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D); cur[t] = eC[e]; z += 1
        v = mixG(ld, lh, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
        if v < best:
            best = v; pt = 0
            a0 = P[g0] / Q[g0]
            abest = .5 * (a0 + P[o[z]] / Q[o[z]]) if z < K_ else a0 + 1.0
    return best, abest, pt


@njit(cache=True)
def certifyG(xj, xk, rk, xi, eta, zeta, sc, thr, nmin, exact, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D):
    """First n >= nmin with exact inf >= thr, else -1; and the number of exact searches."""
    N = xj.size; U = seq_u(rk, xi); NC = cg.size; W = RES * RES + RES
    cap = 400; ca = np.empty(cap); LD = np.zeros((cap, D)); LH = np.zeros((cap, NC)); CN = np.zeros((cap, G.size, W)); nc = 0
    for gq in (0., .1, .25, .4, .55, .7, .85, 1., 1.2, -.1, -.25, -.5, -.75, -1.):
        ld, lh, cn = stateG(gq * sc, xj, U, xk, eta, zeta, nmin - 1, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
        ca[nc] = gq * sc; LD[nc] = ld; LH[nc] = lh; CN[nc] = cn; nc += 1
    nex = 0; last = 0
    for n in range(nmin, N + 1):
        t = n - 1; cu = ucell(U[t], RES)
        for c in range(nc):
            rt = xj[t] - ca[c] * xk[t]; r = 0
            for i in range(t):
                if below(xj[i] - ca[c] * xk[i], rt, eta[i], eta[t]): r += 1
            add_cell(cu, ucell((r + zeta[t]) / (t + 1), RES), LD[c], LH[c], CN[c], RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
        ok = True
        if mixG(LD[last], LH[last], n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D) < thr: ok = False
        else:
            for c in range(nc):
                if mixG(LD[c], LH[c], n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D) < thr: ok = False; last = c; break
        if ok:
            nex += 1
            v, a, p = exact_infG(xj, U, xk, eta, zeta, n, exact, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
            if v >= thr: return n, nex
            if nc == cap: nc -= 1
            ld, lh, cn = stateG(a, xj, U, xk, eta, zeta, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
            ca[nc] = a; LD[nc] = ld; LH[nc] = lh; CN[nc] = cn; last = nc; nc += 1
    return -1, nex


# ---------------------------------------------------------------- user level
def prep(xj, xk, seed):
    xj, ij = to_int(xj); xk, ik = to_int(xk); exact = bool(ij and ik)
    if not exact:
        xj, xk = np.asarray(xj, float), np.asarray(xk, float)
    n = xj.size; g = np.random.default_rng(seed)
    lab, xi, ze, eta = g.uniform(size=(4, n))
    rk = np.empty(n, np.int64); rk[np.lexsort((lab, xk))] = np.arange(n)
    sj = np.median(np.abs(xj - np.median(xj))) or xj.std() or 1.; sk = np.median(np.abs(xk - np.median(xk))) or xk.std() or 1.
    return xj, xk, rk, xi, ze, eta, exact, sj / sk


def one(xj, xk, seed, prior, alpha=0.05, nmin=10, final=False):
    """Test of R_k (claim 'j causes k'): (first certified n or -1, exact searches, lattice data, final log inf or nan)."""
    xj, xk, rk, xi, ze, eta, exact, sc = prep(xj, xk, seed)
    t, nex = certifyG(xj, xk, rk, xi, eta, ze, sc, math.log(1 / alpha), nmin, exact, *prior.args())
    v = math.nan
    if final:
        v = exact_infG(xj, seq_u(rk, xi), xk, eta, ze, xj.size, exact, *prior.args())[0]
    return int(t), int(nex), exact, v


def both(xc, xe, seed, prior, alpha=0.05, split=True, dequantise="none", nmin=10):
    """Both directions (each at alpha/2 if split); outcome AGREE, DISAGREE, BOTH or UNDECIDED."""
    a = alpha / 2 if split else alpha
    xc, xe = np.asarray(xc, float), np.asarray(xe, float)
    seed = list(np.atleast_1d(seed))
    g = np.random.default_rng(seed + [99])
    if dequantise == "both":
        xc = xc + unit(xc) * g.uniform(-.5, .5, xc.size); xe = xe + unit(xe) * g.uniform(-.5, .5, xe.size)
        f = one(xc, xe, seed + [0], prior, a, nmin); r = one(xe, xc, seed + [1], prior, a, nmin)
    elif dequantise == "null-response":
        f = one(xc + unit(xc) * g.uniform(-.5, .5, xc.size), xe, seed + [0], prior, a, nmin)
        r = one(xe + unit(xe) * g.uniform(-.5, .5, xe.size), xc, seed + [1], prior, a, nmin)
    elif dequantise == "none":
        f = one(xc, xe, seed + [0], prior, a, nmin); r = one(xe, xc, seed + [1], prior, a, nmin)
    else:
        raise ValueError(dequantise)
    out = {(1, 0): "AGREE", (0, 1): "DISAGREE", (1, 1): "BOTH", (0, 0): "UNDECIDED"}[(int(f[0] > 0), int(r[0] > 0))]
    return dict(out=out, t_ce=f[0], t_ec=r[0], exact=f[2] and r[2], searches=f[1] + r[1])
