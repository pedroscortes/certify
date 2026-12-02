"""Variance ratio: Theorem A report, Theorem E test (null {A <= 1 or no edge}) and the studentised robust bound of Theorem C.

Notation (pair j, k). A = Var(X_k) / Var(X_j | X_k), B the same with j, k exchanged. A_hat = T_n / V_n with T_n the sum of
squares of X_k and V_n the residual sum of squares of X_j on X_k. "df" is the number of degrees of freedom of T_n: n with a
known zero mean, n - 1 with centring (every formula then has n replaced by n - 1).

Boundary c_n(alpha): log-Cauchy mixture over h > 0 (2401 atoms on log h in [-40, 8]) of the likelihood ratio
LR_n(h; x) = exp{-h/4 - (n - 1/2) log(cosh(h/2) - tanh(x/2) sinh(h/2))}; log c_n is the x where the mixture reaches 1/alpha.
Tables: exact for df <= DENSE, then exact at geometric knots (ratio 1.01) and the value of the knot BELOW n is used (c_n is
nonincreasing in n, checked on every knot and in the tests), so the table can only be conservative.

Gate (Theorem A, as stated in the note): regressor X_j. With T = sum of squares of X_j, R^2 the squared correlation,
phi = T_{m0} / df(m0), log N_n = (1/2) log(phi / (phi + T)) - (df / 2) log(1 - R^2 T / (phi + T)), open from the first n with
N_n >= 1/alpha. GATE_K is a variant (regressor X_k, phi from X_k): valid as well,
but not the gate of the note.
"""
import math
import os
import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.stats import norm

INF = math.inf
TABLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")
_U = np.arange(-40.0, 8.0001, 0.02)
_W = 1.0 / (1.0 + _U * _U)
LOGW = np.log(_W / _W.sum())
HGRID = np.exp(_U)
DENSE = 2000
KNOT_RATIO = 1.01
GATE_J, GATE_K = 0, 1
M0 = 5


# ---------------------------------------------------------------- boundary c_n(alpha)
@njit(cache=True)
def log_mix(x, df, H, LW):
    """log of the log-Cauchy mixture of LR_df(h; x) over h > 0."""
    N = df - 0.5
    lx = max(x, 0.0) + math.log1p(math.exp(-abs(x)))
    m = -1e300
    a = np.empty(H.size)
    for i in range(H.size):
        y = x - H[i]
        ly = max(y, 0.0) + math.log1p(math.exp(-abs(y)))
        a[i] = LW[i] - 0.5 * df * H[i] - N * (ly - lx)
        if a[i] > m:
            m = a[i]
    s = 0.0
    for i in range(H.size):
        s += math.exp(a[i] - m)
    return m + math.log(s)


@njit(cache=True)
def logc_exact(df, L, H, LW):
    """Smallest x (upper end of a bisection to 1e-12) with log_mix(x, df) >= L; inf if none below 600 or df < 2."""
    if df < 2 or log_mix(600.0, df, H, LW) < L:
        return INF
    lo, hi = 0.0, 600.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if log_mix(mid, df, H, LW) >= L:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return hi


class CTable:
    """log c_df(alpha) for df = 0 .. nmax: dense array up to DENSE, knots beyond (value of the largest knot <= df)."""

    def __init__(self, alpha, nmax=30_000_000):
        self.alpha, self.nmax = alpha, int(nmax)
        f = os.path.join(TABLE_DIR, f"logc_{alpha:.6g}_{self.nmax}.npz")
        if os.path.exists(f):
            z = np.load(f)
            self.dense, self.kn, self.kv = z["dense"], z["kn"], z["kv"]
        else:
            L = math.log(1 / alpha)
            self.dense = np.full(DENSE + 1, INF)
            for n in range(2, DENSE + 1):
                self.dense[n] = logc_exact(n, L, HGRID, LOGW)
            kn = [DENSE]
            while kn[-1] < self.nmax:
                kn.append(max(kn[-1] + 1, int(math.floor(kn[-1] * KNOT_RATIO))))
            self.kn = np.array(kn, dtype=np.int64)
            self.kv = np.array([logc_exact(int(n), L, HGRID, LOGW) for n in self.kn])
            os.makedirs(TABLE_DIR, exist_ok=True)
            np.savez(f, dense=self.dense, kn=self.kn, kv=self.kv)
        fin = self.dense[np.isfinite(self.dense)]
        if not (np.all(np.diff(fin) <= 1e-12) and np.all(np.diff(self.kv) <= 1e-12) and self.kv[0] <= self.dense[-1] + 1e-12):
            raise RuntimeError("log c_n is not nonincreasing on the table: the step rule would not be conservative")

    def __call__(self, df):
        return lookup(df, self.dense, self.kn, self.kv)

    @property
    def arrays(self):
        return self.dense, self.kn, self.kv


@njit(cache=True)
def lookup(df, dense, kn, kv):
    if df < 2:
        return INF
    if df < dense.size:
        return dense[df]
    i = np.searchsorted(kn, df, side="right") - 1
    return kv[i]


# ---------------------------------------------------------------- Theorem E (closed-form test of {A <= 1} or no edge)
@njit(cache=True)
def h_of_a(a):
    """log A at the equal-variance forward model whose reversed slope is a: 2 log(1 + b(a)^2), b(a) = 2|a| / (1 + sqrt(1 - 4a^2))."""
    a = abs(a)
    if a >= 0.5:
        return 2 * math.log(2.0)
    if a < 1e-300:
        return 0.0
    b = 2 * a / (1 + math.sqrt(1 - 4 * a * a))
    return 2 * math.log1p(b * b)


@njit(cache=True)
def llr(h, x, df):
    """log LR_df(h; x)."""
    return -h / 4 - (df - 0.5) * math.log(math.cosh(h / 2) - math.tanh(x / 2) * math.sinh(h / 2))


@njit(cache=True)
def slope_halfwidth(df, T, V, phi, log_eta_alpha):
    """Half-width of the slope set I_n = {a : N_n(a) < 1/(eta alpha)} around the least-squares slope; inf if I_n is the line."""
    psi = phi / (phi + T)
    lam = math.exp((2.0 / df) * log_eta_alpha + math.log(psi) / df)
    if not lam > psi:
        return INF
    u = (1 - lam) / (lam - psi)
    return math.sqrt(u * V / T)


@njit(cache=True)
def thmE_step(df, T, V, ah, phi, lc_branch1, log_eta_alpha, L2):
    """One look of the Theorem E test for the claim 'j -> k' (T: sum of squares of X_k, V: residual sum of squares of X_j on
    X_k, ah: slope of X_j on X_k). Returns (branch 1 fires, branch 2 fires)."""
    if not (T > 0 and V > 0):
        return False, False
    x = math.log(T / V)
    b1 = x >= lc_branch1
    b2 = False
    if x > 0:
        hw = slope_halfwidth(df, T, V, phi, log_eta_alpha)
        if hw < INF:
            lo, hi = ah - hw, ah + hw
            if lo > 0 or hi < 0:
                A = min(abs(lo), abs(hi))
                B = max(abs(lo), abs(hi))
                if min(llr(h_of_a(A), x, df), llr(h_of_a(B), x, df)) >= L2:
                    b2 = True
    return b1, b2


@njit(cache=True)
def gate_logN(df, Treg, R2, phi):
    """log N_n of the independence gate (Lai's t martingale); Treg = sum of squares of the regressor."""
    if not (phi > 0 and Treg > 0):
        return -INF
    z = 1 - R2 * Treg / (phi + Treg)
    if not z > 0:
        return INF
    return 0.5 * math.log(phi / (phi + Treg)) - 0.5 * df * math.log(z)


@njit(cache=True)
def _stats(Sjj, Sjk, Skk):
    """(V_jk, V_kj, R2): residual sums of squares of X_j on X_k and of X_k on X_j, squared correlation."""
    return Sjj - Sjk * Sjk / Skk, Skk - Sjk * Sjk / Sjj, Sjk * Sjk / (Sjj * Skk)


@njit(cache=True)
def run_E_path(rng, l11, l21, l22, nmax, centre, gate_mode, m0, d1, k1, v1, alpha, eta, etap, stop_mode):
    """One path of X = L z, L = [[l11, 0], [l21, l22]], order (j, k). Both claims and the gate are monitored at every n.
    (d1, k1, v1): table of log c(eta' alpha). stop_mode 0: stop when the claim j -> k is certified with the gate;
    1: run to nmax. Returns int64[7]: tau_jk, tau_kj (ungated), gate time, branch of the first jk stop (1 or 2),
    gated jk, gated kj, number of steps."""
    out = np.zeros(7, dtype=np.int64)
    lea = math.log(eta * alpha)
    L2 = math.log(1 / ((1 - eta - etap) * alpha))
    Lg = math.log(1 / alpha)
    mj = mk = 0.0
    Sjj = Sjk = Skk = 0.0
    phij = phik = 0.0
    n_used = 0
    for n in range(1, nmax + 1):
        z1 = rng.standard_normal()
        z2 = rng.standard_normal()
        xj = l11 * z1
        xk = l21 * z1 + l22 * z2
        if centre:
            dj = xj - mj
            dk = xk - mk
            mj += dj / n
            mk += dk / n
            Sjj += dj * (xj - mj)
            Skk += dk * (xk - mk)
            Sjk += dj * (xk - mk)
            df = n - 1
        else:
            Sjj += xj * xj
            Skk += xk * xk
            Sjk += xj * xk
            df = n
        n_used = n
        if n < m0:
            continue
        if n == m0:
            phij = Sjj / df
            phik = Skk / df
        Vjk, Vkj, R2 = _stats(Sjj, Sjk, Skk)
        if out[2] == 0:
            if gate_mode == GATE_J:
                lg = gate_logN(df, Sjj, R2, phij)
            else:
                lg = gate_logN(df, Skk, R2, phik)
            if lg >= Lg:
                out[2] = n
        lc = lookup(df, d1, k1, v1)
        if out[0] == 0:
            b1, b2 = thmE_step(df, Skk, Vjk, Sjk / Skk, phik, lc, lea, L2)
            if b1 or b2:
                out[0] = n
                out[3] = 1 if b1 else 2
        if out[1] == 0:
            b1, b2 = thmE_step(df, Sjj, Vkj, Sjk / Sjj, phij, lc, lea, L2)
            if b1 or b2:
                out[1] = n
        if out[2] > 0:
            if out[0] > 0 and out[4] == 0:
                out[4] = n
            if out[1] > 0 and out[5] == 0:
                out[5] = n
        if stop_mode == 0 and out[4] > 0:
            break
    out[6] = n_used
    return out


@njit(cache=True)
def run_E_paths(rng, R, l11, l21, l22, nmax, centre, gate_mode, m0, d1, k1, v1, alpha, eta, etap, stop_mode):
    o = np.zeros((R, 7), dtype=np.int64)
    for r in range(R):
        o[r] = run_E_path(rng, l11, l21, l22, nmax, centre, gate_mode, m0, d1, k1, v1, alpha, eta, etap, stop_mode)
    return o


@njit(cache=True)
def monitor_E_arrays(xj, xk, centre, gate_mode, m0, d1, k1, v1, alpha, eta, etap):
    """Theorem E on a data path (both claims, gate, every n). Returns int64[4]: tau_jk, tau_kj (ungated), gate time,
    branch of the jk stop. Gated times are max(tau, gate time)."""
    out = np.zeros(4, dtype=np.int64)
    lea = math.log(eta * alpha)
    L2 = math.log(1 / ((1 - eta - etap) * alpha))
    Lg = math.log(1 / alpha)
    mj = mk = 0.0
    Sjj = Sjk = Skk = 0.0
    phij = phik = 0.0
    for t in range(xj.size):
        n = t + 1
        if centre:
            dj = xj[t] - mj
            dk = xk[t] - mk
            mj += dj / n
            mk += dk / n
            Sjj += dj * (xj[t] - mj)
            Skk += dk * (xk[t] - mk)
            Sjk += dj * (xk[t] - mk)
            df = n - 1
        else:
            Sjj += xj[t] * xj[t]
            Skk += xk[t] * xk[t]
            Sjk += xj[t] * xk[t]
            df = n
        if n < m0:
            continue
        if n == m0:
            phij = Sjj / df
            phik = Skk / df
        Vjk, Vkj, R2 = _stats(Sjj, Sjk, Skk)
        if out[2] == 0:
            lg = gate_logN(df, Sjj, R2, phij) if gate_mode == GATE_J else gate_logN(df, Skk, R2, phik)
            if lg >= Lg:
                out[2] = n
        lc = lookup(df, d1, k1, v1)
        if out[0] == 0:
            b1, b2 = thmE_step(df, Skk, Vjk, Sjk / Skk, phik, lc, lea, L2)
            if b1 or b2:
                out[0] = n
                out[3] = 1 if b1 else 2
        if out[1] == 0:
            b1, b2 = thmE_step(df, Sjj, Vkj, Sjk / Sjj, phij, lc, lea, L2)
            if b1 or b2:
                out[1] = n
    return out


def theorem_E(xj, xk, alpha=0.05, eta=0.1, etap=0.2, centre=True, gate="theoremA"):
    """Theorem E test on data (order j, k), both directions, one common gate. Returns the claim and the times."""
    tab = CTable(etap * alpha)
    o = monitor_E_arrays(np.asarray(xj, float), np.asarray(xk, float), centre, GATE_J if gate == "theoremA" else GATE_K, M0,
                         *tab.arrays, alpha, eta, etap)
    g = int(o[2])
    tjk = max(int(o[0]), g) if (o[0] and g) else 0
    tkj = max(int(o[1]), g) if (o[1] and g) else 0
    claim = {(False, False): "undecided", (True, False): "j->k", (False, True): "k->j", (True, True): "both (class rejected)"}[(tjk > 0, tkj > 0)]
    return dict(claim=claim, tau_jk=tjk, tau_kj=tkj, gate=g, tau_jk_ungated=int(o[0]), tau_kj_ungated=int(o[1]))


@njit(cache=True)
def legacy_run_E(seed, R, N, c01, a0, q, om, m0, LB, eta_al, al, gate_mode):
    """Cross-check kernel: the loop, draw order and output columns of an independent reference implementation (legacy np.random
    stream, known mean, claim j -> k only), but every decision goes through thmE_step and gate_logN of this module.
    gate_mode GATE_K (1) is the variant gate, GATE_J (0) is the gate of Theorem A; 2 computes both and stops
    when the test and both gates have fired (paired comparison on the same paths).
    Columns: tau, branch (1, 2), gated tau, tau of branch 1 alone, gate time, tau of branch 2 alone, Theorem A gate time
    (mode 2 only; columns 2 and 4 then refer to GATE_K)."""
    np.random.seed(seed)
    out = np.zeros((R, 7))
    lg_thr = math.log(1 / al)
    lea = math.log(eta_al)
    for rep in range(R):
        Sj = Sk = Sjk = 0.0
        phik = phij = 0.0
        t = tb = tg = t1 = ga = t2 = gj = 0
        for n in range(1, N + 1):
            xk = math.sqrt(q) * np.random.normal()
            xj = a0 * xk + math.sqrt(om) * np.random.normal()
            Sj += xj * xj
            Sk += xk * xk
            Sjk += xj * xk
            if n < m0:
                continue
            if n == m0:
                phik = Sk / m0
                phij = Sj / m0
            ah = Sjk / Sk
            Vv = Sj - Sjk * ah
            R2 = Sjk * Sjk / (Sj * Sk)
            if ga == 0:
                lg = gate_logN(n, Sj, R2, phij) if gate_mode == GATE_J else gate_logN(n, Sk, R2, phik)
                if lg >= lg_thr:
                    ga = n
            if gate_mode == 2 and gj == 0:
                if gate_logN(n, Sj, R2, phij) >= lg_thr:
                    gj = n
            b1, b2 = thmE_step(n, Sk, Vv, ah, phik, c01[n], lea, LB)
            if b1 and t1 == 0:
                t1 = n
            if b2 and t2 == 0:
                t2 = n
            if t == 0 and (b1 or b2):
                t = n
                tb = 1 if b1 else 2
            if tg == 0 and t > 0 and ga > 0:
                tg = n
            if t > 0 and tg > 0 and (gate_mode != 2 or gj > 0):
                break
        out[rep, 0] = t; out[rep, 1] = tb; out[rep, 2] = tg; out[rep, 3] = t1; out[rep, 4] = ga; out[rep, 5] = t2; out[rep, 6] = gj
    return out


def K_E(b):
    """log cosh(h0 / 2), h0 = 2 log(1 + b^2): the separation of Theorem E at an equal-variance forward truth."""
    return math.log(math.cosh(math.log1p(b * b)))


# ---------------------------------------------------------------- Theorem A report (Gaussian)
@njit(cache=True)
def report_path(xj, xk, rs, centre, m0, dA, kA, vA, dD, kD, vD, log_alpha_gate, checkpoints, states, ever, bounds, first):
    """Theorem A on one data path, every n. Direction claims use c_n(alpha) (table dA, kA, vA), displayed bounds c_n(alpha/4)
    (table dD, kD, vD). For each r in rs (r >= 1):
      states[c, i] at checkpoint c: 0 both fit, 1 only forward (j -> k) fits, 2 only reversed fits, 3 neither fits,
                                    4 forward only but gate closed, 5 reversed only but gate closed (reported 'undecided');
      ever[i, :] = (claim j->k ever (gated), claim k->j ever (gated), j->k ever without gate, k->j ever without gate,
                    reversed class excluded ever, forward class excluded ever).
    bounds[c, :] = displayed lower bounds of (A, 1/A, B, 1/B) at checkpoint c (running maxima, c_n(alpha/4));
    first[0] = gate opening time."""
    mj = mk = 0.0
    Sjj = Sjk = Skk = 0.0
    lrR = lrF = -INF        # log rho_R, log rho_F (direction, c(alpha))
    dmax = np.full(4, -INF)  # log displayed bounds
    phij = 0.0
    gate = False
    c = 0
    for t in range(xj.size):
        n = t + 1
        if centre:
            dj = xj[t] - mj
            dk = xk[t] - mk
            mj += dj / n
            mk += dk / n
            Sjj += dj * (xj[t] - mj)
            Skk += dk * (xk[t] - mk)
            Sjk += dj * (xk[t] - mk)
            df = n - 1
        else:
            Sjj += xj[t] * xj[t]
            Skk += xk[t] * xk[t]
            Sjk += xj[t] * xk[t]
            df = n
        if n == m0:
            phij = Sjj / df
        if n >= m0:
            D = Sjj * Skk - Sjk * Sjk
            if D > 0:
                lA = math.log(Skk * Skk / D)
                lB = math.log(Sjj * Sjj / D)
                la = lookup(df, dA, kA, vA)
                ld = lookup(df, dD, kD, vD)
                lrR = max(lrR, abs(lA) - la)
                lrF = max(lrF, abs(lB) - la)
                dmax[0] = max(dmax[0], lA - ld)
                dmax[1] = max(dmax[1], -lA - ld)
                dmax[2] = max(dmax[2], lB - ld)
                dmax[3] = max(dmax[3], -lB - ld)
                if not gate:
                    R2 = Sjk * Sjk / (Sjj * Skk)
                    if gate_logN(df, Sjj, R2, phij) >= log_alpha_gate:
                        gate = True
                        first[0] = n
        for i in range(rs.size):
            lr = math.log(rs[i])
            er = lr < lrR
            ef = lr < lrF
            if er:
                ever[i, 4] = 1
            if ef:
                ever[i, 5] = 1
            if er and not ef:
                ever[i, 2] = 1
                if gate:
                    ever[i, 0] = 1
            if ef and not er:
                ever[i, 3] = 1
                if gate:
                    ever[i, 1] = 1
        if c < checkpoints.size and n == checkpoints[c]:
            for i in range(rs.size):
                lr = math.log(rs[i])
                er = lr < lrR
                ef = lr < lrF
                s = 0
                if er and ef:
                    s = 3
                elif er:
                    s = 1 if gate else 4
                elif ef:
                    s = 2 if gate else 5
                states[c, i] = s
            for k in range(4):
                bounds[c, k] = math.exp(dmax[k])
            c += 1


def report(xj, xk, rs=(1.0, 1.1, 1.25, 1.5, 2.0, 2.5), alpha=0.05, centre=True, checkpoints=None, m0=M0, nmax_table=None):
    """Theorem A report for one data set observed in the given order. Returns a dict with the gate time, the four displayed
    bounds and, for each r, the output at the last checkpoint (default: the last n) and whether a direction was ever claimed."""
    xj, xk = np.asarray(xj, float), np.asarray(xk, float)
    n = xj.size
    nt = nmax_table or max(30_000_000, n)
    ta, td = CTable(alpha, nt), CTable(alpha / 4, nt)
    cps = np.array(sorted(set(checkpoints or [n])), dtype=np.int64)
    rs = np.asarray(rs, float)
    st = np.zeros((cps.size, rs.size), dtype=np.int64)
    ev = np.zeros((rs.size, 6), dtype=np.int64)
    bd = np.zeros((cps.size, 4))
    fi = np.zeros(1, dtype=np.int64)
    report_path(xj, xk, rs, centre, m0, *ta.arrays, *td.arrays, math.log(1 / alpha), cps, st, ev, bd, fi)
    lab = {0: "both fit", 1: "j->k", 2: "k->j", 3: "neither fits", 4: "undecided (only forward fits, gate closed)",
           5: "undecided (only reversed fits, gate closed)"}
    return dict(n=n, gate_time=int(fi[0]), checkpoints=cps.tolist(),
                bounds={"A": bd[:, 0].tolist(), "1/A": bd[:, 1].tolist(), "B": bd[:, 2].tolist(), "1/B": bd[:, 3].tolist()},
                output={float(r): [lab[int(s)] for s in st[:, i]] for i, r in enumerate(rs)},
                ever={float(r): dict(jk=int(ev[i, 0]), kj=int(ev[i, 1]), jk_nogate=int(ev[i, 2]), kj_nogate=int(ev[i, 3]),
                                     rev_excluded=int(ev[i, 4]), fwd_excluded=int(ev[i, 5])) for i, r in enumerate(rs)})


# ---------------------------------------------------------------- Theorem C: studentised delayed-start bound, corrected default
def Psi1(a):
    P, p = norm.cdf(a), norm.pdf(a)
    return 1 - P + p * (a + p / P)


def a_of(alpha):
    """a_alpha > 0 with Psi1(a) = alpha (a_0.05 = 2.503, a_0.025 = 2.797)."""
    return brentq(lambda a: Psi1(a) - alpha, 0.0, 12.0)


YSTEP = 1e-3


def y_table(alpha, lmax=25.0):
    """y(s) on log s = 0, YSTEP, ..., lmax: solves y^2/2 + log Phi(y) = g(a) + log(s)/2 (Newton)."""
    a = a_of(alpha)
    g = lambda y: y * y / 2 + norm.logcdf(y)
    ls = np.arange(0.0, lmax + YSTEP, YSTEP)
    t = g(a) + 0.5 * ls
    y = np.sqrt(np.maximum(2 * t, a * a))
    for _ in range(60):
        y = y - (g(y) - t) / (y + np.exp(norm.logpdf(y) - norm.logcdf(y)))
    return y


@njit(cache=True)
def y_at(s, ytab):
    """y(s), s >= 1, from the table, value at the grid point to the RIGHT (y is increasing: conservative)."""
    l = math.log(s) / YSTEP
    j = int(math.ceil(l - 1e-12))
    if j >= ytab.size:
        j = ytab.size - 1
    return ytab[j]


@njit(cache=True)
def _poly_mul(a, da, b, db, out):
    """Bivariate polynomials as (9, 9) arrays of coefficients c[p, q] of x^p y^q; a of total degree da, b of degree db."""
    out[:] = 0.0
    for p in range(da + 1):
        for q in range(da + 1 - p):
            ca = a[p, q]
            if ca == 0.0:
                continue
            for r in range(db + 1):
                for s in range(db + 1 - r):
                    out[p + r, q + s] += ca * b[r, s]


@njit(cache=True)
def stud_bounds(n, P):
    """From power sums P[p, q] = sum x_k^p x_j^q (p + q <= 8) of n points (after any common shift): returns
    (theta_A, theta_B, sigma_A, gamma_A, kappa_A, sigma_B, gamma_B, kappa_B), theta = log A_hat, log B_hat (centred), and
    standard deviation, skewness, kurtosis of phi_t = Zk_t^2 - Ze_t^2 (estimated centre and slope; mean exactly 0) for A and
    of the analogue with j, k exchanged for B."""
    m10 = P[1, 0] / n
    m01 = P[0, 1] / n
    Txx = P[2, 0] - n * m10 * m10
    Tyy = P[0, 2] - n * m01 * m01
    Txy = P[1, 1] - n * m10 * m01
    res = np.empty(8)
    for which in range(2):
        if which == 0:
            # A: cause candidate of the reversed model is X_k = x; residual of X_j = y on x
            Tc, Te0, Tce, mc, me = Txx, Tyy, Txy, m10, m01
        else:
            Tc, Te0, Tce, mc, me = Tyy, Txx, Txy, m01, m10
        be = Tce / Tc
        V = Te0 - be * Tce
        theta = math.log(Tc / V)
        q = Tc / n
        w = V / n
        g = me - be * mc
        # phi(x, y) as a polynomial in (x, y): (c - mc)^2 / q - (e - be c - g)^2 / w, with (c, e) = (x, y) or (y, x)
        ph = np.zeros((9, 9))
        cc = np.zeros(6)   # coefficients on 1, c, e, c^2, ce, e^2
        cc[0] = mc * mc / q - g * g / w
        cc[1] = -2 * mc / q - 2 * be * g / w
        cc[2] = 2 * g / w
        cc[3] = 1 / q - be * be / w
        cc[4] = 2 * be / w
        cc[5] = -1 / w
        if which == 0:   # c = x (power p), e = y (power q)
            ph[0, 0] = cc[0]; ph[1, 0] = cc[1]; ph[0, 1] = cc[2]; ph[2, 0] = cc[3]; ph[1, 1] = cc[4]; ph[0, 2] = cc[5]
        else:            # c = y, e = x
            ph[0, 0] = cc[0]; ph[0, 1] = cc[1]; ph[1, 0] = cc[2]; ph[0, 2] = cc[3]; ph[1, 1] = cc[4]; ph[2, 0] = cc[5]
        p2 = np.zeros((9, 9))
        p3 = np.zeros((9, 9))
        p4 = np.zeros((9, 9))
        _poly_mul(ph, 2, ph, 2, p2)
        _poly_mul(p2, 4, ph, 2, p3)
        _poly_mul(p2, 4, p2, 4, p4)
        s2 = s3 = s4 = 0.0
        for a in range(9):
            for b in range(9 - a):
                s2 += p2[a, b] * P[a, b]
                s3 += p3[a, b] * P[a, b]
                s4 += p4[a, b] * P[a, b]
        s2 /= n
        s3 /= n
        s4 /= n
        sd = math.sqrt(max(s2, 1e-300))
        res[which] = theta
        res[2 + 3 * which] = sd
        res[3 + 3 * which] = s3 / (sd * sd * sd)
        res[4 + 3 * which] = s4 / (s2 * s2)
    return res


@njit(cache=True)
def corrected_threshold(y, n, gam_minus, kappa, lam):
    """{1 + lam sqrt((kappa - 1)/n)}^(1/2) {y + lam gamma^- (2 y^2 + 1) / (6 sqrt n)} (R1: lam = 1, R3: lam = 2, plain: 0)."""
    return math.sqrt(1 + lam * math.sqrt(max(kappa - 1, 0.0) / n)) * (y + lam * gam_minus * (2 * y * y + 1) / (6 * math.sqrt(n)))


@njit(cache=True)
def robust_path(xj, xk, start, lam, ytab, nmin_moments, out):
    """Running studentised lower bounds (corrected default) for log A, log(1/A), log B, log(1/B) at every n >= start.
    out[t, :] = running maxima of the four log bounds at n = t + 1 (-inf before the start). The data are shifted by the first
    observation (exact location invariance; better conditioning of the power sums)."""
    P = np.zeros((9, 9))
    x0, y0 = xk[0], xj[0]
    cur = np.full(4, -INF)
    for t in range(xj.size):
        n = t + 1
        x = xk[t] - x0
        y = xj[t] - y0
        xp = 1.0
        for p in range(9):
            yq = 1.0
            for q in range(9 - p):
                P[p, q] += xp * yq
                yq *= y
            xp *= x
        if n >= max(start, nmin_moments):
            r = stud_bounds(n, P)
            yv = y_at(n / start, ytab)
            rt = math.sqrt(n)
            for w in range(2):
                th, sd, gm, kp = r[w], r[2 + 3 * w], r[3 + 3 * w], r[4 + 3 * w]
                # lower bound on log A (influence +phi): skewness correction uses gamma^- = max(0, -gamma)
                lo = th - sd * corrected_threshold(yv, n, max(0.0, -gm), kp, lam) / rt
                # lower bound on -log A (influence -phi): gamma^- of -phi = max(0, gamma)
                lo2 = -th - sd * corrected_threshold(yv, n, max(0.0, gm), kp, lam) / rt
                cur[2 * w] = max(cur[2 * w], lo)
                cur[2 * w + 1] = max(cur[2 * w + 1], lo2)
        for k in range(4):
            out[t, k] = cur[k]


DEFAULTS = {"R1": (1.0, 500), "R3": (2.0, 200)}


def robust_report(xj, xk, rule="R1", alpha=0.05, rs=(1.0, 1.1, 1.25, 1.5, 2.0)):
    """Asymptotic (Theorem C) version of the report with the corrected default: R1 with start 500 or R3 with start 200.
    Bounds of (A, 1/A, B, 1/B), each at one-sided level alpha/4 when displayed. Which linear models fit at each r is
    reported; NO direction is claimed, because no gate valid for non-Gaussian data is specified."""
    lam, start = DEFAULTS[rule]
    xj, xk = np.asarray(xj, float), np.asarray(xk, float)
    if xj.size < start:
        raise ValueError(f"{rule} needs at least {start} observations")
    out = np.empty((xj.size, 4))
    robust_path(xj, xk, start, lam, y_table(alpha / 4), 20, out)
    lb = np.exp(out[-1])
    o = {}
    for r in rs:
        rev_ex = r < max(lb[0], lb[1])
        fwd_ex = r < max(lb[2], lb[3])
        o[float(r)] = {(False, False): "both fit", (True, False): "only forward fits", (False, True): "only reversed fits",
                       (True, True): "neither fits"}[(rev_ex, fwd_ex)]
    return dict(rule=rule, start=start, n=xj.size, bounds=dict(A=lb[0], inv_A=lb[1], B=lb[2], inv_B=lb[3]), output=o,
                direction="not claimed (no gate for non-Gaussian data); statement is asymptotic")


@njit(cache=True)
def robust_level_paths(rng_seed_kind, R, N, law_k, law_e, start, lam, ytab, out_cross, dep):
    """Level of the corrected rule at A = 1: X_k = Z_k, X_j = Z_e (uncorrelated, unit variance), claim 'A > 1' at every
    n >= start up to N. out_cross[r] = first crossing time (0 = none). dep: 0 independent, 1 elliptical t8 (common radius),
    2 error heteroscedastic in Z_k (sd proportional to sqrt(0.5 + 0.5 Z_k^2))."""
    np.random.seed(rng_seed_kind)
    P = np.zeros((9, 9))
    for r in range(R):
        P[:] = 0.0
        cur = -INF
        out_cross[r] = 0
        x0 = y0 = 0.0
        for t in range(N):
            n = t + 1
            zk = draw_law(law_k)
            ze = draw_law(law_e)
            if dep == 1:
                s = 1.0 / math.sqrt(np.random.chisquare(8.0) / 6.0)
                zk = s * np.random.normal()
                ze = s * np.random.normal()
            elif dep == 2:
                ze = np.random.normal() * math.sqrt(0.5 + 0.5 * zk * zk)
            if t == 0:
                x0, y0 = zk, ze
            x = zk - x0
            y = ze - y0
            xp = 1.0
            for p in range(9):
                yq = 1.0
                for q in range(9 - p):
                    P[p, q] += xp * yq
                    yq *= y
                xp *= x
            if n >= start:
                res = stud_bounds(n, P)
                yv = y_at(n / start, ytab)
                lo = res[0] - res[2] * corrected_threshold(yv, n, max(0.0, -res[3]), res[4], lam) / math.sqrt(n)
                if lo > 0.0:
                    out_cross[r] = n
                    break


@njit(cache=True)
def draw_law(s):
    """Standardised laws (mean 0, variance 1). 0 Gaussian, 1 uniform, 2 t8, 3 t5, 4 Laplace, 5 logistic, 6 contaminated
    (10 percent sd 3), 7 exponential, 8 lognormal 0.5, 9 chi2_4, 10 bimodal, 11 t3, 12 lognormal 1, 13 Gumbel,
    14 t6, 15 beta(2,5), 16 chi2_8, 17 skew mixture (0.8 N(-0.25,1) + 0.2 N(1, 1)), 18 triangular, 19 Weibull(1.5)."""
    r = np.random
    if s == 0:
        return r.normal()
    if s == 1:
        return (r.random() - 0.5) * math.sqrt(12)
    if s == 2:
        return r.standard_t(8.0) * math.sqrt(6 / 8)
    if s == 3:
        return r.standard_t(5.0) * math.sqrt(3 / 5)
    if s == 4:
        return r.laplace(0, 1) / math.sqrt(2)
    if s == 5:
        return r.logistic(0, 1) * math.sqrt(3) / math.pi
    if s == 6:
        z = r.normal()
        if r.random() < 0.1:
            z *= 3
        return z / math.sqrt(1.8)
    if s == 7:
        return r.exponential() - 1
    if s == 8:
        w = 0.25
        return (math.exp(0.5 * r.normal()) - math.exp(w / 2)) / math.sqrt((math.exp(w) - 1) * math.exp(w))
    if s == 9:
        return (r.gamma(2.0, 1.0) - 2) / math.sqrt(2)
    if s == 10:
        return ((0.8 if r.random() < 0.5 else -0.8) + 0.6 * r.normal())
    if s == 11:
        return r.standard_t(3.0) / math.sqrt(3)
    if s == 12:
        return (math.exp(r.normal()) - math.exp(0.5)) / math.sqrt((math.exp(1.0) - 1) * math.exp(1.0))
    if s == 13:
        return (r.gumbel(0.0, 1.0) - 0.5772156649015329) * math.sqrt(6) / math.pi
    if s == 14:
        return r.standard_t(6.0) * math.sqrt(4 / 6)
    if s == 15:
        a, b = 2.0, 5.0
        m = a / (a + b)
        v = a * b / ((a + b) ** 2 * (a + b + 1))
        return (r.beta(a, b) - m) / math.sqrt(v)
    if s == 16:
        return (r.chisquare(8.0) - 8) / 4.0
    if s == 17:
        z = r.normal() + (1.0 if r.random() < 0.2 else -0.25)
        return z / math.sqrt(1.25)   # mean 0, variance 1 + 0.2 * 1 + 0.8 * 0.0625
    if s == 18:
        return (r.triangular(-1.0, 0.0, 1.0)) * math.sqrt(6)
    lam = 1.0 / math.gamma(1 + 1 / 1.5)
    m = lam * math.gamma(1 + 1 / 1.5)
    v = lam * lam * math.gamma(1 + 2 / 1.5) - m * m
    return (lam * r.weibull(1.5) - m) / math.sqrt(v)


LAWS = ["gauss", "unif", "t8", "t5", "laplace", "logistic", "contam", "expon", "logn.5", "chi2_4", "bimodal", "t3", "logn1",
        "gumbel", "t6", "beta25", "chi2_8", "skewmix", "triang", "weib1.5"]
