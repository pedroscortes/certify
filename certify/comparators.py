"""Monitored comparators: pairwise likelihood ratio (Hyvarinen and Smith 2013), HSIC with OLS residuals at looks (gamma
approximation), and plug-in e-processes at an OLS slope, predictable (c1) or current (c2). None is valid under monitoring.
"""
import math
import numpy as np
from numba import njit
from scipy.stats import gamma as _gamma
from .ranks import below, seq_u
from . import certificate as T

K1, K2, GAM = 79.047, 7.4129, 0.37457
HNU = 0.5 * (1 + math.log(2 * math.pi))


# ---------------------------------------------------------------- (a) pairwise likelihood ratio
@njit(cache=True)
def _H(u, n, mu, sd):
    a = 0.0; b = 0.0
    for t in range(n):
        z = (u[t] - mu) / sd
        az = abs(z)
        a += az + math.log1p(math.exp(-2 * az)) - math.log(2.0)      # log cosh, stable
        b += z * math.exp(-0.5 * z * z)
    a /= n; b /= n
    return -K1 * (a - GAM) ** 2 - K2 * b ** 2                          # H(u) - H(nu)


@njit(cache=True)
def lr_path(x, y, nmin, ncap, cut):
    """First n (>= nmin, <= ncap) with n R_n >= cut (claim x -> y) and with n R_n <= -cut (claim y -> x); -1 if never.
    Also n R_n at ncap."""
    N = min(x.size, ncap); tf = -1; tr = -1
    rx = np.empty(N); ry = np.empty(N)
    sx = 0.0; sy = 0.0; sxx = 0.0; syy = 0.0; sxy = 0.0; last = 0.0
    for n in range(1, N + 1):
        t = n - 1
        sx += x[t]; sy += y[t]; sxx += x[t] * x[t]; syy += y[t] * y[t]; sxy += x[t] * y[t]
        if n < nmin or (tf > 0 and tr > 0 and n < N):
            continue
        mx = sx / n; my = sy / n; vx = sxx / n - mx * mx; vy = syy / n - my * my
        if vx <= 0 or vy <= 0:
            continue
        sdx = math.sqrt(vx); sdy = math.sqrt(vy); rho = (sxy / n - mx * my) / (sdx * sdy)
        if abs(rho) >= 1:
            continue
        for s in range(n):
            xs = (x[s] - mx) / sdx; ys = (y[s] - my) / sdy
            rx[s] = ys - rho * xs; ry[s] = xs - rho * ys
        sr = math.sqrt(1 - rho * rho)
        R = -_H(x, n, mx, sdx) - _H(rx, n, 0.0, sr) + _H(y, n, my, sdy) + _H(ry, n, 0.0, sr)
        v = n * R; last = v
        if tf < 0 and v >= cut: tf = n
        if tr < 0 and v <= -cut: tr = n
    return tf, tr, last


# ---------------------------------------------------------------- (b) HSIC with OLS residuals
@njit(cache=True)
def _median_dist(z, n):
    m = min(n, 200); d = np.empty(m * (m - 1) // 2); k = 0
    for i in range(m):
        for j in range(i):
            d[k] = abs(z[i] - z[j]); k += 1
    s = np.median(d)
    return s if s > 0 else 1.0


@njit(cache=True)
def _hsic_parts(x, y, n):
    """(n HSIC_b, var, mean) as in Gretton's hsicTestGamma, without storing the n x n matrices (two passes)."""
    bx = _median_dist(x, n); by = _median_dist(y, n)
    gx = 1.0 / (2 * bx * bx); gy = 1.0 / (2 * by * by)
    rkx = np.zeros(n); rky = np.zeros(n); offx = 0.0; offy = 0.0
    for i in range(n):
        rkx[i] += 1.0; rky[i] += 1.0
        for j in range(i):
            kx = math.exp(-gx * (x[i] - x[j]) ** 2); ky = math.exp(-gy * (y[i] - y[j]) ** 2)
            rkx[i] += kx; rkx[j] += kx; rky[i] += ky; rky[j] += ky
            offx += 2 * kx; offy += 2 * ky
    gkx = rkx.sum() / (n * n); gky = rky.sum() / (n * n)
    mkx = rkx / n; mky = rky / n
    s1 = 0.0; s2 = 0.0; sdiag2 = 0.0
    for i in range(n):
        kc = 1.0 - 2 * mkx[i] + gkx; lc = 1.0 - 2 * mky[i] + gky
        s1 += kc * lc; sdiag2 += (kc * lc / 6) ** 2
        for j in range(i):
            kx = math.exp(-gx * (x[i] - x[j]) ** 2); ky = math.exp(-gy * (y[i] - y[j]) ** 2)
            kc = kx - mkx[i] - mkx[j] + gkx; lc = ky - mky[i] - mky[j] + gky
            s1 += 2 * kc * lc; s2 += 2 * (kc * lc / 6) ** 2
    stat = s1 / n
    var = s2 / n / (n - 1) * 72 * (n - 4) * (n - 5) / n / (n - 1) / (n - 2) / (n - 3)
    mux = offx / n / (n - 1); muy = offy / n / (n - 1)
    mean = (1 + mux * muy - mux - muy) / n
    return stat, var, mean


@njit(cache=True)
def _resid_pair(xa, xb, n):
    """Standardised x_b and standardised OLS residual of x_a on x_b (first n observations)."""
    ma = xa[:n].mean(); mb = xb[:n].mean()
    cab = ((xa[:n] - ma) * (xb[:n] - mb)).mean(); vb = ((xb[:n] - mb) ** 2).mean()
    a = cab / vb if vb > 0 else 0.0
    r = xa[:n] - ma - a * (xb[:n] - mb); z = xb[:n] - mb
    sr = r.std(); sz = z.std()
    return z / (sz if sz > 0 else 1.0), r / (sr if sr > 0 else 1.0)


def hsic_p(xa, xb, n):
    """p-value of HSIC(x_b, residual of x_a on x_b): the null 'b causes a' (claim 'a causes b' when small)."""
    z, r = _resid_pair(xa, xb, n)
    st, var, mean = _hsic_parts(z, r, n)
    if var <= 0 or mean <= 0:
        return 1.0
    al = mean * mean / var; be = var * n / mean
    return float(_gamma.sf(st, al, scale=be))


def hsic_path(xj, xk, looks, alpha, stop_first=False):
    """First look with: exclusion j->k (p_jk < alpha/2), exclusion k->j, two-direction j->k, two-direction k->j; -1 never.
    p_jk tests 'k causes j' (residual of x_j on x_k against x_k)."""
    out = [-1, -1, -1, -1]
    for n in looks:
        pjk = hsic_p(xj, xk, n); pkj = hsic_p(xk, xj, n)
        rj, rk = pjk < alpha / 2, pkj < alpha / 2
        if rj and out[0] < 0: out[0] = n
        if rk and out[1] < 0: out[1] = n
        if rj and not rk and out[2] < 0: out[2] = n
        if rk and not rj and out[3] < 0: out[3] = n
        if stop_first and (out[0] > 0 or out[1] > 0) and (out[2] > 0 or out[3] > 0):
            break
        if min(out) > 0:
            break
    return out


# ---------------------------------------------------------------- (c) plug-in e-processes
@njit(cache=True)
def plugin_pred(xj, xk, U, eta, zeta, thr, nmin, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D):
    """(c1) first n >= nmin with log E_n >= thr (-1 never); observation t uses the OLS slope on the first t (0 for t < 3)."""
    N = xj.size; ld = np.zeros(D); lh = np.zeros(cg.size); cnt = np.zeros((G.size, RES * RES + RES))
    sk = 0.0; sj = 0.0; skk = 0.0; skj = 0.0
    for t in range(N):
        a = 0.0
        if t >= 3:
            mk = sk / t; mj = sj / t; vk = skk / t - mk * mk
            if vk > 0: a = (skj / t - mk * mj) / vk
        rt = xj[t] - a * xk[t]; r = 0
        for i in range(t):
            if below(xj[i] - a * xk[i], rt, eta[i], eta[t]): r += 1
        T.add_cell(T.ucell(U[t], RES), T.ucell((r + zeta[t]) / (t + 1), RES), ld, lh, cnt, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
        sk += xk[t]; sj += xj[t]; skk += xk[t] * xk[t]; skj += xk[t] * xj[t]
        n = t + 1
        if n >= nmin and T.mixG(ld, lh, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D) >= thr:
            return n
    return -1


@njit(cache=True)
def plugin_current(xj, xk, U, eta, zeta, thr, step, nmax, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D):
    """(c2) first look n in step, 2 step, ... <= nmax with log E_n(a_hat_n) >= thr, a_hat_n the OLS slope on the first n."""
    for n in range(step, min(nmax, xj.size) + 1, step):
        mk = xk[:n].mean(); mj = xj[:n].mean(); vk = ((xk[:n] - mk) ** 2).mean()
        a = ((xk[:n] - mk) * (xj[:n] - mj)).mean() / vk if vk > 0 else 0.0
        ld, lh, cnt = T.stateG(a, xj, U, xk, eta, zeta, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D)
        if T.mixG(ld, lh, n, RES, G, GON, cg, cal, clw, tlw, tal, LT, lwd, D) >= thr:
            return n
    return -1


def plugin(xj, xk, seed, prior, alpha, mode, nmin=10, step=10, nmax=None):
    """Plug-in e-process for the claim 'j causes k' with the same ranks and tie-breakers as certificate.one(seed)."""
    xj2, xk2, rk, xi, ze, eta, exact, sc = T.prep(xj, xk, seed)
    U = seq_u(rk, xi); thr = math.log(1 / alpha)
    if mode == "pred":
        return int(plugin_pred(xj2, xk2, U, eta, ze, thr, nmin, *prior.args()))
    return int(plugin_current(xj2, xk2, U, eta, ze, thr, step, nmax or xj2.size, *prior.args()))
