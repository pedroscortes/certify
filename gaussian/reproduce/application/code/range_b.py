"""Effect range R_n(r0) of green on current_ls_raw (Proposition 3 of the article), the readings of Algorithm 2 with r0 widened
by the standard error of the calibration, and the first rows (n = 5, 6, 7) of the primary permutation for the supplement table.

Run (from gaussian/reproduce; nothing is imported from the data folder):
    OMP_NUM_THREADS=1 nice -n 15 python3 -I application/code/range_b.py \
        <data dir>/lt_spice_v1  application
Writes <out>/results/range_b.json.

Rows, permutation and sequential centring are those of analysis_b.py (seed 0, the primary permutation). With X_j = green and
X_k = current_ls_raw, sums through the origin, m0 = 5 and alpha = 0.05:
    R_n(r) = I_n (the slope set of X_k on X_j at level alpha/2)  if r >= exp|log B_hat_n| / c_n(alpha/4),  else empty,
             united with {0}                                     if r >= A_hat_n / c_n(alpha).
I_n is ratio.slope_halfwidth around the least-squares slope through the origin, with phi = (sum of squares of green at m0) / m0.
Each value is checked against an independent computation: the end points by root finding on the Bayes factor of the slope set
(supplement equation of the slope set, j and k exchanged), and c_n by ratio.logc_exact at that n (the table uses the knot below
n, so it can only be larger).
Also recorded: whether the forward class or {0} was excluded at r0, at the boundaries of the range, at some m <= n, and the
largest exp|log B_hat_n| / c_n(alpha/4) over n <= 12.
Calibration: a variance estimated from 5000 rows has standard error sqrt(2/4999); r0 is multiplied by 1 + 1.96 of it, and the
first times of "only forward" and "neither fits" and the reading at the last row are recomputed for every permutation of
analysis_b.py (trajectory, state and first_time of analysis_b.py).
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis_b as AB  # noqa: E402  (also puts sim/ on the path)
from certsim import ratio  # noqa: E402

ALPHA, M0 = 0.05, 5
N_CAL = 5000
EARLY = (5, 6, 7)


def slope_bf_log(a, n, T, V, ah, phi):
    """log of the slope-set Bayes factor L_n(a) for the regression of X_k on X_j through the origin (T: sum of squares of X_j,
    V: residual sum of squares, ah: least-squares slope)."""
    u = (ah - a) ** 2 * T / V
    psi = phi / (phi + T)
    return 0.5 * math.log(psi) - (n / 2) * (math.log1p(u * psi) - math.log1p(u))


def independent_set(n, T, V, ah, phi, gamma):
    """End points of {a : L_n(a) < 1/gamma} by root finding on each side of ah."""
    L = math.log(1 / gamma)
    f = lambda a: slope_bf_log(a, n, T, V, ah, phi) - L
    s = math.sqrt(V / T)
    w = s
    while f(ah + w) < 0:
        w *= 2
        if w > 1e12 * s:
            return None
    hi = brentq(f, ah, ah + w, xtol=1e-14, rtol=1e-14)
    lo = brentq(f, ah - w, ah, xtol=1e-14, rtol=1e-14)
    return lo, hi


def at_n(t, Sjj, Skk, Sjk, phi, r0, tabA, tabD, run):
    n = t + 1
    T, ah = Sjj[t], Sjk[t] / Sjj[t]
    V = Skk[t] - Sjk[t] ** 2 / Sjj[t]
    D = Sjj[t] * Skk[t] - Sjk[t] ** 2
    lA, lB = math.log(Skk[t] ** 2 / D), math.log(Sjj[t] ** 2 / D)
    lcD, lcA = ratio.lookup(n, *tabD.arrays), ratio.lookup(n, *tabA.arrays)
    fwd_in = abs(lB) - lcD <= math.log(r0)
    zero_in = lA - lcA <= math.log(r0)
    hw = ratio.slope_halfwidth(n, T, V, phi, math.log(ALPHA / 2))
    out = dict(n=n, slope=ah, halfwidth=hw, interval=[ah - hw, ah + hw], fwd_in=bool(fwd_in), zero_in=bool(zero_in),
               B_hat=math.exp(lB), A_hat=math.exp(lA), c_alpha_over_4=math.exp(lcD), c_alpha=math.exp(lcA),
               fwd_excluded_by_n=bool(run["fwd"][t]), zero_excluded_by_n=bool(run["zero"][t]))
    # independent checks
    ind = independent_set(n, T, V, ah, phi, ALPHA / 2)
    if math.isinf(hw):                                     # the slope set is the whole line
        assert ind is None, (n, ind)
        out["check_interval"] = None
    else:
        out["check_interval"] = list(ind)
        tol = 1e-8 * max(1.0, abs(ah))
        assert abs(ind[0] - (ah - hw)) < tol and abs(ind[1] - (ah + hw)) < tol, (ind, ah, hw)
    exD = ratio.logc_exact(n, math.log(4 / ALPHA), ratio.HGRID, ratio.LOGW)
    exA = ratio.logc_exact(n, math.log(1 / ALPHA), ratio.HGRID, ratio.LOGW)
    out["c_exact"] = dict(alpha_over_4=math.exp(exD), alpha=math.exp(exA))
    assert lcD >= exD - 1e-12 and lcA >= exA - 1e-12          # table conservative
    out["fwd_in_exact_c"] = bool(abs(lB) - exD <= math.log(r0))
    out["zero_in_exact_c"] = bool(lA - exA <= math.log(r0))
    return out


def main(data_dir, out_dir):
    tabA, tabD = ratio.CTable(ALPHA, 30_000_000), ratio.CTable(ALPHA / 4, 30_000_000)
    res = {"code_sha256": AB.sha(os.path.abspath(__file__)), "alpha": ALPHA, "m0": M0, "exp": {}}
    for e, f in AB.EXP.items():
        X, batch = AB.load(os.path.join(data_dir, f), e)
        N0 = len(X)
        r0 = AB.R0_DECLARED[e]
        order = np.random.default_rng([AB.SEED, 10 + e, 0]).permutation(N0)
        Z = AB.seq_centre(X, batch, order)
        xj, xk = Z[:, 0], Z[:, 1]
        N = xj.size
        Sjj, Skk, Sjk = np.cumsum(xj * xj), np.cumsum(xk * xk), np.cumsum(xj * xk)
        phi = Sjj[M0 - 1] / M0
        n = np.arange(1, N + 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            D = Sjj * Skk - Sjk * Sjk
            lA, lB = np.log(Skk * Skk / D), np.log(Sjj * Sjj / D)
        lcD = np.array([ratio.lookup(int(m), *tabD.arrays) for m in n])
        lcA = np.array([ratio.lookup(int(m), *tabA.arrays) for m in n])
        valid = n >= M0          # c_n is infinite for n < 2; those n are never used
        with np.errstate(invalid="ignore"):
            run = dict(fwd=np.logical_or.accumulate(valid & (np.abs(lB) - lcD > math.log(r0))),
                       zero=np.logical_or.accumulate(valid & (lA - lcA > math.log(r0))))
        grid = [g for g in AB.GRID if g < N] + [N]
        E = dict(r0=r0, N=N, phi=float(phi), grid=[at_n(g - 1, Sjj, Skk, Sjk, phi, r0, tabA, tabD, run) for g in grid])
        E["first_fwd_excluded"] = int(n[np.flatnonzero(run["fwd"])[0]]) if run["fwd"].any() else None
        E["first_zero_excluded"] = int(n[np.flatnonzero(run["zero"])[0]]) if run["zero"].any() else None
        sel = valid & (n <= 12)                                            # first rows: exp|log B_n| / c_n(alpha/4)
        E["max_fwd_stat_alpha4_n_le_12"] = dict(value=float(np.exp(np.max(np.abs(lB[sel]) - lcD[sel]))),
                                               n=int(n[sel][np.argmax(np.abs(lB[sel]) - lcD[sel])]))
        with np.errstate(invalid="ignore"):
            fwd_out_at_n = valid & (np.abs(lB) - lcD > math.log(r0))
            zero_in_at_n = valid & (lA - lcA <= math.log(r0))
        E["n_with_slope_set_excluded"] = n[fwd_out_at_n].tolist()          # R_n(r0) without the slope set at these n
        E["n_with_zero_added"] = n[zero_in_at_n].tolist()                  # {0} united with R_n(r0) at these n
        lg = math.log(ALPHA / 2)
        zero_in_set = np.zeros(N, bool)
        for t in range(M0 - 1, N):
            hw = ratio.slope_halfwidth(t + 1, Sjj[t], Skk[t] - Sjk[t] ** 2 / Sjj[t], phi, lg)
            zero_in_set[t] = abs(Sjk[t] / Sjj[t]) <= hw
        zero_in_range = zero_in_at_n | (valid & ~fwd_out_at_n & zero_in_set)
        E["n_with_zero_in_range"] = n[zero_in_range].tolist()              # 0 in R_n(r0) at these n (n >= m0)
        last = E["grid"][-1]
        print(f"exp {e}: r0 = {r0}; last row n = {last['n']}: slope {last['slope']:.4f}, interval "
              f"[{last['interval'][0]:.4f}, {last['interval'][1]:.4f}], forward set in: {last['fwd_in']}, 0 in: {last['zero_in']}; "
              f"forward class first excluded at r0 at n = {E['first_fwd_excluded']}, 0 first excluded at n = {E['first_zero_excluded']}",
              flush=True)
        # first rows of the primary permutation, with the fields of the grid of analysis_b.py
        T = AB.trajectory(xj, xk, tabA, tabD)
        E["early"] = [dict(n=m, rho_R=float(np.exp(T["lrR"][m - 1])), rho_F=float(np.exp(T["lrF"][m - 1])),
                           reading_r0=AB.LAB[AB.state(T, r0, m - 1)], needed_ratio=float(np.exp(-T["lB"][m - 1])),
                           lower=float(T["bnd"]["1/B"][m - 1]), upper=float(1 / T["bnd"]["B"][m - 1]),
                           range=at_n(m - 1, Sjj, Skk, Sjk, phi, r0, tabA, tabD, run)) for m in EARLY]
        # readings with r0 widened by the calibration error, every permutation of analysis_b.py
        k = 1 + 1.959964 * math.sqrt(2 / (N_CAL - 1))
        rw = r0 * k
        perms = [(f"seed {s}", np.random.default_rng([AB.SEED, 10 + e, s]).permutation(N0)) for s in range(5)]
        perms.append(("recorded order", np.arange(N0)))
        cal = []
        for lab, o in perms:
            Zp = AB.seq_centre(X, batch, o)
            Tp = AB.trajectory(Zp[:, 0], Zp[:, 1], tabA, tabD)
            row = {"label": lab, "gate": Tp["gate"]}
            for nm, r in (("r0", r0), ("widened", rw)):
                row[nm] = dict(first_only_forward=AB.first_time(Tp, r, 1), first_neither=AB.first_time(Tp, r, 3),
                               last=AB.LAB[AB.state(Tp, r, len(Tp["n"]) - 1)])
            cal.append(row)
        E["calibration_sensitivity"] = dict(factor=k, r0_widened=rw, runs=cal,
                                            unchanged=all(c["r0"] == c["widened"] for c in cal))
        print(f"exp {e}: r0 widened to {rw:.4f}; readings unchanged: {E['calibration_sensitivity']['unchanged']}", flush=True)
        res["exp"][str(e)] = E
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True)
    with open(os.path.join(out_dir, "results", "range_b.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
