"""Diagnostics of analysis B. They explain analysis B; they change none of its outputs.

Run (from gaussian/reproduce; nothing is imported from the data folder):
    OMP_NUM_THREADS=1 nice -n 15 python3 -I application/code/diagnostics_b.py \
        <data dir>/lt_spice_v1  application  [reps_main] [reps_side]
Writes <out>/results/diagnostics_b.json.

D1. Level of the implementation under the declared premise: bivariate Gaussian forward model green -> current_ls_raw with
    Var(green) = 224.963, error variance as declared (184.742 in I, 1438.002 in II), edge chosen so that A matches the full-data
    A_hat of analysis B; 18 batches of 5500 rows with batch-specific means; random row order; sequential centring within batch
    (first row dropped); Algorithm 2 by certsim.ratio.report_path (the kernel of ratio.report) with centre=False, m0 = 5,
    alpha = 0.05, the same c_n tables. Counts: truth's class (forward) excluded at r0 at some n, "neither fits" at r0 at some n,
    wrong direction ("only reversed") at r0 at some n, with the n of the first event.
D1c. c_n(0.05), n = 2..12: the table of ratio.py against (a) adaptive quadrature of the definition (log h standard Cauchy on the
    whole line) and (b) the same quadrature with the prior of the code (Cauchy restricted to log h in [-40, 8], renormalised);
    exact single-n tail P(A_hat_n / c_n > A) from F(n, n - 1); E LR_n(h) = 1 by quadrature; Monte Carlo of the null law at
    n <= 12 (pivot, single-n tails, crossing probability). Also c_n at n = 30 .. 98,982 against the definition.
D2. The first 11 centred rows of the primary stream of experiment I (seed 0) with their raw values and batch summaries.
"""
import sys

import json
import math
import os
import time

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis_b as AB  # noqa: E402  (also puts sim/ on the path)
from certsim import ratio  # noqa: E402

ALPHA, M0 = 0.05, 5
NBATCH, BSIZE = 18, 5500


# ---------------------------------------------------------------- vectorised sequential centring (checked against AB.seq_centre)
def seq_centre_vec(X, batch, order):
    Xo, bo = X[order], batch[order]
    N = len(Xo)
    idx = np.argsort(bo, kind="stable")             # within a batch: analysis order
    bs = bo[idx]
    Xs = Xo[idx]
    start = np.r_[0, np.flatnonzero(np.diff(bs)) + 1]
    grp_start = np.repeat(start, np.diff(np.r_[start, N]))
    c = np.arange(N) - grp_start                     # number of earlier rows of the batch
    cs = np.cumsum(Xs, axis=0)
    prev = cs - Xs                                   # sum of all earlier rows (global)
    base = np.where(grp_start[:, None] > 0, cs[grp_start - 1], 0.0)
    prev = prev - base
    out_s = np.zeros_like(Xs)
    k = c >= 1
    out_s[k] = np.sqrt(c[k] / (c[k] + 1.0))[:, None] * (Xs[k] - prev[k] / c[k][:, None])
    out = np.empty_like(Xo)
    out[idx] = out_s
    keep = np.empty(N, bool)
    keep[idx] = k
    m = np.empty(N, np.int64)
    m[idx] = c + 1
    return out[keep], m[keep], order[keep]


def logc_vec(n, tab):
    dense, kn, kv = tab.arrays
    n = np.asarray(n)
    out = np.full(n.shape, np.inf)
    d = (n >= 2) & (n < dense.size)
    out[d] = dense[n[d]]
    big = n >= dense.size
    out[big] = kv[np.searchsorted(kn, n[big], side="right") - 1]
    return out


# ---------------------------------------------------------------- D1: level simulation
def one_path(rng, p, rho, b, r0, tabA, tabD, la_vec, check=False):
    N0 = NBATCH * BSIZE
    batch = np.repeat(np.arange(1, NBATCH + 1), BSIZE)
    mg = 60.0 + rng.normal(0, 2.0, NBATCH)[batch - 1]          # batch-specific means (removed by the centring)
    mk = 2950.0 + rng.normal(0, 50.0, NBATCH)[batch - 1]
    g = mg + math.sqrt(p) * rng.standard_normal(N0)
    k = mk + b * (g - mg) + math.sqrt(rho) * rng.standard_normal(N0)
    X = np.column_stack([g, k])
    order = rng.permutation(N0)
    Z, _, _ = seq_centre_vec(X, batch, order)
    if check:
        Zr = AB.seq_centre(X, batch, order)
        assert Zr.shape == Z.shape and np.max(np.abs(Zr - Z)) < 1e-6, np.max(np.abs(Zr - Z))   # summation order only
    xj, xk = np.ascontiguousarray(Z[:, 0]), np.ascontiguousarray(Z[:, 1])
    N = xj.size
    rs = np.array([r0])
    cps = np.arange(1, N + 1, dtype=np.int64)
    st = np.zeros((N, 1), dtype=np.int64)
    ev = np.zeros((1, 6), dtype=np.int64)
    bd = np.zeros((N, 4))
    fi = np.zeros(1, dtype=np.int64)
    ratio.report_path(xj, xk, rs, False, M0, *tabA.arrays, *tabD.arrays, math.log(1 / ALPHA), cps, st, ev, bd, fi)
    s = st[:, 0]
    # side of the forward-class exclusion (own vectorised sums; checked against the kernel)
    n = np.arange(1, N + 1)
    Sjj, Skk, Sjk = np.cumsum(xj * xj), np.cumsum(xk * xk), np.cumsum(xj * xk)
    with np.errstate(divide="ignore", invalid="ignore"):
        lB = np.log(Sjj * Sjj / (Sjj * Skk - Sjk * Sjk))
        v = n >= M0
        lr0 = math.log(r0)
        up = v & (lB - la_vec[:N] > lr0)
        lo = v & (-lB - la_vec[:N] > lr0)
    fwd_ex = np.isin(s, (2, 3, 5))
    assert bool(fwd_ex.any()) == bool(ev[0, 5]) == bool((up | lo).any())
    first = lambda mask: int(n[np.flatnonzero(mask)[0]]) if mask.any() else 0
    if check:   # the public wrapper gives the same flags and final reading
        rep = ratio.report(xj, xk, rs=(r0,), alpha=ALPHA, centre=False, checkpoints=[N], m0=M0)
        e = rep["ever"][float(r0)]
        assert (e["jk"], e["kj"], e["rev_excluded"], e["fwd_excluded"]) == tuple(int(x) for x in ev[0, [0, 1, 4, 5]])
        assert rep["gate_time"] == int(fi[0])
    return dict(fwd_ex=first(fwd_ex), rev_ex=first(np.isin(s, (1, 3, 4))), neither=first(s == 3),
                wrong=first(s == 2), wrong_nogate=int(ev[0, 3]), right=first(s == 1), fwd_ex_upper=first(up),
                fwd_ex_lower=first(lo), gate=int(fi[0]), final=int(s[-1]), N=N)


def level_sim(e, reps, rho, b, r0, seed_tag, tabA, tabD, la_vec, p):
    rng = np.random.default_rng([20261202, 4, e, seed_tag])
    rows = []
    t0 = time.time()
    for i in range(reps):
        rows.append(one_path(rng, p, rho, b, r0, tabA, tabD, la_vec, check=(i < 3)))
    dt = time.time() - t0
    out = dict(reps=reps, seconds=round(dt, 1), rho=rho, b=b, r0=r0, B=p / rho, A=(rho + b * b * p) ** 2 / (p * rho))
    for key in ("fwd_ex", "fwd_ex_upper", "fwd_ex_lower", "rev_ex", "neither", "wrong", "right"):
        t = np.array([r[key] for r in rows])
        hit = t > 0
        ph = hit.mean()
        out[key] = dict(rate=ph, se=math.sqrt(ph * (1 - ph) / reps), count=int(hit.sum()),
                        by_n={str(m): int(((t > 0) & (t <= m)).sum()) for m in (5, 6, 7, 10, 30, 100, 1000, 10_000)},
                        first_n_quantiles=(np.quantile(t[hit], [0, .25, .5, .75, 1]).tolist() if hit.any() else None))
    out["wrong_nogate"] = int(sum(r["wrong_nogate"] for r in rows))
    out["final_reading_counts"] = {AB.LAB[c]: int(sum(r["final"] == c for r in rows)) for c in range(6)}
    g = np.array([r["gate"] for r in rows])
    out["gate_quantiles"] = np.quantile(g[g > 0], [0, .5, 1]).tolist() if (g > 0).any() else None
    return out


# ---------------------------------------------------------------- D1c: c_n from the definition
def log_bracket(h, x):
    """log(cosh(h/2) - tanh(x/2) sinh(h/2)) = log((1 - t) e^{h/2} + (1 + t) e^{-h/2}) - log 2, t = tanh(x/2)."""
    sp = max(x, 0.0) + math.log1p(math.exp(-abs(x)))           # log(1 + e^x)
    return np.logaddexp(-sp + h / 2, x - sp - h / 2)              # 1 - t = 2/(1 + e^x), 1 + t = 2 e^x/(1 + e^x)


def mix_def(x, n, lo=-np.inf, hi=np.inf):
    """int LR_n(e^u; x) Cauchy(u) du over (lo, hi), renormalised by the Cauchy mass of (lo, hi)."""
    N = n - 0.5

    def f(u):
        h = math.exp(u) if u < 700 else np.inf
        if not np.isfinite(h):
            return 0.0
        return math.exp(min(-h / 4 - N * log_bracket(h, x), 700.0)) / (math.pi * (1 + u * u))
    pts = [-40, -20, -10, -5, -2, 0, 1, 2, 3, 4, 5, 6, 8]
    pts = [q for q in pts if lo < q < hi]
    edges = [lo] + pts + [hi]
    tot = 0.0
    for a, c in zip(edges[:-1], edges[1:]):
        tot += integrate.quad(f, a, c, limit=400, epsabs=0, epsrel=1e-11)[0]
    mass = (math.atan(hi if np.isfinite(hi) else np.inf) - math.atan(lo if np.isfinite(lo) else -np.inf)) / math.pi
    return tot / mass


def logc_def(n, alpha, lo=-np.inf, hi=np.inf):
    L = 1 / alpha
    return optimize.brentq(lambda x: mix_def(x, n, lo, hi) - L, 1e-6, 60, xtol=1e-12, rtol=1e-12)


def cn_check(tabA):
    out = []
    for n in range(2, 13):
        code = float(tabA(n))
        d_full = logc_def(n, ALPHA)
        d_trunc = logc_def(n, ALPHA, -40.0, 8.0)
        c = math.exp(code)
        tail = float(stats.f.sf(c * (n - 1) / n, n, n - 1))           # P(A_hat_n / A > c_n): A_hat/A = chi2_n / chi2_{n-1}
        out.append(dict(n=n, c_code=c, c_definition=math.exp(d_full), c_def_code_prior=math.exp(d_trunc),
                        rel_code_vs_definition=c / math.exp(d_full) - 1, rel_code_vs_code_prior=c / math.exp(d_trunc) - 1,
                        exact_single_n_tail=tail))
    for n in (30, 100, 1000, 10_000, 98_982):
        code = float(tabA(n))
        try:
            d_full = logc_def(n, ALPHA)
            out.append(dict(n=n, c_code=math.exp(code), c_definition=math.exp(d_full), rel_code_vs_definition=math.exp(code - d_full) - 1))
        except Exception as ex:   # a quadrature failure is recorded, not hidden
            out.append(dict(n=n, c_code=math.exp(code), error=repr(ex)))
    return out


def mean_lr(n, h):
    """E LR_n(h; x) under the null, x = log(A_hat / A) = log(chi2_n / chi2_{n-1}) (quadrature against the F(n, n-1) law)."""
    N = n - 0.5
    lf = stats.f(n, n - 1).logpdf

    def g(x):
        sp = max(x, 0.0) + math.log1p(math.exp(-abs(x)))
        lb = np.logaddexp(-sp + h / 2, x - sp - h / 2)
        ly = x + math.log((n - 1) / n)
        if not -700 < ly < 700:
            return 0.0
        v = -h / 4 - N * lb + lf(math.exp(ly)) + ly
        return math.exp(v) if v > -745 else 0.0
    pts = sorted({-5.0, 0.0, h / 2, h, h + 5})
    edges = [-np.inf] + pts + [np.inf]
    return float(sum(integrate.quad(g, a, c, limit=400, epsrel=1e-10)[0] for a, c in zip(edges[:-1], edges[1:])))


def null_mc(tabA, reps=200_000, nmax=12, seed=7):
    """Null law: X_k ~ N(0, q), X_j = a X_k + N(0, omega) with A = q / omega; sums through the origin. Monte Carlo of the
    single-n tails, of the crossing probability up to n = 12 and of the pivot (KS against F(n, n - 1)); E LR_n(h) = 1 by
    quadrature (the mixture itself is too heavy-tailed for a Monte Carlo mean)."""
    rng = np.random.default_rng([20261202, 4, 99, seed])
    q, a, om = 3.0, 0.7, 0.5
    A = q / om
    xk = math.sqrt(q) * rng.standard_normal((reps, nmax))
    xj = a * xk + math.sqrt(om) * rng.standard_normal((reps, nmax))
    Y, W, S = np.cumsum(xk * xk, 1), np.cumsum(xj * xj, 1), np.cumsum(xj * xk, 1)
    V = W - S * S / Y
    out = dict(A=A, reps=reps, per_n=[])
    cross_from2 = np.zeros(reps, bool)
    cross_from5 = np.zeros(reps, bool)
    for n in range(2, nmax + 1):
        x = np.log(Y[:, n - 1] / V[:, n - 1]) - math.log(A)
        exc = x > float(tabA(n))
        cross_from2 |= exc
        if n >= M0:
            cross_from5 |= exc
        r = (Y[:, n - 1] / V[:, n - 1]) / A
        ks = stats.kstest(r[:20_000] * (n - 1) / n, stats.f(n, n - 1).cdf).pvalue
        pm = float(exc.mean())
        out["per_n"].append(dict(n=n, single_n_tail_mc=pm, single_n_tail_se=math.sqrt(pm * (1 - pm) / reps),
                                 ks_pvalue_pivot_F=float(ks), E_LR_exact={str(h): mean_lr(n, h) for h in (0.01, 0.3, 1.0, 3.0, 10.0)}))
    out["crossing_by_12_from_n2"] = float(cross_from2.mean())
    out["crossing_by_12_from_m0"] = float(cross_from5.mean())
    return out


# ---------------------------------------------------------------- D2: first rows of the primary stream of experiment I
def early_rows(data_dir, tabA, n_show=11):
    e = 1
    df = pd.read_csv(os.path.join(data_dir, AB.EXP[e]), usecols=["timestamp", "counter", "flag", "green", "current_ls_raw"])
    assert len(df) == AB.NB * AB.BATCH
    b_all = np.arange(len(df)) // AB.BATCH + 1
    pos_all = np.arange(len(df)) % AB.BATCH + 1
    keep = ~np.isin(b_all, AB.PILOT[e])
    D = df.loc[keep].reset_index(drop=True)
    X = D[["green", "current_ls_raw"]].to_numpy(float)
    batch, pos = b_all[keep], pos_all[keep]
    X_ab, b_ab = AB.load(os.path.join(data_dir, AB.EXP[e]), e)
    assert np.array_equal(X_ab, X) and np.array_equal(b_ab, batch)
    N0 = len(X)
    order = np.random.default_rng([AB.SEED, 10 + e, 0]).permutation(N0)
    Zv, m, src = seq_centre_vec(X, batch, order)
    Z = AB.seq_centre(X, batch, order)          # the centred rows of analysis B itself
    assert np.allclose(Z, Zv)
    # analysis-order position of every source row; the earlier rows of the batch for each shown row
    rank = np.empty(N0, np.int64)
    rank[order] = np.arange(N0)
    rows = []
    for i in range(n_show):
        r = int(src[i])
        bb = int(batch[r])
        earlier = [int(q) for q in np.flatnonzero((batch == bb) & (rank < rank[r]))]
        rows.append(dict(stream_n=i + 1, analysis_position=int(rank[r]) + 1, batch=bb, pos_in_batch=int(pos[r]),
                         timestamp=float(D.timestamp[r]), counter=int(D.counter[r]), flag=D.flag[r] if not isinstance(D.flag[r], (np.integer, np.floating)) else float(D.flag[r]),
                         green=int(X[r, 0]), current_ls_raw=float(X[r, 1]), m=int(m[i]),
                         z_green=float(Z[i, 0]), z_current=float(Z[i, 1]),
                         earlier_rows=[dict(pos_in_batch=int(pos[q]), timestamp=float(D.timestamp[q]), green=int(X[q, 0]),
                                            current_ls_raw=float(X[q, 1])) for q in earlier]))
    # running statistics of Algorithm 2 on these rows (sums through the origin)
    xj, xk = Z[:n_show, 0], Z[:n_show, 1]
    Sjj, Skk, Sjk = np.cumsum(xj * xj), np.cumsum(xk * xk), np.cumsum(xj * xk)
    run = []
    for t in range(n_show):
        n = t + 1
        Dt = Sjj[t] * Skk[t] - Sjk[t] ** 2
        if n >= 2 and Dt > 0:
            B = Sjj[t] ** 2 / Dt
            res = xk[: n] - (Sjk[t] / Sjj[t]) * xj[: n]
            run.append(dict(n=n, slope=Sjk[t] / Sjj[t], rss_k_on_j=Skk[t] - Sjk[t] ** 2 / Sjj[t], Sjj=Sjj[t],
                            needed_ratio=1 / B, B_hat=B, c_n=math.exp(float(tabA(n))), B_hat_over_c=B / math.exp(float(tabA(n))),
                            residuals=res.tolist()))
    # pointwise tail under the premise (B = 1 / lambda0 = r0): P(B_hat_n / B >= observed / B), B_hat/B = chi2_n / chi2_{n-1}
    Bdecl = 1 / (AB.SIGMA_DOC[1] ** 2 / AB.var_green()[0])
    for rr in run:
        x = rr["B_hat"] / Bdecl
        rr["pointwise_tail_premise"] = float(stats.f.sf(x * (rr["n"] - 1) / rr["n"], rr["n"], rr["n"] - 1))
    # batch summaries (each batch of a shown row; all its rows, recorded order)
    summ = {}
    for bb in sorted({r["batch"] for r in rows}):
        I = np.flatnonzero(batch == bb)
        g, c = X[I, 0], X[I, 1]
        sl, ic = np.polyfit(g, c, 1)
        res = c - (ic + sl * g)
        sd_res = float(res.std(ddof=2))
        lvl = {}
        for r in rows:
            if r["batch"] != bb:
                continue
            for gg in [r["green"]] + [q["green"] for q in r["earlier_rows"]]:
                J = I[g == gg]
                cc = X[J, 1]
                lvl[str(gg)] = dict(count=int(J.size), mean=float(cc.mean()), sd=float(cc.std(ddof=1)) if J.size > 1 else None)
        dt = np.diff(D.timestamp.to_numpy()[I])
        uc = np.unique(c)
        summ[str(bb)] = dict(rows=int(I.size), slope=float(sl), intercept=float(ic), resid_sd=sd_res,
                             resid_sd_first50=float(res[:50].std(ddof=1)), resid_sd_rest=float(res[50:].std(ddof=1)),
                             resid_mean_first50=float(res[:50].mean()),
                             green_range=[int(g.min()), int(g.max())], current_range=[float(c.min()), float(c.max())],
                             current_n_distinct=int(uc.size), current_min_step=float(np.min(np.diff(uc))) if uc.size > 1 else None,
                             current_is_integer=bool(np.all(c == np.round(c))),
                             dt_median=float(np.median(dt)), dt_max=float(dt.max()), dt_min=float(dt.min()),
                             by_level=lvl, resid_of_shown={})
        for r in rows:
            if r["batch"] != bb:
                continue
            for lab, gg, cc, pp in [("row", r["green"], r["current_ls_raw"], r["pos_in_batch"])] + \
                    [(f"earlier{j}", q["green"], q["current_ls_raw"], q["pos_in_batch"]) for j, q in enumerate(r["earlier_rows"])]:
                rr_ = cc - (ic + sl * gg)
                lv = lvl[str(gg)]
                k0 = max(0, pp - 1 - 50)
                win = res[k0: pp - 1 + 51]
                summ[str(bb)]["resid_of_shown"][f"stream{r['stream_n']}_{lab}_pos{pp}"] = dict(
                    resid=float(rr_), z_fit=float(rr_ / sd_res),
                    z_level=(float((cc - lv["mean"]) / lv["sd"]) if lv["sd"] else None),
                    local_resid_sd_pm50=float(win.std(ddof=1)), local_resid_mean_pm50=float(win.mean()))
    # dt of each shown row to its predecessor in the file
    ts = D.timestamp.to_numpy()
    for r in rows:
        I = np.flatnonzero(batch == r["batch"])
        k = r["pos_in_batch"] - 1
        r["dt_prev"] = float(ts[I[k]] - ts[I[k - 1]]) if k > 0 else None
    # saturation anywhere in experiment I non-pilot rows (counts only)
    sat = dict(current_at_0=int((X[:, 1] <= 0).sum()), current_at_65535=int((X[:, 1] >= 65535).sum()),
               green_at_0=int((X[:, 0] == 0).sum()), green_at_255=int((X[:, 0] == 255).sum()))
    return dict(rows=rows, running=run, batches=summ, saturation_counts=sat)


def main(data_dir, out_dir, reps_main=10_000, reps_side=2000):
    tabA, tabD = ratio.CTable(ALPHA, 30_000_000), ratio.CTable(ALPHA / 4, 30_000_000)
    la_vec = logc_vec(np.arange(1, 100_001), tabA)
    chk = np.array([ratio.lookup(int(n), *tabA.arrays) for n in (2, 5, 12, 2000, 2001, 2500, 50_000, 98_982)])
    assert np.array_equal(chk, la_vec[np.array([2, 5, 12, 2000, 2001, 2500, 50_000, 98_982]) - 1])
    res = {"code_sha256": AB.sha(os.path.abspath(__file__)), "analysis_b_sha256": AB.sha(os.path.join(HERE, "analysis_b.py")),
           "ratio_py_sha256": AB.sha(os.path.join(HERE, "..", "..", "..", "sim", "certsim", "ratio.py"))}
    t0 = time.time()
    res["cn"] = cn_check(tabA)
    res["null_mc"] = null_mc(tabA)
    print("c_n done", round(time.time() - t0, 1), flush=True)
    obs = json.load(open(os.path.join(out_dir, "results", "analysis_b.json")))
    p = AB.var_green()[0]
    res["level"] = {}
    for e in (1, 2):
        r0 = AB.R0_DECLARED[e]
        rho = AB.SIGMA_DOC[e] ** 2
        A_obs = obs["exp"][str(e)]["primary"]["grid"][-1]["A_hat"]
        nr_obs = obs["exp"][str(e)]["primary"]["grid"][-1]["needed_ratio"]
        b = math.sqrt((math.sqrt(A_obs * p * rho) - rho) / p)
        L = {"A_hat_obs": A_obs, "needed_ratio_obs": nr_obs}
        L["declared"] = level_sim(e, reps_main, rho, b, r0, 0, tabA, tabD, la_vec, p)
        print(f"exp {e} declared:", L["declared"]["fwd_ex"]["rate"], L["declared"]["seconds"], flush=True)
        rho2 = nr_obs * p           # error variance at which the population needed ratio equals the observed one
        b2 = math.sqrt((math.sqrt(A_obs * p * rho2) - rho2) / p)
        L["matched_needed_ratio"] = level_sim(e, reps_side, rho2, b2, r0, 1, tabA, tabD, la_vec, p)
        print(f"exp {e} matched:", L["matched_needed_ratio"]["fwd_ex"]["rate"], flush=True)
        res["level"][str(e)] = L
    res["early_rows"] = early_rows(data_dir, tabA)
    with open(os.path.join(out_dir, "results", "diagnostics_b.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], *(int(x) for x in a[3:5]))
