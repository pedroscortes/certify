"""Timing and memory scaling of the certificates (single thread). Nothing in certsim is modified.

  source env.sh
  nice -n 19 python3 scaling.py check      brute-force check of Algorithm 1 (ancestral certificate) at d = 3, 4, 5
  nice -n 19 taskset -c 0-11 python3 scaling.py run   all timings, one worker subprocess at a time, pinned to the
                                                        performance cores -> out/scaling/results.jsonl, run.log
  python3 scaling.py table                 out/scaling/table_scaling.tex, slopes.txt, machine.txt

Algorithm 1 is certsim/ancestral.py, already written for any d (nothing to generalise); `check` compares it with brute force.
The effect range exists in certsim for d = 2, 3 only; d = 4, 5 are timed on the plain-Python sketch sim_d3/general_d.py.
The Strieder-Drton 2023 set exists in certsim for d = 2 (comparators.sd23_set) and d = 3 (range3.sd23_d3) only.
Per-update times are the MINIMUM over repeated blocks (the laptop is shared; the minimum is the least disturbed figure).
Peak memory = growth of the worker's maximum resident set over its baseline after imports and compilation (numba arrays are
not seen by tracemalloc). Totals to n = 1000 and 10000 are measured on the streaming kernel when that takes under about
60 s, otherwise extrapolated as (time per update) x (number of updates) and flagged.
"""
import itertools, json, math, os, platform, resource, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "out", "scaling")
RES = os.path.join(OUT, "results.jsonl")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def tmin(fn, budget=1.0, blocks=10):
    """Minimum over blocks of the mean time per call; block size chosen so a block takes about budget/blocks seconds."""
    t0 = time.perf_counter(); fn(); one = time.perf_counter() - t0
    k = max(1, int(budget / blocks / max(one, 1e-7)))
    best = one
    for _ in range(blocks if one < budget else 0):
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
        best = min(best, (time.perf_counter() - t0) / k)
    return best


# ---------------------------------------------------------------- brute-force check of Algorithm 1
def _resid(S, k, P):
    P = list(P)
    return S[k, k] - (S[k, P] @ np.linalg.solve(S[np.ix_(P, P)], S[P, k]) if P else 0.0)


def _order_mle_loglik(X, order, drop=None):
    """Log likelihood of the rows X at the equal-variance MLE for the given order (node j regressed on its predecessors,
    with i removed when drop = (i, j)), evaluated by scipy's multivariate normal density."""
    from scipy.stats import multivariate_normal
    n, d = X.shape
    W = X.T @ X
    M = np.zeros((d, d)); rss = 0.0
    for x, k in enumerate(order):
        P = [p for p in order[:x] if not (drop is not None and k == drop[1] and p == drop[0])]
        if P:
            b = np.linalg.solve(W[np.ix_(P, P)], W[P, k]); M[k, P] = b
            rss += W[k, k] - W[P, k] @ b
        else:
            rss += W[k, k]
    s = rss / (n * d)
    A = np.linalg.inv(np.eye(d) - M)
    return multivariate_normal(np.zeros(d), s * A @ A.T).logpdf(X).sum()


def _brute_log_om(X, a0, b0):
    """Order mixture by numerical integration over s of the Gaussian column densities X_k | X_P ~ N(0, s (I + X_P X_P'))."""
    from scipy.integrate import quad
    from scipy.special import gammaln, logsumexp
    n, d = X.shape
    vals = []
    for o in itertools.permutations(range(d)):
        qs, lds = 0.0, 0.0
        for x, k in enumerate(o):
            C = np.eye(n) + X[:, list(o[:x])] @ X[:, list(o[:x])].T
            qs += X[:, k] @ np.linalg.solve(C, X[:, k]); lds += np.linalg.slogdet(C)[1]
        # log of int N-part(s) IG(s; a0, b0) ds; integrand in u = log s
        lf = lambda u: (-n * d / 2 * (math.log(2 * math.pi) + u) - lds / 2 - qs / (2 * math.exp(u))
                        + a0 * math.log(b0) - gammaln(a0) - a0 * u - b0 / math.exp(u))
        grid = np.linspace(-15, 15, 3001); c = max(lf(u) for u in grid)
        v, _ = quad(lambda u: math.exp(lf(u) - c), -30, 30, points=[grid[np.argmax([lf(u) for u in grid])]], limit=400)
        vals.append(c + math.log(v))
    return logsumexp(vals) - math.log(len(vals))


def _brute_log_iw(X, nu, psi0):
    """Inverse-Wishart marginal by Chib's identity at Sigma = I: p(X) = p(X | S) p(S) / p(S | X)."""
    from scipy.stats import invwishart, multivariate_normal
    n, d = X.shape
    S0 = np.eye(d)
    return (multivariate_normal(np.zeros(d), S0).logpdf(X).sum() + invwishart(nu, psi0 * np.eye(d)).logpdf(S0)
            - invwishart(nu + n, psi0 * np.eye(d) + X.T @ X).logpdf(S0))


def check():
    from certsim import ancestral as An
    rng = np.random.default_rng(11)
    lines, worst = [], 0.0
    for d in (3, 4, 5):
        orders = An.all_orders(d); errs = dict(costs=0.0, iw=0.0, om=0.0, logE=0.0)
        for rep in range(6 if d < 5 else 4):
            n = 9 + rep
            B = rng.normal(size=(d, d)) * (rng.uniform(size=(d, d)) < 0.5)
            X = rng.normal(size=(n, d)) @ np.linalg.inv(np.eye(d) - np.tril(B, -1)).T
            W = X.T @ X; S = W / n
            # null costs by enumeration of orders
            full, anc, par = An.null_costs(S)
            bf = math.inf; ba = np.full((d, d), math.inf); bp = np.full((d, d), math.inf)
            for o in itertools.permutations(range(d)):
                pos = {k: x for x, k in enumerate(o)}
                tot = sum(_resid(S, k, o[:x]) for x, k in enumerate(o)); bf = min(bf, tot)
                for i in range(d):
                    for j in range(d):
                        if i == j:
                            continue
                        if pos[j] < pos[i]:
                            ba[i, j] = min(ba[i, j], tot)
                        bp[i, j] = min(bp[i, j], tot - _resid(S, j, o[:pos[j]]) + _resid(S, j, [p for p in o[:pos[j]] if p != i]))
            m = ~np.eye(d, dtype=bool)
            errs["costs"] = max(errs["costs"], abs(full / bf - 1), np.abs(anc[m] / ba[m] - 1).max(), np.abs(par[m] / bp[m] - 1).max())
            # numerators
            liw = An.logm_iw(W, n, float(d + 1), 1.0); errs["iw"] = max(errs["iw"], abs(liw - _brute_log_iw(X, d + 1.0, 1.0)))
            lom = An.logm_order(W, n, orders, 1.0, 1.0); errs["om"] = max(errs["om"], abs(lom - _brute_log_om(X, 1.0, 1.0)))
            # log E against likelihoods maximised order by order (scipy density at the fitted model)
            eM, eA, eP = An.log_e_all(W, n, orders, 1, 1.0, 1.0, float(d + 1), 1.0)
            supM = max(_order_mle_loglik(X, o) for o in itertools.permutations(range(d)))
            e = abs(eM - (liw - supM))
            for i, j in [(0, d - 1), (d - 1, 0), (1, 2)]:
                supA = max(_order_mle_loglik(X, o) for o in itertools.permutations(range(d)) if o.index(j) < o.index(i))
                supP = max(_order_mle_loglik(X, o, drop=(i, j)) for o in itertools.permutations(range(d)))
                e = max(e, abs(eA[i, j] - (liw - supA)), abs(eP[i, j] - (liw - supP)))
            errs["logE"] = max(errs["logE"], e)
        lines.append(f"d={d}: max rel err null costs {errs['costs']:.1e}; max abs err log m_IW {errs['iw']:.1e}, "
                     f"log m_OM {errs['om']:.1e}, log E (M, A, P) {errs['logE']:.1e}")
        worst = max(worst, *errs.values())
    ok = worst < 1e-6
    lines.append("PASS" if ok else "FAIL")
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "check_bruteforce.txt"), "w").write(
        "Algorithm 1 (certsim/ancestral.py, general d) against brute force: null costs by enumeration of all orders\n"
        "(ancestral and parent nulls), inverse-Wishart marginal by Chib's identity (scipy densities), order-mixture marginal\n"
        "by numerical integration over s of Gaussian column densities, log E against likelihoods maximised order by order\n"
        "(scipy multivariate normal at the fitted model). n = 9..14, random sparse DAG data.\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    return ok


# ---------------------------------------------------------------- workers (one configuration each, own process)
def chain_cov(d, w=0.8):
    M = np.zeros((d, d))
    for k in range(1, d):
        M[k, k - 1] = w
    A = np.linalg.inv(np.eye(d) - M)
    return A @ A.T


def w_anc(cfg):
    from certsim import ancestral as An
    d, num = cfg["d"], cfg["num"]
    rng = np.random.default_rng(1)
    Lc = np.linalg.cholesky(chain_cov(d))
    small = An.all_orders(3)
    An.log_e_all(np.eye(3) * 5, 5, small, num, 1., 1., 4., 1.)          # load compiled code
    An.run_path(np.random.default_rng(0), np.linalg.cholesky(chain_cov(3)), 10, small, num, 1., 1., 4., 1., 3., 0, 1, False, np.arange(3, 11))
    base = rss_mb()
    t0 = time.perf_counter()
    orders = An.all_orders(d) if num == 0 else small
    t_orders = time.perf_counter() - t0
    X = rng.normal(size=(1000, d)) @ Lc.T; W = X.T @ X
    nu = float(d + 1)
    per = tmin(lambda: An.log_e_all(W, 1000, orders, num, 1., 1., nu, 1.), budget=cfg.get("budget", 2.0))
    den = tmin(lambda: An.null_costs(W / 1000), budget=cfg.get("budget", 2.0))
    r = dict(per_update=per, null_costs=den, orders_build=t_orders)
    for N in (1000, 10000):
        if per * N < cfg.get("direct_max", 60.0):
            t0 = time.perf_counter()
            An.run_path(np.random.default_rng(2), Lc, N, orders, num, 1., 1., nu, 1., math.log(20), 0, 1, False, np.arange(d, N + 1))
            r[f"total_{N}"] = time.perf_counter() - t0; r[f"total_{N}_measured"] = True
        else:
            r[f"total_{N}"] = per * (N - d + 1); r[f"total_{N}_measured"] = False
    r["mem_mb"] = rss_mb() - base; r["rss_base_mb"] = base
    return r


def w_range(cfg):
    from certsim import range as R2, range3 as R3, comparators as C
    d, kind = cfg["d"], cfg["kind"]          # kind: 't4' (effect range) or 'sd23' (Strieder-Drton 2023, fixed n)
    rng = np.random.default_rng(3)
    Lc = np.linalg.cholesky(chain_cov(d))
    out = np.empty(7)
    S3 = chain_cov(3)
    R3.t4_d3(S3, 50, 0, 2, 0.05, 4.0, 1.0, out); R3.sd23_d3(S3, 0, 2, 50, 7.8, 6.0, out)
    base = rss_mb(); r = {}
    for N in (1000, 10000):
        X = rng.normal(size=(N, d)) @ Lc.T
        if d == 2:
            cs = np.cumsum(X[:, :, None] * X[:, None, :], 0); n = np.arange(1, N + 1)
            s11, s12, s22 = cs[:, 0, 0] / n, cs[:, 0, 1] / n, cs[:, 1, 1] / n
            fn = (lambda: R2.effect_range(n[2:], s11[2:], s12[2:], s22[2:])) if kind == "t4" else \
                 (lambda: C.sd23_set(n[2:], s11[2:], s12[2:], s22[2:]))
            t0 = time.perf_counter(); fn(); r[f"total_{N}"] = time.perf_counter() - t0
        else:
            c3, c2 = R3.CHI[0.05]
            def fn():
                W = np.zeros((3, 3))
                for t in range(N):
                    W += np.outer(X[t], X[t])
                    if t >= 3:
                        S = W / (t + 1)
                        if kind == "t4":
                            R3.t4_d3(S, t + 1, 0, 2, 0.05, 4.0, 1.0, out)
                        else:
                            R3.sd23_d3(S, 0, 2, t + 1, c3, c2, out)
            t0 = time.perf_counter(); fn(); r[f"total_{N}"] = time.perf_counter() - t0
        r[f"total_{N}_measured"] = True
    # one evaluation from the moments (the per-update cost once moments are kept)
    if d == 2:
        s = chain_cov(2)
        f1 = (lambda: R2.effect_range(1000, s[0, 0], s[0, 1], s[1, 1])) if kind == "t4" else (lambda: C.sd23_set(1000, s[0, 0], s[0, 1], s[1, 1]))
        S = np.cumsum(np.ones(10 ** 5)); v = np.full(10 ** 5, 1.0)
        fv = (lambda: R2.effect_range(S, v * s[0, 0], v * s[0, 1], v * s[1, 1])) if kind == "t4" else (lambda: C.sd23_set(S, v * s[0, 0], v * s[0, 1], v * s[1, 1]))
        r["per_update_scalar_call"] = tmin(f1, 1.0)
        r["per_update"] = tmin(fv, 1.0) / 10 ** 5           # vectorised over n (how a path is evaluated)
    else:
        S = chain_cov(3); c3, c2 = R3.CHI[0.05]
        f1 = (lambda: R3.t4_d3(S, 1000, 0, 2, 0.05, 4.0, 1.0, out)) if kind == "t4" else (lambda: R3.sd23_d3(S, 0, 2, 1000, c3, c2, out))
        r["per_update"] = tmin(f1, 1.0)
    r["mem_mb"] = rss_mb() - base; r["rss_base_mb"] = base
    return r


def w_range_d(cfg):
    """d >= 4: there is no range code in certsim; the plain-Python sketch sim_d3/general_d.py (level_set_d, the routine of the
    range algorithm) is timed at the Theorem 4 cut."""
    sys.path.insert(0, os.path.join(HERE, "..", "sim_d3"))
    from scipy.special import multigammaln
    import general_d as G
    d, n, alpha = cfg["d"], 1000, 0.05
    nu = d + 1

    def cut4(S):
        z = (nu + n) / 2
        lm = -n * d / 2 * math.log(math.pi) + multigammaln(z, d) - multigammaln(nu / 2, d) - z * np.linalg.slogdet(np.eye(d) + n * S)[1]
        return d / (2 * math.pi) * math.exp(2 / (n * d) * (math.log(1 / alpha) - lm) - 1)
    G.hw_q2(.1, .1, .1, 1., 1.)
    base = rss_mb()
    rng = np.random.default_rng(7)
    A = np.linalg.inv(np.eye(d) - 0.6 * np.tril(np.ones((d, d)), -1) / math.sqrt(d))
    ts = []
    for _ in range(cfg.get("reps", 10)):
        X = rng.normal(size=(n, d)) @ A.T; S = X.T @ X / n
        t0 = time.perf_counter(); c = cut4(S); G.level_set_d(S, 0, d - 1, c); ts.append(time.perf_counter() - t0)
    per = float(np.median(ts))
    return dict(per_update=per, per_update_min=float(min(ts)), total_1000=per * (1000 - d), total_1000_measured=False,
                total_10000=per * (10000 - d), total_10000_measured=False, mem_mb=rss_mb() - base, rss_base_mb=base)


def w_ratio(cfg):
    from certsim import ratio as RA
    N = cfg["n"]
    rng = np.random.default_rng(4)
    xk = rng.normal(size=N); xj = 0.7 * xk + rng.normal(size=N)
    RA.report(xj[:50], xk[:50], nmax_table=30_000_000)
    base = rss_mb()
    t0 = time.perf_counter(); RA.report(xj, xk, nmax_table=30_000_000); tot = time.perf_counter() - t0
    best = tot
    for _ in range(2 if tot < 5 else 0):
        t0 = time.perf_counter(); RA.report(xj, xk, nmax_table=30_000_000); best = min(best, time.perf_counter() - t0)
    return dict(total=best, per_update=best / N, mem_mb=rss_mb() - base, rss_base_mb=base)


def w_rank(cfg):
    from certsim import rank as RK
    N, mode = cfg["n"], cfg["mode"]
    rng = np.random.default_rng(5)
    xj, xk = rng.normal(size=N), rng.normal(size=N)        # independent Gaussian pair: null for both directions
    g = np.random.default_rng(6); lab, xi, ze, eta = g.uniform(size=(4, N))
    rk = np.empty(N, np.int64); rk[np.lexsort((lab, xk))] = np.arange(N)
    U = RK.seq_u(rk[:50], xi[:50])
    RK.exact_inf(xj[:50], U, xk[:50], eta, ze, 50, False, RK.LT, RK.MS, RK.AL, RK.D, RK.LW_D, RK.LW_H)
    RK.certify(xj[:50], xk[:50], rk[:50] * 0 + np.argsort(np.argsort(xk[:50])), xi, eta, ze, 1.0, math.log(40), 10, False, RK.LT, RK.MS, RK.AL, RK.D, RK.LW_D, RK.LW_H)
    base = rss_mb()
    if mode == "exact":
        U = RK.seq_u(rk, xi)
        t0 = time.perf_counter()
        v = RK.exact_inf(xj, U, xk, eta, ze, N, False, RK.LT, RK.MS, RK.AL, RK.D, RK.LW_D, RK.LW_H)
        r = dict(exact_sweep=time.perf_counter() - t0, log_inf=float(v[0]))
    else:   # the monitored certificate at every n from 10 (screen on candidate slopes, exact sweep when the screen passes)
        t0 = time.perf_counter()
        tc, nex = RK.certify(xj, xk, rk, xi, eta, ze, 1.0, math.log(40), 10, False, RK.LT, RK.MS, RK.AL, RK.D, RK.LW_D, RK.LW_H)
        tot = time.perf_counter() - t0
        r = dict(total=tot, per_update=tot / N, searches=int(nex), certified_at=int(tc))
    r["mem_mb"] = rss_mb() - base; r["rss_base_mb"] = base
    return r


# ---------------------------------------------------------------- table, slopes, machine
def _fmt_t(t, flag=False):
    if t is None or t != t:
        return "--"
    s = (f"{t * 1e9:.0f}\\,ns" if t < 1e-6 else f"{t * 1e6:.3g}\\,$\\mu$s" if t < 1e-3 else f"{t * 1e3:.3g}\\,ms" if t < 1 else f"{t:.3g}\\,s" if t < 600
         else f"{t / 60:.3g}\\,min" if t < 7200 else f"{t / 3600:.3g}\\,h" if t < 172800 else f"{t / 86400:.3g}\\,d")
    return s + ("$^\\dagger$" if flag else "")


def _fmt_m(m):
    return "$<$1\\,MB" if m < 1 else f"{m:.0f}\\,MB" if m < 1024 else f"{m / 1024:.2g}\\,GB"


def _slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return float(np.polyfit(x, y, 1)[0])


def table():
    R = [json.loads(l) for l in open(RES)]
    get = lambda **k: [r for r in R if all(r["cfg"].get(a) == b for a, b in k.items())]
    lines, sl = [], []
    def best(rs):   # repeated runs of one configuration: keep the least disturbed (minimum) figures
        out = {}
        for r in rs:
            o = out.setdefault(r["cfg"]["d"], dict(r))
            for k in ("per_update", "null_costs", "mem_mb", "total_1000", "total_10000"):
                o[k] = min(o[k], r[k])
        return out
    iw, om = best(get(m="anc", num=1)), best(get(m="anc", num=0))
    both = [r for r in get(m="anc") if r["total_10000_measured"] and r["cfg"]["d"] >= 6]
    if both:
        q = [r["total_10000"] / (r["per_update"] * (10000 - r["cfg"]["d"] + 1)) for r in both]
        sl.append(f"Measured streaming totals / (minimum per-update time x updates), d >= 6 where both exist: median {np.median(q):.2f}, "
                  f"range {min(q):.2f} to {max(q):.2f} (load on the shared machine); the extrapolated totals are optimistic by about this factor")
    # slopes
    D = [d for d in sorted(iw) if d >= 8]
    if len(D) >= 3:
        t = [iw[d]["per_update"] for d in D]
        sl.append(f"Algorithm 1, inverse Wishart, d = {D[0]}..{D[-1]}: slope of log time on log(d^3 2^d) = "
                  f"{_slope([d ** 3 * 2 ** d for d in D], t):.3f} (1 = stated order); on log(2^d) alone = {_slope([2 ** d for d in D], t):.3f}; "
                  f"time ratio per added node at the largest d: {t[-1] / t[-2]:.2f} (2(1+1/d)^3 = {2 * (1 + 1 / D[-2]) ** 3:.2f})")
        y = np.log(t) - np.array(D) * math.log(2)
        p = float(np.polyfit(np.log(D), y, 1)[0])
        sl.append(f"   fitted time = C d^p 2^d over d = {D[0]}..{D[-1]}: p = {p:.2f} (the d^3 bound of the Cholesky factors is not reached; "
                  "the O(d^2 2^d) claim loops and the small subsets dominate at these d)")
        tn = [iw[d]["null_costs"] for d in D]
        sl.append(f"   denominator alone (null_costs, subset recursions): slope on log(d^3 2^d) = {_slope([d ** 3 * 2 ** d for d in D], tn):.3f}")
    D = [d for d in sorted(om) if d >= 6]
    if len(D) >= 3:
        t = [om[d]["per_update"] for d in D]
        sl.append(f"Algorithm 1, order mixture, d = {D[0]}..{D[-1]}: slope of log time on log(d!) = {_slope([math.factorial(d) for d in D], t):.3f}; "
                  f"on log(d! d^4) = {_slope([math.factorial(d) * d ** 4 for d in D], t):.3f} (1 = d! orders, O(d^4) Cholesky work per order "
                  f"in the implementation); ratio per added node at the largest d: {t[-1] / t[-2]:.1f} ((d+1)(1+1/d)^4 = {D[-1] * (1 + 1 / D[-2]) ** 4:.1f})")
    ex = sorted(get(m="rank", mode="exact"), key=lambda r: r["cfg"]["n"])
    N = [r["cfg"]["n"] for r in ex if r["cfg"]["n"] >= 2000]
    if len(N) >= 3:
        t = [r["exact_sweep"] for r in ex if r["cfg"]["n"] >= 2000]
        sl.append(f"Rank certificate, exact sweep, n = {N[0]}..{N[-1]}: slope of log time on log n = {_slope(N, t):.3f} "
                  f"(n^2 log n gives about {_slope(N, [n * n * math.log(n) for n in N]):.2f}); on log(n^2 log n) = {_slope([n * n * math.log(n) for n in N], t):.3f}")
    st = sorted(get(m="rank", mode="stream"), key=lambda r: r["cfg"]["n"])
    if len(st) >= 2:
        sl.append(f"Rank certificate, monitored at every n (screen on >= 14 candidate slopes, O(n) per candidate per update): "
                  f"slope of total time on log n = {_slope([r['cfg']['n'] for r in st], [r['total'] for r in st]):.3f} (2 = quadratic total); "
                  "exact searches " + ", ".join(f"{r['searches']} at n={r['cfg']['n']}" for r in st))
    ra = sorted(get(m="ratio"), key=lambda r: r["cfg"]["n"])
    if len(ra) >= 2:
        tots = ", ".join(f"{r['total']:.3g} s at n={r['cfg']['n']}" for r in ra)
        sl.append(f"Variance-ratio report: total time {tots}; "
                  f"per update from the increment 1e5 -> 1e6: {(ra[-1]['total'] - ra[-2]['total']) / (ra[-1]['cfg']['n'] - ra[-2]['cfg']['n']) * 1e9:.0f} ns "
                  "(constant per update; the small-n totals are dominated by loading the boundary tables)")
    under = lambda T: max([d for d in T if T[d]["per_update"] < 1.0], default=None)
    sl.append(f"Largest d under 1 s per update: inverse Wishart d = {under(iw)}, order mixture d = {under(om)}")
    loads = [r[k] for r in R for k in ("load1_start", "load1_end")]
    # table: panel (a) Algorithm 1 by d, panel (b) the other procedures
    ft = lambda r, N: _fmt_t(r[f"total_{N}"], not r[f"total_{N}_measured"]) if r else "--"
    T = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{3pt}",
         r"\caption{Wall-clock time and peak working memory (above the interpreter) on one core of an Intel Core Ultra 9 185H "
         r"shared with other jobs. (a) Algorithm~\ref{alg:cert}, all $d(d-1)$ claims, per observation update and in total for "
         r"monitoring at every $n$, with the inverse-Wishart (IW) and the order-mixture (OM) numerator. (b) Other procedures; "
         r"the Strieder--Drton set is a fixed-$n$ set, its totals recompute it at every $n$; range at $d\ge4$: plain-Python sketch of Algorithm~\ref{alg:range}, not optimised; rank, monitored: mean time per update up to $10^4$ on null data (no exact sweep triggered); rank, one exact sweep: cost of an update at which the screen passes. Per-update times are minima over "
         r"repeated blocks. $^\dagger$Extrapolated as time per update times number of updates; where both exist, measured "
         r"totals were up to two to three times larger under the load.}",
         r"\label{tab:scaling}",
         r"\begin{tabular}{rllllllll}", r"\multicolumn{9}{l}{(a) Algorithm~\ref{alg:cert}} \\", r"\toprule",
         r" & \multicolumn{2}{c}{Per update} & \multicolumn{2}{c}{Total to $n=10^3$} & \multicolumn{2}{c}{Total to $n=10^4$} & \multicolumn{2}{c}{Memory} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"$d$ & IW & OM & IW & OM & IW & OM & IW & OM \\", r"\midrule"]
    for d in sorted(set(iw) | set(om)):
        if d > 12 and d % 2 and d != max(iw):   # all d up to 12, then even d and the largest
            continue
        a, b = iw.get(d), om.get(d)
        T.append(f"{d} & {_fmt_t(a['per_update']) if a else '--'} & {_fmt_t(b['per_update']) if b else '--'} & {ft(a, 1000)} & {ft(b, 1000)} & "
                 f"{ft(a, 10000)} & {ft(b, 10000)} & {_fmt_m(a['mem_mb']) if a else '--'} & {_fmt_m(b['mem_mb']) if b else '--'} \\\\")
    T += [r"\bottomrule", r"\end{tabular}", r"", r"\medskip", r"\begin{tabular}{llllll}", r"\multicolumn{6}{l}{(b) Other procedures} \\", r"\toprule",
          r"Procedure & Size & Per update & $n=10^3$ & $n=10^4$ & Memory \\", r"\midrule"]
    def row(name, size, per, t3, t4, mem):
        T.append(f"{name} & {size} & {per} & {t3} & {t4} & {mem} \\\\")
    for d in (2, 3):
        for r in get(m="range", kind="t4", d=d):
            row("Range", f"$d={d}$", _fmt_t(r["per_update"]), ft(r, 1000), ft(r, 10000), _fmt_m(r["mem_mb"]))
    for r in sorted(get(m="range_d"), key=lambda r: r["cfg"]["d"]):
        row("Range (sketch)", f"$d={r['cfg']['d']}$", _fmt_t(r["per_update"]), ft(r, 1000), ft(r, 10000), _fmt_m(r["mem_mb"]))
    for d in (2, 3):
        for r in get(m="range", kind="sd23", d=d):
            row("Strieder--Drton", f"$d={d}$", _fmt_t(r["per_update"]), ft(r, 1000), ft(r, 10000), _fmt_m(r["mem_mb"]))
    byn = {r["cfg"]["n"]: r for r in ra}
    if all(k in byn for k in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6)):
        inc = (byn[10 ** 6]["total"] - byn[10 ** 5]["total"]) / (9 * 10 ** 5)
        row("Ratio report", "$d=2$", _fmt_t(inc), _fmt_t(byn[1000]["total"]), _fmt_t(byn[10000]["total"]), _fmt_m(max(r["mem_mb"] for r in ra)))
    sb = {r["cfg"]["n"]: r for r in st}
    if 1000 in sb and 10000 in sb:
        row("Rank, monitored", "$d=2$", _fmt_t(sb[10000]["per_update"]), _fmt_t(sb[1000]["total"]),
            _fmt_t(sb[10000]["total"]), _fmt_m(max(r["mem_mb"] for r in st)))
    for r in ex:
        if r["cfg"]["n"] in (1000, 10000, 20000):
            row("Rank, one exact sweep", f"$n={r['cfg']['n']}$", _fmt_t(r["exact_sweep"]), "--", "--", _fmt_m(r["mem_mb"]))
    T += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, "table_scaling.tex"), "w").write("\n".join(T) + "\n")
    cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    import numba, scipy
    mach = (f"CPU {cpu}, {os.cpu_count()} logical cores, one thread per process (OMP/OPENBLAS/MKL/NUMBA threads = 1), nice 19, pinned by taskset to logical CPUs 0-11 (the performance cores; 12-21 are efficiency cores)\n"
            f"{platform.system()} {platform.release()}, Python {platform.python_version()}, numpy {np.__version__}, numba {numba.__version__}, scipy {scipy.__version__}\n"
            f"1-minute load average at worker start/end: min {min(loads):.1f}, median {np.median(loads):.1f}, max {max(loads):.1f} "
            f"(shared laptop: other jobs running; per-update times are minima over repeated blocks)\n"
            f"Interpreter baseline resident set after imports: {min(r['rss_base_mb'] for r in R):.0f} to {max(r['rss_base_mb'] for r in R):.0f} MB\n")
    open(os.path.join(OUT, "machine.txt"), "w").write(mach)
    open(os.path.join(OUT, "slopes.txt"), "w").write("\n".join(sl) + "\n")
    print(mach); print("\n".join(sl)); print("\n".join(T))


WORKERS = dict(anc=w_anc, range=w_range, range_d=w_range_d, ratio=w_ratio, rank=w_rank)


def worker(cfg):
    la0 = os.getloadavg()[0]; c0 = time.process_time()
    r = WORKERS[cfg["m"]](cfg)
    r.update(cfg=cfg, load1_start=la0, load1_end=os.getloadavg()[0], cpu_s=time.process_time() - c0)
    print("RESULT " + json.dumps(r))


def launch(cfg, timeout=900):
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "worker", json.dumps(cfg)], capture_output=True, text=True, timeout=timeout)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if not line:
        print("FAILED", cfg, p.stderr[-2000:]); return None
    r = json.loads(line[0][7:]); r["wall_worker"] = time.time() - t0
    with open(RES, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r), flush=True)
    return r


def run(which):
    os.makedirs(OUT, exist_ok=True)
    T0 = time.time()
    if "anc" in which:
        for d in range(3, 31):                    # inverse-Wishart numerator, until one update takes over ~3 s
            r = launch(dict(m="anc", num=1, d=d))
            if r is None or r["per_update"] > 3.0 or time.time() - T0 > 1500:
                break
        for d in range(3, 12):                    # order mixture, until one update takes over ~3 s
            r = launch(dict(m="anc", num=0, d=d, budget=3.0))
            if r is None or r["per_update"] > 3.0 or time.time() - T0 > 2400:
                break
    if "range" in which:
        for kind in ("t4", "sd23"):
            for d in (2, 3):
                launch(dict(m="range", kind=kind, d=d))
        for d, reps in ((4, 20), (5, 5)):
            launch(dict(m="range_d", d=d, reps=reps))
    if "ratio" in which:
        for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
            launch(dict(m="ratio", n=n))
    if "rank" in which:
        for n in (500, 1000, 2000, 5000, 10000, 20000):
            launch(dict(m="rank", mode="exact", n=n), timeout=1800)
        for n in (1000, 10000, 20000):
            launch(dict(m="rank", mode="stream", n=n), timeout=2400)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "check":
        sys.exit(0 if check() else 1)
    elif a == "worker":
        worker(json.loads(sys.argv[2]))
    elif a == "run":
        run(sys.argv[2:] or ["anc", "range", "ratio", "rank"])
    elif a == "table":
        table()
