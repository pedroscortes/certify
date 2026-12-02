"""Experiments (i) to (iv) and (vi), plus the fixed-n level of the comparators and a check of numbers quoted in the text."""
import math, time
import numpy as np
from numba import njit
from scipy.stats import beta, chi2
from . import certificate as C, comparators as Q, config as cfg
from .range import effect_range, diameter, covers

PSI = lambda scale: np.array([scale**2, 0.0, scale**2])
THR = math.log(1 / cfg.ALPHA)


def rng_for(exp, cell, shard=0):
    return np.random.default_rng(np.random.SeedSequence(cfg.ROOT, spawn_key=(cfg.EXP_ID[exp], cell, shard)))


def binom_ci(k, n, level=0.95):
    q = (1 - level) / 2
    return (0.0 if k == 0 else float(beta.ppf(q, k, n - k + 1))), (1.0 if k == n else float(beta.ppf(1 - q, k + 1, n - k)))


# ---------------------------------------------------------------- (i)
@njit(cache=True)
def _path_i(rng, l11, l21, l22, nmax, psi, nu, eta, thr, n0a, n0b, c1, c2, cut_b):
    """One path, every n. First times (0 = never) of: 0,1 certificate jk, kj; 2,3 SD23 from n0a; 4,5 SD23 from n0b;
    6,7 fixed-n size-0.05 cut from n0a; 8,9 SFHD21 from n0a; 10,11 SD23 at n = nmax only;
    12,13 and 14,15 likelihood-ratio cut 2 log(1/alpha) from n0a and from n0b."""
    out = np.zeros(16, dtype=np.int64)
    T11 = T12 = T22 = 0.0
    w1 = w2 = -math.inf
    for n in range(1, nmax + 1):
        z1 = rng.standard_normal(); z2 = rng.standard_normal()
        x = l11 * z1; y = l21 * z1 + l22 * z2
        T11 += x * x; T12 += x * y; T22 += y * y
        s11, s12, s22 = T11 / n, T12 / n, T22 / n
        lm = C.log_marginal(n, s11, s12, s22, psi[0], psi[1], psi[2], nu)
        if out[0] == 0:
            r = C.decide(n, s11, s12, s22, lm, eta, thr, 200, 0.0, w1); w1 = r[6]
            if r[2]: out[0] = n
        if out[1] == 0:
            r = C.decide(n, s22, s12, s11, lm, eta, thr, 200, 0.0, w2); w2 = r[6]
            if r[2]: out[1] = n
        if n >= n0a:
            d = Q.lr_direction(n, s11, s12, s22)                       # > 0 favours 1 -> 2
            qf = s11 + s22 - s12 * s12 / s11; qr = s11 + s22 - s12 * s12 / s22
            iso = 2 * n * math.log((s11 + s22) / min(qf, qr))           # psi = 0 in the other graph
            f, g = d > c1 and iso > c2, -d > c1 and iso > c2
            if f and out[2] == 0: out[2] = n
            if g and out[3] == 0: out[3] = n
            if n >= n0b:
                if f and out[4] == 0: out[4] = n
                if g and out[5] == 0: out[5] = n
            cw = 2 * thr
            if d > cw and out[12] == 0: out[12] = n
            if -d > cw and out[13] == 0: out[13] = n
            if n >= n0b and d > cw and out[14] == 0: out[14] = n
            if n >= n0b and -d > cw and out[15] == 0: out[15] = n
            if d > cut_b and out[6] == 0: out[6] = n
            if -d > cut_b and out[7] == 0: out[7] = n
            det = s11 * s22 - s12 * s12
            if det > 0:
                q0 = 2 * math.sqrt(det)
                kf, kr = 2 * n * math.log(qf / q0), 2 * n * math.log(qr / q0)
                if out[8] == 0 and kr > c1 and kf <= c2: out[8] = n
                if out[9] == 0 and kf > c1 and kr <= c2: out[9] = n
            if n == nmax:
                if f: out[10] = n
                if g: out[11] = n
    return out


def exp_i(c, shard=0):
    rows, raw = [], {}
    c1, c2, cb = chi2.ppf(.95, 1), chi2.ppf(.95, 2), chi2.ppf(.90, 1)
    s0, s1 = c["starts"]
    names = ["certificate, every n", f"SD23, every n>={s0}", f"SD23, every n>={s1}", f"LR cut 2.706, every n>={s0}", f"SFHD21, every n>={s0}",
             "SD23 at n=nmax only", f"LR cut 2log(1/alpha), every n>={s0}", f"LR cut 2log(1/alpha), every n>={s1}"]
    for ci, (a, nmax, R) in enumerate(c["cells"]):
        rng = rng_for("i", ci, shard); l = C.chol(C.sigma_reversed(a))
        o = np.array([_path_i(rng, *l, nmax, PSI(c["psi_scale"]), cfg.NU, cfg.ETA, THR, s0, s1, c1, c2, cb) for _ in range(R)])
        raw[f"a{a}"] = o
        for m, nm in enumerate(names):
            jk, kj = o[:, 2 * m] > 0, o[:, 2 * m + 1] > 0
            false = (jk | kj) if a == 0 else jk
            first_false = (jk | kj) if a == 0 else jk & (~kj | (o[:, 2 * m] < o[:, 2 * m + 1]))
            k = int(false.sum())
            # mean time of the right claim, censored at nmax
            t = np.where(kj, o[:, 2 * m + 1], nmax) if a else np.full(R, np.nan)
            rows.append(dict(a=a, method=nm, R=R, nmax=nmax, false=k / R, lo=binom_ci(k, R)[0], hi=binom_ci(k, R)[1], false_first=first_false.mean(),
                             right=np.nan if a == 0 else (kj & ~jk).mean(), undecided=(~jk & ~kj).mean(), both=(jk & kj).mean(), mean_time_right_cens=t.mean()))
    return rows, raw


# ---------------------------------------------------------------- (ii), (vi)
def exp_ii(c, shard=0):
    rows, raw, ci = [], {}, 0
    for m in c["mismatch"]:
        for b in c["b"]:
            ci += 1
            if m != 1.0 and b < c["skip_mismatch_below"]:
                continue
            R = c["R"][b]; t0 = time.time()
            o = C.run_paths(rng_for("ii", ci, shard), R, *C.chol(C.sigma_forward(b)), c["cap"], True, PSI(m), cfg.NU, cfg.ETA, THR)
            tau = np.where(o.max(1) == 0, c["cap"], o.max(1)).astype(float); raw[f"m{m:.3f}_b{b}"] = o
            lb = THR / float(C.K_forward(b)); se = tau.std(ddof=1) / R**.5
            rows.append(dict(b=b, mismatch=round(m, 3), R=R, mean=tau.mean(), se=se, cv=tau.std(ddof=1) / tau.mean(), median=np.median(tau), q90=np.quantile(tau, .9),
                             lower_bound=lb, ratio=tau.mean() / lb, ratio_se=se / lb, wrong=(o[:, 1] > 0).mean(), capped=(o.max(1) == 0).sum(), us_per_step=1e6 * (time.time() - t0) / tau.sum()))
    return rows, raw


def exp_vi(rows_ii):
    """In the two-node equal-variance model K is a strictly increasing function of |b|, so any rank criterion ties.
    The parametric predictors are compared: E tau = c / K, c / b^4, and free exponents, by log-scale residuals."""
    r = [x for x in rows_ii if x["mismatch"] == 1.0]
    b = np.array([x["b"] for x in r]); y = np.log([x["mean"] for x in r]); K = C.K_forward(b); out = []
    for nm, x, fixed in (("c/K", -np.log(K), True), ("c/b^4", -4 * np.log(b), True), ("c/K^p", -np.log(K), False), ("c/|b|^p", -np.log(b), False)):
        for lab, sel in (("all b", b > 0), ("b<=0.5", b <= .5)):
            X = x[sel]; Y = y[sel]
            p = 1.0 if fixed else np.polyfit(X, Y, 1)[0]
            res = Y - p * X; res = res - res.mean()
            out.append(dict(predictor=nm, range=lab, exponent=p, rmse_log=float(np.sqrt((res**2).mean())), max_abs_log=float(np.abs(res).max())))
    return out


def exp_vi_unequal(raw_iv, n_cens):
    """With unequal variances |b| and the separation inf_R KL(Sigma || rival) = log(Q_r / (2 sqrt(det Sigma))) differ.
    Spearman correlation of each with the censored median time of the claim j -> k over the cells where the median is observed."""
    from scipy.stats import spearmanr
    B, K, T = [], [], []
    for key, o in raw_iv.items():
        b, r = (float(x[1:]) for x in key.split("_"))
        t = np.median(np.where(o[:, 0] > 0, o[:, 0], 10**9))
        if b > 0 and t <= n_cens:
            S = C.sigma_forward(b, 1.0, r); B.append(b); T.append(t)
            K.append(math.log((S[0, 0] + S[1, 1] - S[0, 1]**2 / S[1, 1]) / (2 * math.sqrt(np.linalg.det(S)))))
    return [dict(cells=len(T), spearman_b=spearmanr(B, T)[0], spearman_K=spearmanr(K, T)[0],
                 max_ratio_T_at_equal_b=max(max(np.array(T)[np.array(B) == b]) / min(np.array(T)[np.array(B) == b]) for b in set(B)))]


# ---------------------------------------------------------------- fixed-n level of the comparators
def _swap(S):
    return S[2], S[1], S[0], S[3]


def exp_level(c, shard=0):
    rows, ci = [], 0
    for n in c["n"]:
        for h in c["h"]:
            for truth in ("reversed", "forward"):
                ci += 1
                if h == 0 and truth == "forward":
                    continue
                rng = rng_for("level", ci, shard); e = h * n**-.25; R = c["R"]
                S = Q.wishart(rng, n, (C.sigma_reversed if truth == "reversed" else C.sigma_forward)(e), R); s = S[:3]
                psi = 0.0 if truth == "reversed" else e
                d = Q.lr_direction_v(n, *s)
                wrong = (lambda cut: np.abs(d) > cut) if h == 0 else ((lambda cut: d > cut) if truth == "reversed" else (lambda cut: -d > cut))
                iso = 2 * n * np.log((s[0] + s[2]) / np.minimum(s[0] + s[2] - s[1]**2 / s[0], s[0] + s[2] - s[1]**2 / s[2])) > chi2.ppf(.95, 2)
                k = n // 2
                S0 = Q.wishart(rng, k, (C.sigma_reversed if truth == "reversed" else C.sigma_forward)(e), R)
                S1 = Q.wishart(rng, n - k, (C.sigma_reversed if truth == "reversed" else C.sigma_forward)(e), R)
                cov = lambda t: 1 - covers(psi, *t).mean()
                w = Q.learn_then_wald(n, *s)
                rows.append(dict(n=n, h=h, truth=truth, R=R, dir_sd23=float((wrong(chi2.ppf(.95, 1)) & iso).mean()), dir_cut2706=float(wrong(chi2.ppf(.9, 1)).mean()),
                                 dir_cut5412=float(wrong(5.4119).mean()),
                                 miss_sd23=cov(Q.sd23_set(n, *s)), miss_sfhd21=cov(Q.sfhd21_set(n, *S)), miss_split=cov(Q.split_ui_set(k, S0[:3], S1[:3])),
                                 miss_range=cov(effect_range(n, *S)), miss_wald=float(1 - covers(psi, *w).mean())))
    return rows, {}


# ---------------------------------------------------------------- (iii)
def exp_iii(c, shard=0):
    rows, ci = [], 0
    for n in c["n"]:
        for h in c["h"]:
            for truth in ("forward", "reversed"):
                ci += 1
                if h == 0 and truth == "reversed":
                    continue
                rng = rng_for("iii", ci, shard); e = h * n**-.25; Sig = (C.sigma_forward if truth == "forward" else C.sigma_reversed)(e); R = c["R"]
                S0, S1 = Q.wishart(rng, n // 2, Sig, R), Q.wishart(rng, n - n // 2, Sig, R)
                k = n // 2
                s = tuple((k * u + (n - k) * v) / n for u, v in zip(S0[:3], S1[:3])); S = (*s, s[0] * s[2] - s[1]**2); Sw = _swap(S)
                psi = e if truth == "forward" else 0.0
                # right: 1->2 if forward, 2->1 if reversed; at h = 0 every claim is wrong
                sets = {"range": (effect_range(n, *S), effect_range(n, *Sw)), "SD23": (Q.sd23_set(n, *s), Q.sd23_set(n, *Sw[:3])),
                        "SFHD21": (Q.sfhd21_set(n, *S), Q.sfhd21_set(n, *Sw)),
                        "split UI": (Q.split_ui_set(k, S0[:3], S1[:3]), Q.split_ui_set(k, _swap(S0)[:3], _swap(S1)[:3])),
                        "learn+Wald": (Q.learn_then_wald(n, *s), Q.learn_then_wald(n, *Sw[:3]))}
                for nm, (A, B) in sets.items():
                    f, g = Q.decisions((A, B))
                    _row(rows, n, h, truth, nm, R, f, g, width=diameter(*A).mean(), width_se=diameter(*A).std() / R**.5, nonzero=np.where(np.isnan(A[0]), 0, A[1] - A[0]).mean(),
                         zero=A[2].mean(), miss=float(1 - covers(psi, *A).mean()))
                d = Q.lr_direction_v(n, *s)
                for cut in (2.7055, 5.4119):
                    _row(rows, n, h, truth, f"LR cut {cut:.2f}", R, d > cut, -d > cut)
                Rp = c["Rpath"][n]
                o = C.run_paths(rng, Rp, *C.chol(Sig), n, False, PSI(1.0), cfg.NU, cfg.ETA, THR)
                _row(rows, n, h, truth, "certificate, monitored to n", Rp, o[:, 0] > 0, o[:, 1] > 0)
    return rows, {}


def _row(rows, n, h, truth, nm, R, f, g, **kw):
    right, wrong = (f, g) if truth == "forward" else (g, f)
    if h == 0:
        right, wrong = np.zeros_like(f), f | g
    rows.append(dict(n=n, h=h, truth=truth, method=nm, R=R, right=float((right & ~wrong).mean()), wrong=float((wrong & ~right).mean()),
                     undecided=float((~f & ~g).mean()), both=float((f & g).mean()), **kw))


# ---------------------------------------------------------------- (iv)
def exp_iv(c, shard=0):
    rows, raw, ci = [], {}, 0
    cells = [(b, r) for b in c["b"] for r in c["r"]] + list(c["eq"])
    for b, r in cells:
        ci += 1; nmax = max(c["n"])
        Sig = C.sigma_forward(b, 1.0, r)
        o = C.run_paths(rng_for("iv", ci, shard), c["R"], *C.chol(Sig), nmax, False, PSI(1.0), cfg.NU, cfg.ETA, THR); raw[f"b{b}_r{r}"] = o
        eq = abs(r - (b * b + r) ** 2) < 1e-12 and b > 0
        for n in c["n"]:
            f, g = (o[:, 0] > 0) & (o[:, 0] <= n), (o[:, 1] > 0) & (o[:, 1] <= n)
            ff = f & (~g | (o[:, 0] < o[:, 1])); gg = g & (~f | (o[:, 1] < o[:, 0]))
            rows.append(dict(b=b, r=r, n=n, R=c["R"], ev_equivalent=eq, right=(f & ~g).mean(), wrong=(g & ~f).mean(), undecided=(~f & ~g).mean(), both=(f & g).mean(),
                             first_right=ff.mean(), first_wrong=gg.mean()))
    return rows, raw


# ---------------------------------------------------------------- numbers quoted in the text
def exp_claims(c, shard=0):
    rows = []
    for ci, n in enumerate(c["n"]):
        rng = rng_for("claims", ci, shard); cov = {}
        for h in np.linspace(0.02, 2.4, 25):
            b = h * n**-.25
            cov[h] = covers(b, *Q.learn_then_wald(n, *Q.wishart(rng, n, C.sigma_forward(b), c["R"])[:3])).mean()
        rows.append(dict(what="learn+Wald min coverage over h in (0,2.4]", n=n, value=min(cov.values())))
        b = 0.1
        rows.append(dict(what="learn+Wald coverage at b=0.1", n=n, value=covers(b, *Q.learn_then_wald(n, *Q.wishart(rng, n, C.sigma_forward(b), c["R"])[:3])).mean()))
        w = [diameter(*effect_range(n, *Q.wishart(rng, n, C.sigma_forward(h * n**-.25), c["Rw"]))).mean() for h in np.geomspace(.15, 8, 40)]
        rows.append(dict(what="range worst mean width", n=n, value=max(w)))
        rows.append(dict(what="lower bound", n=n, value=.5 * .9**1.5 * n**-.25)); rows.append(dict(what="Wald length", n=n, value=3.92 * n**-.5))
        rows.append(dict(what="lower bound applies (n >= c^2/(c-1)^4 at c=2)", n=n, value=n >= 4))
        for b in (0.3, 0.5, 1.0):
            S = Q.wishart(rng, n, C.sigma_forward(b), c["Rw"]); wl = Q.learn_then_wald(n, *S[:3])
            rows.append(dict(what=f"range width / Wald width, b={b}", n=n, value=diameter(*effect_range(n, *S)).mean() / np.nanmean(wl[1] - wl[0])))
    return rows, {}
