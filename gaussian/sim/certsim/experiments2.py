"""Kernels and summaries for the Section 8 design (design.py). One kernel call simulates one block of R replicates of one
cell with one generator and returns a raw array; one summary call turns the concatenated raw array of a cell into a row.
Kernels: thmE (times and level of the Theorem E test), reportA (Theorem A report), robust (level of the corrected rule),
anc (ancestral certificate, d = 3), range_fixed and range_paths (T4 for d = 2, 3), rank (rank certificate)."""
import math
import numpy as np
from scipy.stats import beta as _beta
from . import ratio as Rt, ancestral as An, range3 as R3, rank as K
from .range import effect_range

ALPHA = 0.05


def ci(k, n, level=0.95):
    q = (1 - level) / 2
    return (0.0 if k == 0 else float(_beta.ppf(q, k, n - k + 1))), (1.0 if k == n else float(_beta.ppf(1 - q, k + 1, n - k)))


def _seed(rng):
    return int(rng.integers(1, 2**31 - 1))


# ---------------------------------------------------------------- Theorem E
_TAB = {}


def _tab(alpha):
    if alpha not in _TAB:
        _TAB[alpha] = Rt.CTable(alpha)
    return _TAB[alpha]


def thmE_truth(c):
    """Cholesky factor (order j, k) of the cell's truth: 'fwd' (b, ratio) X_j = e_j, X_k = b X_j + e_k; 'rev' (a, A, s)."""
    if c["truth"] == "fwd":
        b, r = c["b"], c.get("ratio", 1.0)
        S = np.array([[1.0, b], [b, b * b + r]])
    else:   # reversed: X_k ~ N(0, q), X_j = a X_k + N(0, w), A = q / w
        a, A = c["a"], c["A"]; w = 1.0; q = A * w
        S = np.array([[a * a * q + w, a * q], [a * q, q]])
    L = np.linalg.cholesky(S * c.get("scale", 1.0) ** 2)
    return L[0, 0], L[1, 0], L[1, 1]


def k_thmE(c, rng, R):
    al, eta, etap = ALPHA, 0.1, 0.2
    t = _tab(etap * al)
    gate = Rt.GATE_J if c.get("gate", "J") == "J" else Rt.GATE_K
    return Rt.run_E_paths(rng, R, *thmE_truth(c), c["nmax"], c.get("centre", False), gate, Rt.M0, *t.arrays, al, eta, etap,
                          0 if c["mode"] == "time" else 1)


def s_thmE(c, o):
    R = len(o); row = dict(R=R)
    if c["mode"] == "time":
        tau = np.where(o[:, 4] > 0, o[:, 4], c["nmax"]).astype(float)
        K = Rt.K_E(c["b"]) if c.get("ratio", 1.0) == 1.0 else math.nan
        row.update(mean_gated=tau.mean(), se=tau.std(ddof=1) / R**.5, K_mean=K * tau.mean(), K_se=K * tau.std(ddof=1) / R**.5,
                   lower_bound=math.log(1 / ALPHA) / K if K == K else math.nan, mean_ungated=np.where(o[:, 0] > 0, o[:, 0], c["nmax"]).mean(),
                   gate_time=o[:, 2].mean(), branch2=(o[:, 3] == 2).mean(), capped=int((o[:, 4] == 0).sum()), wrong_ungated=(o[:, 1] > 0).mean(),
                   steps=int(o[:, 6].sum()))
    else:
        wrong = (o[:, 4] > 0) if c["truth"] == "rev" and c["a"] != 0 else ((o[:, 4] > 0) | (o[:, 5] > 0))
        k = int(wrong.sum()); lo, hi = ci(k, R)
        row.update(error=k / R, lo=lo, hi=hi, ungated_jk=(o[:, 0] > 0).mean(), gate_open=(o[:, 2] > 0).mean(), steps=int(o[:, 6].sum()))
    return row


# ---------------------------------------------------------------- Theorem A report
RS = np.array([1.0, 1.1, 1.25, 1.5, 2.0, 2.5])


def k_reportA(c, rng, R):
    """Per path: ever flags (len(RS) x 6), final displayed bounds (4), gate time. Unknown mean (centred)."""
    L = np.array(thmE_truth(c)); n = c["nmax"]
    ta, td = _tab(ALPHA), _tab(ALPHA / 4)
    out = np.zeros((R, RS.size * 6 + 5))
    cps = np.array([n], dtype=np.int64)
    for r in range(R):
        z = rng.standard_normal((n, 2))
        xj = L[0] * z[:, 0] + 3.0; xk = L[1] * z[:, 0] + L[2] * z[:, 1] - 1.0
        st = np.zeros((1, RS.size), dtype=np.int64); ev = np.zeros((RS.size, 6), dtype=np.int64); bd = np.zeros((1, 4)); fi = np.zeros(1, dtype=np.int64)
        Rt.report_path(xj, xk, RS, True, Rt.M0, *ta.arrays, *td.arrays, math.log(1 / ALPHA), cps, st, ev, bd, fi)
        out[r, :RS.size * 6] = ev.ravel(); out[r, RS.size * 6:RS.size * 6 + 4] = bd[0]; out[r, -1] = fi[0]
    return out


def s_reportA(c, o):
    L = np.array(thmE_truth(c)); S = np.array([[L[0]**2, L[0] * L[1]], [L[0] * L[1], L[1]**2 + L[2]**2]])
    D = np.linalg.det(S); A, B = S[1, 1]**2 / D, S[0, 0]**2 / D
    kap = (1 / B) if c["truth"] == "fwd" else (1 / A)   # error-variance ratio child/parent of the truth's own model
    r0 = max(kap, 1 / kap)
    ev = o[:, :RS.size * 6].reshape(len(o), RS.size, 6); bd = o[:, RS.size * 6:RS.size * 6 + 4]
    true4 = np.array([A, 1 / A, B, 1 / B])
    sel = RS >= r0 - 1e-12
    noedge = c["truth"] == "fwd" and c["b"] == 0
    if noedge:
        wrong = np.maximum(ev[:, :, 0], ev[:, :, 1]).max(1)
    elif c["truth"] == "fwd":
        wrong = ev[:, sel, 1].max(1) if sel.any() else np.zeros(len(o))
    else:
        wrong = ev[:, sel, 0].max(1) if sel.any() else np.zeros(len(o))
    joint = (bd > true4 * (1 + 1e-12)).any(1)
    return dict(R=len(o), A=A, B=B, r0=r0, wrong_direction_at_r_ge_r0=wrong.mean(), joint_error_displayed=joint.mean(),
                gate_open=(o[:, -1] > 0).mean(), **{f"claim_jk_r{r:g}": ev[:, i, 0].mean() for i, r in enumerate(RS)},
                **{f"claim_kj_r{r:g}": ev[:, i, 1].mean() for i, r in enumerate(RS)})


# ---------------------------------------------------------------- robust bound (Theorem C, corrected default)
def k_robust(c, rng, R):
    lam, start = Rt.DEFAULTS[c["rule"]]
    yt = Rt.y_table(c.get("alpha", ALPHA))
    out = np.zeros(R, dtype=np.int64)
    Rt.robust_level_paths(_seed(rng), R, c["nmax"], Rt.LAWS.index(c["law_k"]), Rt.LAWS.index(c["law_e"]), start, lam, yt, out,
                          {"none": 0, "elliptical_t8": 1, "hetero": 2}[c.get("dep", "none")])
    return out[:, None]


def s_robust(c, o):
    k = int((o[:, 0] > 0).sum()); lo, hi = ci(k, len(o))
    return dict(R=len(o), level=k / len(o), lo=lo, hi=hi)


# ---------------------------------------------------------------- ancestral certificate, d = 3
def anc_model(c):
    return An.edges(3, *[tuple(e) for e in c["edges"]])


def k_anc(c, rng, R):
    M = anc_model(c); Lc = np.linalg.cholesky(An.model_cov(M)); nmax = c["nmax"]
    looks = np.arange(3, nmax + 1, dtype=np.int64)
    orders = An.all_orders(3); i, j = c.get("target", (0, 1))
    num = 0 if c.get("numerator", "order") == "order" else 1
    out = np.zeros((R, 20), dtype=np.int64)
    for r in range(R):
        tA, tP, tr = An.run_path(rng, Lc, nmax, orders, num, 1.0, 1.0, 4.0, 1.0, math.log(1 / ALPHA), i, j, c["mode"] == "time", looks)
        out[r, :9] = tA.ravel(); out[r, 9:18] = tP.ravel(); out[r, 18] = tr
    return out


def s_anc(c, o):
    M = anc_model(c); C = np.linalg.inv(np.eye(3) - M) != 0   # C[k, a]: path a -> k (or k = a)
    anc = C.T.copy(); np.fill_diagonal(anc, False)             # anc[a, k]: a ancestor of k
    tA = o[:, :9].reshape(-1, 3, 3)
    false = ((tA > 0) & ~anc[None]).any((1, 2))
    row = dict(R=len(o), false_any=false.mean(), reject=(o[:, 18] > 0).mean())
    if c["mode"] == "time":
        i, j = c["target"]; t = np.where(tA[:, i, j] > 0, tA[:, i, j], c["nmax"]).astype(float)
        K = An.separation(M)[0][i, j]
        row.update(mean=t.mean(), se=t.std(ddof=1) / len(t)**.5, K=K, ratio_to_bound=K * t.mean() / math.log(1 / ALPHA), capped=int((tA[:, i, j] == 0).sum()))
    return row


# ---------------------------------------------------------------- effect range T4, d = 2 and 3
def range_truth(c):
    d = c["d"]
    if d == 3:
        A = R3.model3({tuple(k): v for k, v in c["edges"]}, scale=c.get("node_scale"))
    else:
        b = dict((tuple(k), v) for k, v in c["edges"]).get((0, 1), 0.0)
        A = np.array([[1.0, 0.0], [b, 1.0]])
        if c.get("node_scale") is not None: A = np.diag(c["node_scale"]) @ A
    i, j = c.get("target", (0, d - 1))
    tau = A[j, i] / A[i, i] if abs(A[j, i]) > 1e-14 else 0.0
    return A, i, j, tau


METHODS = ("T4sf", "T4oracle", "SD23", "twostep")


def _sets(d, W1, W2, n2, i, j, n_all):
    """The four sets on one draw: scale-free T4 (first rows), T4 with prior scale 1 (oracle at s = 1) on all rows, SD23, two-step."""
    out = []
    out.append(R3.t4_scale_free(W1, W2, n2, i, j, ALPHA))
    W = W1 + W2; S = W / n_all
    o = np.empty(7); o[:] = np.nan
    if d == 3:
        R3.t4_d3(S, n_all, i, j, ALPHA, 4.0, 1.0, o); out.append(o.copy())
        c3, c2 = R3.CHI[ALPHA]; R3.sd23_d3(S, i, j, n_all, c3, c2, o); out.append(o.copy())
        R3.two_step_d3(S, i, j, n_all, o); out.append(o.copy())
    else:
        from .comparators import sd23_set, learn_then_wald
        P = S if (i, j) == (0, 1) else S[::-1, ::-1]
        lo, hi, z = effect_range(n_all, P[0, 0], P[0, 1], P[1, 1], psi0=1.0, nu=3.0); o[0], o[1], o[6] = lo, hi, float(z); out.append(o.copy())
        o[:] = np.nan; r = sd23_set(n_all, P[0, 0], P[0, 1], P[1, 1]); o[0], o[1], o[6] = r[0], r[1], float(r[2]); out.append(o.copy())
        o[:] = np.nan; r = learn_then_wald(n_all, P[0, 0], P[0, 1], P[1, 1]); o[0], o[1], o[6] = r[0], r[1], float(r[2]); out.append(o.copy())
    return out


def k_range_fixed(c, rng, R):
    """Per replicate and method: diameter, cover, empty. Unknown mean: n - 1 Helmert rows (exact in law)."""
    A, i, j, tau = range_truth(c); d = c["d"]
    n_eff = c["n"] - 1 if c.get("centre", True) else c["n"]
    W1 = R3.wishart(rng, R3.N0, A, R); W2 = R3.wishart(rng, n_eff - R3.N0, A, R)
    out = np.zeros((R, len(METHODS), 3))
    for r in range(R):
        for m, s in enumerate(_sets(d, W1[r], W2[r], n_eff - R3.N0, i, j, n_eff)):
            out[r, m] = R3.diam(s), R3.covers(s, tau), R3.is_empty(s)
    return out.reshape(R, -1)


def s_range_fixed(c, o):
    o = o.reshape(len(o), len(METHODS), 3); row = dict(R=len(o))
    for m, nm in enumerate(METHODS):
        ne = o[:, m, 2] == 0
        row[f"{nm}_cover"] = o[:, m, 1].mean(); row[f"{nm}_empty"] = o[:, m, 2].mean()
        row[f"{nm}_diam_nonempty"] = o[ne, m, 0].mean() if ne.any() else math.nan
    return row


def k_range_paths(c, rng, R):
    """Coverage at every look of a log grid (scale-free T4 and SD23 looked at repeatedly); first empty look."""
    A, i, j, tau = range_truth(c); d = c["d"]
    looks = np.unique(np.round(np.geomspace(c.get("n_first", 10), c["nmax"], c.get("looks", 61))).astype(int))
    out = np.zeros((R, 4))
    for r in range(R):
        W1 = R3.wishart(rng, R3.N0, A, 1)[0]; W2 = np.zeros((d, d)); n2 = 0; miss = [0, 0]; first_empty = 0
        for n in looks:
            m = n - R3.N0
            if m > n2:
                W2 = W2 + R3.wishart(rng, m - n2, A, 1)[0] if m - n2 >= d else W2 + sum(np.outer(v, v) for v in rng.standard_normal((m - n2, d)) @ A.T)
                n2 = m
            sets = _sets(d, W1, W2, n2, i, j, n)
            for k, s in enumerate((sets[0], sets[2])):
                if not R3.covers(s, tau): miss[k] = 1
            if first_empty == 0 and R3.is_empty(sets[0]): first_empty = n
        out[r] = miss[0], miss[1], first_empty, 0
    return out


def s_range_paths(c, o):
    return dict(R=len(o), T4sf_miss_any_look=o[:, 0].mean(), SD23_miss_any_look=o[:, 1].mean(), T4sf_ever_empty=(o[:, 2] > 0).mean())


# ---------------------------------------------------------------- rank certificate
def rank_data(c, rng, n):
    b = c.get("b", 0.0); kind = c.get("kind", "lingam")
    if kind == "lingam":        # j causes k
        ej = K.sample_law(c["law_j"], rng, n); ek = K.sample_law(c["law_k"], rng, n)
        xj = ej; xk = b * ej + ek
    elif kind == "reversed":    # k causes j (null of the claim j -> k)
        ek = K.sample_law(c["law_k"], rng, n); ej = K.sample_law(c["law_j"], rng, n)
        xk = ek; xj = b * ek + ej
    elif kind == "tanh":
        xj = rng.standard_normal(n); xk = 2 * np.tanh(1.5 * xj) + rng.standard_normal(n)
    elif kind == "quadratic":
        xj = K.sample_law("laplace", rng, n); xk = xj + b * xj**2 + K.sample_law("laplace", rng, n)
    elif kind == "hetero":
        xj = rng.standard_normal(n); xk = 0.5 * xj + np.exp(0.5 * b * xj) * rng.standard_normal(n)
    elif kind == "gauss_confounder":   # U-7: true k -> j with a Gaussian confounder; exactly LiNGAM in the wrong direction
        h = rng.standard_normal(n); ej = math.sqrt(2) * rng.standard_normal(n); ek = 4 * (rng.exponential(size=n) - 1)
        xk = -3 * h + ek; xj = xk + h + ej
    elif kind == "rounded_gauss":
        xj = rng.standard_normal(n); xk = b * xj + rng.standard_normal(n); u = c.get("unit", 1.0)
        xj, xk = np.round(xj / u) * u, np.round(xk / u) * u
    else:
        raise KeyError(kind)
    return xj, xk


def k_rank(c, rng, R):
    """Per replicate: first certified n for 'j -> k' and for 'k -> j' (-1 never), each at alpha/2 (or alpha)."""
    a = ALPHA / 2 if c.get("split", True) else ALPHA
    out = np.zeros((R, 2), dtype=np.int64)
    for r in range(R):
        xj, xk = rank_data(c, rng, c["nmax"])
        if c.get("dequantise", "none") != "none":
            res = K.both(xj, xk, [_seed(rng)], ALPHA, c.get("split", True), c["dequantise"])
            out[r] = res["t_ce"], res["t_ec"]
        else:
            s = _seed(rng)
            out[r, 0] = K.one(xj, xk, [s, 0], a)[0]; out[r, 1] = K.one(xk, xj, [s, 1], a)[0]
    return out


def s_rank(c, o):
    jk, kj = o[:, 0] > 0, o[:, 1] > 0; R = len(o)
    first_wrong = kj & (~jk | (o[:, 1] < o[:, 0]))
    row = dict(R=R, jk=jk.mean(), kj=kj.mean(), both=(jk & kj).mean())
    kind = c.get("kind", "lingam")
    if kind in ("reversed", "gauss_confounder"):          # truth k -> j: the claim j -> k is the error
        first_wrong = jk & (~kj | (o[:, 0] < o[:, 1]))
        k = int(jk.sum())
    else:                                                 # truth or mechanism j -> k
        k = int(kj.sum())
    row["wrong_first"] = first_wrong.mean()
    row["wrong_ever"] = k / R; row["wrong_lo"], row["wrong_hi"] = ci(k, R)
    if jk.any():
        row["median_t_jk"] = float(np.median(o[jk, 0])); row["mean_t_jk_cens"] = float(np.where(jk, o[:, 0], c["nmax"]).mean())
    return row


KERNELS = dict(thmE=(k_thmE, s_thmE), reportA=(k_reportA, s_reportA), robust=(k_robust, s_robust), anc=(k_anc, s_anc),
               range_fixed=(k_range_fixed, s_range_fixed), range_paths=(k_range_paths, s_range_paths), rank=(k_rank, s_rank))
