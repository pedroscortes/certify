"""Summaries of the fixed-n comparators and of the cost to stopping (primary statistic S_M with M = 3; M = 2, 4 as
sensitivity), with real-data timing if present.
  python summarize_fixedn.py [--out DIR]
Reads DIR/{null,fixedlevel,fixed,cert,level,time}/*.npz and DIR/realdata_timing.csv; writes DIR/numbers_fixedn.json,
DIR/power.csv, DIR/tables_fixedn/*.tex and DIR/fig/power_curves.{png,pdf}."""
import argparse, csv, glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import simulate as RB
from certify import fixedn as F

_ap = argparse.ArgumentParser(); _ap.add_argument("--out", default="out"); OUTD = _ap.parse_args().out

A2 = 0.025
MP = 2                      # index of M = 3 (primary)
PS = (0.5, 0.8, 0.9)
NBOOT = 1000
TAB = os.path.join(OUTD, "tables_fixedn"); os.makedirs(TAB, exist_ok=True)
LAWN = dict(gauss="Gaussian", laplace="Laplace", t5="$t_5$", uniform="uniform", gumbel="Gumbel")
NUM = {}


def blocks(exp, ci=None):
    pat = f"c{ci:03d}_b*.npz" if ci is not None else "c*_b*.npz"
    return [np.load(f) for f in sorted(glob.glob(os.path.join(OUTD, exp, pat)))]


def se(p, R):
    return math.sqrt(max(p * (1 - p), 0) / R) if R else float("nan")


# ---------------------------------------------------------------- null law and critical values
Z = blocks("null")
XN = np.concatenate([z["S"] for z in Z]); GN = list(Z[0]["ns"]); COL = {n: k for k, n in enumerate(GN)}
CRIT = {n: [F.crit(XN[:, k, m], A2) for m in range(4)] for k, n in enumerate(GN)}
NUM["null"] = dict(B=int(XN.shape[0]), crit_M3={int(n): CRIT[n][MP] for n in GN}, crit_M2={int(n): CRIT[n][1] for n in GN},
                   crit_M4={int(n): CRIT[n][3] for n in GN},
                   chi2_quantiles=dict(M2=9.488 + 1.655, M3=19.023, M4=28.845))   # chi2 0.975 quantiles with 4, 9, 16 df


def looks(nK, K):
    jK = F.jindex(nK); span = min(16, jK)
    js = sorted({jK - int(round((K - k) * span / (K - 1))) for k in range(1, K + 1)})
    return [GN[j] for j in js]


_BND = {}


def bounds(ns, kind, m=MP):
    k = (tuple(ns), kind, m)
    if k not in _BND:
        _BND[k] = F.gs_bounds(XN[:, [COL[n] for n in ns], m], list(ns), A2, kind)
    return _BND[k]


DESIGNS = [(5, "bonf"), (5, "obf"), (10, "bonf"), (10, "obf")]


# ---------------------------------------------------------------- level
def first_any(a, b):
    big = np.iinfo(np.int64).max
    a = np.where(a >= 0, a, big); b = np.where(b >= 0, b, big); m = np.minimum(a, b)
    return np.where(m == big, -1, m)


LV = []; NL = (40, 113, 320, 905)
for ci, c in enumerate(RB.LEVEL):
    fs = [os.path.join(OUTD, "fixedlevel", f"c{ci:03d}_b{b:05d}.npz") for b in range(10)]   # R = 1000: blocks 0..9
    fs = [f for f in fs if os.path.exists(f)]
    if not fs: continue
    zs = [np.load(f) for f in fs]
    rawB = np.vstack([np.load(os.path.join(OUTD, "level", os.path.basename(f)))["raw"] for f in fs])  # same paths, same order
    S = np.concatenate([z["S"] for z in zs]); ns = list(zs[0]["ns"]); R = S.shape[0]
    ok = all(bool(z["ok"].all()) for z in zs); res = int(sum(int(z["resyncs"].sum()) for z in zs))
    both = c["law_j"] == "gauss" or c["b"] == 0
    rej = np.stack([S[:, d, :, MP] > np.array([CRIT[n][MP] for n in ns])[None, :] for d in (0, 1)])   # (2, R, nG)
    rr = rej[0] | rej[1] if both else rej[0]
    row = dict(cell=ci, law=c["law_j"], a=c["b"], R=R, both_null=both, ref=0.05 if both else 0.025, ok=ok, resyncs=res)
    for n in NL:
        k = ns.index(n); p = float(rr[:, k].mean()); row[f"fixed_{n}"] = p; row[f"fixed_{n}_se"] = se(p, R)
        p = float(rej[0][:, k].mean()); row[f"fixed_jk_{n}"] = p
    row["fixed_max_over_n"] = float(rr.mean(0).max()); row["fixed_max_over_n_at"] = int(ns[int(rr.mean(0).argmax())])
    for M in (1, 3):
        rj = [S[:, d, :, M] > np.array([CRIT[n][M] for n in ns])[None, :] for d in (0, 1)]
        q = (rj[0] | rj[1]) if both else rj[0]; row[f"fixed_M{M + 1}_max_over_n"] = float(q.mean(0).max())
    for K, kind in DESIGNS:
        lk = looks(905, K); bd = bounds(lk, kind); idx = [ns.index(n) for n in lk]
        h = [F.gs_first(S[:, d, idx, MP], bd) >= 0 for d in (0, 1)]
        hh = h[0] | h[1] if both else h[0]; p = float(hh.mean())
        row[f"gs{K}{kind}"] = p; row[f"gs{K}{kind}_se"] = se(p, R); row[f"gs{K}{kind}_looks"] = lk
    # hybrid certificate on the same paths, level columns 4 (j -> k) and 5 (k -> j), by n = 1000
    raw = rawB
    t = first_any(raw[:, 4], raw[:, 5]) if both else raw[:, 4]
    p = float((t >= 0).mean()); row["cert_hybrid"] = p; row["cert_hybrid_se"] = se(p, R)
    LV.append(row)
NUM["level"] = LV


def pc(p, s=None, d=1):
    return f"{100 * p:.{d}f}" if s is None else f"{100 * p:.{d}f} ({100 * s:.{d}f})"


if LV:
    L = [r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{4}{c}{Fixed $n$} & \multicolumn{4}{c}{Group-sequential, $n_K = 905$} & Cert. \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}",
         r"Errors & $a$ & ref. & 40 & 113 & 320 & 905 & B5 & OBF5 & B10 & OBF10 & hybrid \\", r"\midrule"]
    for r in LV:
        L.append(f"{LAWN[r['law']]} & {r['a']:g} & {100 * r['ref']:g} & " + " & ".join(pc(r[f'fixed_{n}']) for n in NL) + " & "
                 + " & ".join(pc(r[f'gs{K}{k}']) for K, k in DESIGNS) + f" & {pc(r['cert_hybrid'], None, 2)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "level.tex"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------- power, cost of anytime validity, group-sequential
def n_fix(pw, ns, p):
    """Sample size at which the fixed-n power curve first reaches p (interpolation linear in log n); nan if never."""
    k = np.nonzero(pw >= p)[0]
    if k.size == 0: return float("nan")
    k = k[0]
    if k == 0: return float(ns[0])
    x0, x1 = math.log(ns[k - 1]), math.log(ns[k]); y0, y1 = pw[k - 1], pw[k]
    return float(math.exp(x0 + (p - y0) / (y1 - y0) * (x1 - x0)))


def n_cert(t, p):
    """p-quantile of the stopping time (never = +inf): smallest n with P(T <= n) >= p."""
    tt = np.sort(np.where(t >= 0, t, np.iinfo(np.int64).max)); k = int(math.ceil(p * tt.size)) - 1
    v = tt[max(k, 0)]
    return float("nan") if v == np.iinfo(np.int64).max else float(v)


def gs_eval(S0, ns, nK, K, kind):
    lk = looks(nK, K); bd = bounds(lk, kind); idx = [ns.index(n) for n in lk]
    f = F.gs_first(S0[:, idx], bd)
    N = np.where(f >= 0, np.array(lk)[np.maximum(f, 0)], nK)
    cum = [float(((f >= 0) & (f <= k)).mean()) for k in range(len(lk))]
    return lk, f, N, cum


PW = []; rng = np.random.default_rng(20261129)
for ci, c in enumerate(RB.TIME):
    zf = blocks("fixed", ci); zc = blocks("cert", ci)
    if not zf or not zc: continue
    S = np.concatenate([z["S"] for z in zf]); ns = list(zf[0]["ns"])
    t = np.concatenate([z["t"] for z in zc]); nex = np.concatenate([z["nex"] for z in zc]); cpu = np.concatenate([z["cpu_dir"] for z in zc])
    R = min(S.shape[0], t.shape[0]); S, t, nex, cpu = S[:R], t[:R], nex[:R], cpu[:R]
    # the first 200 (t5 0.2: 100) paths are those of the time experiment: same stopping times for the hybrid
    rawB = np.vstack([np.load(f)["raw"] for f in sorted(glob.glob(os.path.join(OUTD, "time", f"c{ci:03d}_b*.npz")))])
    nB = min(len(rawB), R); repro = bool(np.array_equal(rawB[:nB, 4], t[:nB, 0]) and np.array_equal(rawB[:nB, 5], t[:nB, 1]))
    CR = np.array([[CRIT[n][m] for m in range(4)] for n in ns])                     # (nG, 4)
    rej = S > CR[None, None, :, :]                                                  # (R, 2, nG, 4)
    row = dict(cell=ci, law=c["law_j"], b=c["b"], R=R, nfix_max=int(ns[-1]), repro_time=repro, repro_paths=int(nB),
               fixed_ok=all(bool(z["ok"].all()) for z in zf), resyncs=int(sum(int(z["resyncs"].sum()) for z in zf)))
    row["ns"] = [int(n) for n in ns]
    row["power_fixed_M3"] = rej[:, 0, :, MP].mean(0).tolist()
    row["power_fixed_M2"] = rej[:, 0, :, 1].mean(0).tolist(); row["power_fixed_M4"] = rej[:, 0, :, 3].mean(0).tolist()
    row["wrong_fixed_M3"] = rej[:, 1, :, MP].mean(0).tolist()
    row["wrong_fixed_M3_max"] = float(rej[:, 1, :, MP].mean(0).max())
    row["power_cert"] = [float(((t[:, 0] >= 0) & (t[:, 0] <= n)).mean()) for n in ns]
    row["cert_wrong_by_4000"] = float((t[:, 1] >= 0).mean())
    # four outputs at each n (fixed-n test at that n; certificate by n, its k -> j claim monitored to min(nmax, 4000))
    fo = {}
    for k, n in enumerate(ns):
        a, d = rej[:, 0, k, MP], rej[:, 1, k, MP]
        fo[int(n)] = dict(fixed=[float((a & ~d).mean()), float((~a & d).mean()), float((a & d).mean()), float((~a & ~d).mean())])
        a = (t[:, 0] >= 0) & (t[:, 0] <= n); d = (t[:, 1] >= 0) & (t[:, 1] <= n)
        fo[int(n)]["cert"] = [float((a & ~d).mean()), float((~a & d).mean()), float((a & d).mean()), float((~a & ~d).mean())]
    row["four_outputs_AGREE_DISAGREE_BOTH_UNDECIDED"] = fo
    row["ET_cert"] = float(t[:, 0].mean()); row["ET_cert_se"] = float(t[:, 0].std(ddof=1) / math.sqrt(R))

    def stats(ix):
        out = {}
        for M in (1, 2, 3):
            pw = rej[ix, 0, :, M].mean(0)
            for p in PS: out[f"nfix_M{M + 1}_{p}"] = n_fix(pw, ns, p)
        for p in PS:
            out[f"ncert_{p}"] = n_cert(t[ix, 0], p)
            vs = [out[f"nfix_M{M}_{p}"] for M in (2, 3, 4)]
            out[f"nfix_best_{p}"] = float(np.nanmin(vs)) if np.isfinite(vs).any() else float("nan")   # oracle over M (not one valid test)
            out[f"ratio_{p}"] = out[f"ncert_{p}"] / out[f"nfix_M3_{p}"]
            out[f"ratio_best_{p}"] = out[f"ncert_{p}"] / out[f"nfix_best_{p}"]
        out["ET_over_nfix_0.9"] = float(t[ix, 0].mean()) / out["nfix_M3_0.9"]
        return out
    st = stats(np.arange(R)); bs = [stats(rng.integers(0, R, R)) for _ in range(NBOOT)]
    for k, v in st.items():
        row[k] = v; vb = np.array([b[k] for b in bs], float); vb = vb[np.isfinite(vb)]
        row[k + "_se"] = float(vb.std(ddof=1)) if vb.size > 10 else float("nan")
    # group-sequential: n_K = smallest grid n with fixed-n power (M = 3) at least 0.9
    pw = np.array(row["power_fixed_M3"]); kk = np.nonzero(pw >= 0.9)[0]
    nK = int(ns[kk[0]]) if kk.size else int(ns[-1]); row["gs_nK"] = nK
    row["fixed_power_at_nK"] = float(pw[ns.index(nK)]); row["cert_by_nK"] = float(((t[:, 0] >= 0) & (t[:, 0] <= nK)).mean())
    for K, kind in DESIGNS:
        lk, f, N, cum = gs_eval(S[:, 0, :, MP], ns, nK, K, kind)
        _, fw, _, _ = gs_eval(S[:, 1, :, MP], ns, nK, K, kind)
        key = f"gs{K}{kind}"; pwr = float((f >= 0).mean())
        row[key] = dict(looks=[int(x) for x in lk], K_eff=len(lk), bounds=bounds(lk, kind), power=pwr, power_se=se(pwr, R),
                        EN=float(N.mean()), EN_se=float(N.std(ddof=1) / math.sqrt(R)), cum_power=cum,
                        wrong=float((fw >= 0).mean()))
        for p in (0.5, 0.8):
            j = [i for i, v in enumerate(cum) if v >= p]
            ngs = float(lk[j[0]]) if j else float("nan"); row[key][f"n_{p}"] = ngs
            row[key][f"ratio_cert_{p}"] = n_cert(t[:, 0], p) / ngs if j else float("nan")
            row[key][f"ratio_gs_fixed_{p}"] = ngs / st[f"nfix_M3_{p}"] if j else float("nan")
    # computational cost to stopping (true claim, hybrid, n = 1 to the stopping time)
    ct = cpu[:, 0]; nx = nex[:, 0]
    for nm, v in (("cpu", ct), ("sweeps", nx.astype(float)), ("cpu_rev", cpu[:, 1]), ("sweeps_rev", nex[:, 1].astype(float))):
        row[f"{nm}_mean"] = float(v.mean()); row[f"{nm}_mean_se"] = float(v.std(ddof=1) / math.sqrt(R))
        row[f"{nm}_median"] = float(np.median(v)); row[f"{nm}_p90"] = float(np.percentile(v, 90))
        bm = [np.median(v[i]) for i in (rng.integers(0, R, R) for _ in range(NBOOT))]
        bp = [np.percentile(v[i], 90) for i in (rng.integers(0, R, R) for _ in range(NBOOT))]
        row[f"{nm}_median_se"] = float(np.std(bm, ddof=1)); row[f"{nm}_p90_se"] = float(np.std(bp, ddof=1))
    row["cpu_per_n_ms"] = float((ct / t[:, 0]).mean() * 1e3)
    row["fixed_cpu_per_path"] = float(np.concatenate([z["cpu_path"] for z in zf]).mean())
    row["load1_mean"] = float(np.mean([float(z["load1"]) for z in zc]))
    PW.append(row)
NUM["power"] = PW


def fn(x, d=0):
    return "--" if not np.isfinite(x) else f"{x:.{d}f}"


def fr(x, s):
    return "--" if not np.isfinite(x) else f"{x:.2f} ({s:.2f})"


if PW:
    L = [r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Power 0.5} & \multicolumn{3}{c}{Power 0.8} & \multicolumn{3}{c}{Power 0.9} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"Errors & $b$ & fixed & cert. & ratio & fixed & cert. & ratio & fixed & cert. & ratio \\", r"\midrule"]
    for r in PW:
        cells = []
        for p in PS:
            cells += [fn(r[f"nfix_M3_{p}"]), fn(r[f"ncert_{p}"]), fr(r[f"ratio_{p}"], r[f"ratio_{p}_se"])]
        st = "$^*$" if r["R"] < 400 else ""
        L.append(f"{LAWN[r['law']]} & {r['b']:g}{st} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "power.tex"), "w").write("\n".join(L) + "\n")
    # sensitivity to M and oracle choice
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & & \multicolumn{4}{c}{Fixed $n$ for power 0.8} & Ratio 0.8, \\", r"\cmidrule(lr){3-6}",
         r"Errors & $b$ & $M=2$ & $M=3$ & $M=4$ & best & best $M$ \\", r"\midrule"]
    for r in PW:
        L.append(f"{LAWN[r['law']]} & {r['b']:g} & " + " & ".join(fn(r[f'nfix_M{M}_0.8']) for M in (2, 3, 4)) +
                 f" & {fn(r['nfix_best_0.8'])} & {fr(r['ratio_best_0.8'], r['ratio_best_0.8_se'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "power_M.tex"), "w").write("\n".join(L) + "\n")
    # group-sequential: power by n_K, then mean sample sizes
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{6}{c}{Probability of certifying the true direction by $n_K$} \\", r"\cmidrule(lr){4-9}",
         r"Errors & $b$ & $n_K$ & fixed & B5 & OBF5 & B10 & OBF10 & cert. \\", r"\midrule"]
    for r in PW:
        g = [f"{r[f'gs{K}{k}']['power']:.2f}" for K, k in DESIGNS]
        L.append(f"{LAWN[r['law']]} & {r['b']:g} & {r['gs_nK']} & {r['fixed_power_at_nK']:.2f} & " + " & ".join(g) + f" & {r['cert_by_nK']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "gs.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & & \multicolumn{5}{c}{Mean sample size} & \multicolumn{2}{c}{$n$ for power 0.8} \\",
         r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}",
         r"Errors & $b$ & B5 & OBF5 & B10 & OBF10 & cert. & OBF10 & cert. \\", r"\midrule"]
    for r in PW:
        g = [f"{r[f'gs{K}{k}']['EN']:.0f}" for K, k in DESIGNS]
        L.append(f"{LAWN[r['law']]} & {r['b']:g} & " + " & ".join(g) + f" & {r['ET_cert']:.0f} & {fn(r['gs10obf']['n_0.8'])} & {fn(r['ncert_0.8'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "gs_N.tex"), "w").write("\n".join(L) + "\n")
    # computational cost to stopping
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{3}{c}{CPU seconds to $T$} & \multicolumn{3}{c}{Exact sweeps to $T$} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
         r"Errors & $b$ & mean $T$ & mean & median & 90\% & mean & median & 90\% \\", r"\midrule"]
    for r in PW:
        L.append(f"{LAWN[r['law']]} & {r['b']:g} & {r['ET_cert']:.0f} & {r['cpu_mean']:.2f} ({r['cpu_mean_se']:.2f}) & {r['cpu_median']:.2f} & "
                 f"{r['cpu_p90']:.2f} & {r['sweeps_mean']:.2f} ({r['sweeps_mean_se']:.2f}) & {r['sweeps_median']:.0f} & {r['sweeps_p90']:.0f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "time.tex"), "w").write("\n".join(L) + "\n")
    with open(os.path.join(OUTD, "power.csv"), "w", newline="") as f:
        keys = [k for k in PW[0] if not isinstance(PW[0][k], (list, dict))]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows([{k: r[k] for k in keys} for r in PW])

# ---------------------------------------------------------------- real data
fr_ = os.path.join(OUTD, "realdata_timing.csv")
if os.path.exists(fr_):
    rows = list(csv.DictReader(open(fr_)))
    for r in rows:
        r["cpu"] = float(r["cpu0"]) + float(r["cpu1"]); r["nex"] = int(r["nex0"]) + int(r["nex1"]); r["N"] = int(r["N"])
    ng = [r for r in rows if r["set"] == "ng"]; pos = [r for r in rows if r["set"] != "ng"]
    def summ(rs):
        c = np.array([r["cpu"] for r in rs]); x = np.array([r["nex"] for r in rs])
        return dict(n=len(rs), cpu_total=float(c.sum()), cpu_mean=float(c.mean()), cpu_median=float(np.median(c)),
                    cpu_p90=float(np.percentile(c, 90)), cpu_max=float(c.max()), cpu_max_id=rs[int(c.argmax())]["id"],
                    sweeps_total=int(x.sum()), sweeps_median=float(np.median(x)), sweeps_p90=float(np.percentile(x, 90)),
                    sweeps_max=int(x.max()))
    RD = dict(ng=summ(ng), pos=summ(pos))
    for g, lo, hi in (("N<500", 0, 499), ("500<=N<2000", 500, 1999), ("N>=2000", 2000, 10**9)):
        s = [r for r in ng if lo <= r["N"] <= hi]
        if s: RD["ng_" + g] = summ(s)
    for o in ("AGREE", "DISAGREE", "BOTH", "UNDECIDED"):
        s = [r for r in ng if r["out"] == o]
        if s: RD["ng_" + o] = summ(s)
    RD["pos_pairs"] = [dict(id=f"{r['set']} {r['id']}", N=r["N"], out=r["out"], cpu=r["cpu"], sweeps=r["nex"]) for r in pos]
    NUM["real"] = RD
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r" & & \multicolumn{4}{c}{CPU seconds per pair} & \multicolumn{2}{c}{Exact sweeps} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}", r"Pairs & number & total & median & 90\% & max & median & max \\", r"\midrule"]
    lab = dict(ng="Public pairs", **{"ng_N<500": r"\quad $N < 500$", "ng_500<=N<2000": r"\quad $500 \le N < 2000$",
               "ng_N>=2000": r"\quad $N \ge 2000$", "ng_AGREE": r"\quad AGREE", "ng_DISAGREE": r"\quad DISAGREE",
               "ng_BOTH": r"\quad BOTH", "ng_UNDECIDED": r"\quad UNDECIDED"}, pos="Causal Chambers")
    for k in ("ng", "ng_N<500", "ng_500<=N<2000", "ng_N>=2000", "ng_AGREE", "ng_DISAGREE", "ng_BOTH", "ng_UNDECIDED", "pos"):
        if k in RD:
            s = RD[k]
            L.append(f"{lab[k]} & {s['n']} & {s['cpu_total']:.1f} & {s['cpu_median']:.2f} & {s['cpu_p90']:.2f} & {s['cpu_max']:.2f} & {s['sweeps_median']:.0f} & {s['sweeps_max']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "real.tex"), "w").write("\n".join(L) + "\n")

if PW:   # power curves: certificate (monitored) against the fixed-n test (one experiment per n) and the K = 10 OBF design
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(os.path.join(OUTD, "fig"), exist_ok=True)
    laws = ["laplace", "t5", "uniform", "gumbel"]; bs = [2.0, 1.0, 0.5, 0.3, 0.2]
    fig, ax = plt.subplots(4, 5, figsize=(13, 9.5), sharey=True)
    for r in PW:
        a = ax[laws.index(r["law"]), bs.index(r["b"])]
        a.plot(r["ns"], r["power_cert"], color="#2a78d6", lw=2, label="certificate, monitored: P(T <= n)")
        a.plot(r["ns"], r["power_fixed_M3"], color="#eb6834", lw=2, ls="--", marker="o", ms=3, label="fixed-n test at n (M = 3)")
        g = r["gs10obf"]; a.plot(g["looks"], g["cum_power"], color="#1baf7a", lw=0, marker="s", ms=5, label="group-sequential K = 10, OBF (looks)")
        a.set_xscale("log"); a.set_title(f"{r['law']}, b = {r['b']:g}", fontsize=9); a.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"): a.spines[s].set_visible(False)
        a.tick_params(labelsize=7)
    for i in range(4): ax[i, 0].set_ylabel("P(true direction certified)", fontsize=8)
    for j in range(5): ax[3, j].set_xlabel("n", fontsize=8)
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"): fig.savefig(os.path.join(OUTD, "fig", f"power_curves.{ext}"), dpi=150)

json.dump(NUM, open(os.path.join(OUTD, "numbers_fixedn.json"), "w"), indent=1, default=float)
print("merged:", {k: len(v) if isinstance(v, list) else "ok" for k, v in NUM.items()})
