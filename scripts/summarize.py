"""Summaries of the simulations: csv files, a numbers file and LaTeX tabulars.
  python summarize.py [--pilot] [--out DIR]
Reads DIR/{level,time,misspec}[_pilot]/*.npz and DIR/timing.json; writes DIR/{level,time,misspec}[_pilot].csv,
DIR/numbers[_pilot].json, DIR/numbers[_pilot].txt and DIR/tables[_pilot]/*.tex."""
import argparse, glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import simulate as RB

_ap = argparse.ArgumentParser(); _ap.add_argument("--pilot", action="store_true"); _ap.add_argument("--out", default="out")
_a = _ap.parse_args(); OUTD = _a.out
PILOT = _a.pilot
SUF = "_pilot" if PILOT else ""
TAB = os.path.join(OUTD, "tables" + SUF); os.makedirs(TAB, exist_ok=True)
NUM = {}
LAWN = dict(gauss="Gaussian", laplace="Laplace", t5="$t_5$", uniform="uniform", gumbel="Gumbel")
PRI = ["implemented", "covered", "hybrid"]
PSH = dict(implemented="impl.", covered="covered", hybrid="hybrid")
LEVEL_M = [("cert_implemented", 0, 1), ("cert_covered", 2, 3), ("cert_hybrid", 4, 5), ("LR", 6, 7), ("HSIC_exclusion", 8, 9),
           ("HSIC_two_direction", 10, 11), ("plugin_predictable", 12, 13), ("plugin_current", 14, 15)]
NS = (100, 250, 500, 1000)


def load(exp, ci):
    fs = sorted(glob.glob(os.path.join(OUTD, exp + SUF, f"c{ci:03d}_b*.npz")))
    if not fs:
        return None, 0.0
    z = [np.load(f) for f in fs]
    return np.vstack([x["raw"] for x in z]), float(sum(float(x["cpu"]) for x in z))


def se(p, R):
    return math.sqrt(max(p * (1 - p), 0.0) / R) if R else float("nan")


def pct(p, s, d=1):
    return f"{100 * p:.{d}f} ({100 * s:.{d}f})"


def first_any(a, b):
    a = np.where(a >= 0, a, np.iinfo(np.int64).max); b = np.where(b >= 0, b, np.iinfo(np.int64).max)
    m = np.minimum(a, b)
    return np.where(m == np.iinfo(np.int64).max, -1, m)


def ratio_se(x, y):
    """Ratio of means of paired samples and its delta-method standard error."""
    R = len(x); mx, my = x.mean(), y.mean(); r = mx / my
    v = (x.var(ddof=1) - 2 * r * np.cov(x, y)[0, 1] + r * r * y.var(ddof=1)) / (R * my * my)
    return r, math.sqrt(max(v, 0))


# ---------------------------------------------------------------- level
rows = []
for ci, c in enumerate(RB.LEVEL):
    raw, cpu = load("level", ci)
    if raw is None: continue
    R = len(raw); both_null = c["law_j"] == "gauss" or c["b"] == 0
    row = dict(cell=ci, law=c["law_j"], a=c["b"], R=R, both_null=both_null, cpu_per_path=cpu / R)
    for name, j, k in LEVEL_M:
        t = first_any(raw[:, j], raw[:, k]) if both_null else raw[:, j]
        for n in NS:
            p = float(((t >= 0) & (t <= n)).mean()); row[f"{name}_false_{n}"] = p; row[f"{name}_false_{n}_se"] = se(p, R)
        if not both_null:          # power of the true claim k -> j by n = 1000
            p = float((raw[:, k] >= 0).mean()); row[f"{name}_true_1000"] = p; row[f"{name}_true_1000_se"] = se(p, R)
    if both_null:                  # per direction, for comparison with alpha/2
        for name, j, k in LEVEL_M:
            p = float((raw[:, j] >= 0).mean()); row[f"{name}_jk_1000"] = p; row[f"{name}_jk_1000_se"] = se(p, R)
    rows.append(row)
NUM["level"] = rows
if rows:
    import csv
    with open(os.path.join(OUTD, f"level{SUF}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda s: (s not in ("cell", "law", "a", "R"), s)))
        w.writeheader(); w.writerows(rows)
    # certificates and comparators at n = 1000
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Errors & $a$ & $R$ & implemented & covered & hybrid \\", r"\midrule"]
    for r in rows:
        cells = [pct(r[f"{m}_false_1000"], r[f"{m}_false_1000_se"], 2) for m, _, _ in LEVEL_M[:3]]
        L.append(f"{LAWN[r['law']]} & {r['a']:g} & {r['R']} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "level_cert.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Errors & $a$ & LR & HSIC-x & HSIC-2 & c1 & c2 \\", r"\midrule"]
    for r in rows:
        cells = [pct(r[f"{m}_false_1000"], r[f"{m}_false_1000_se"], 1) for m, _, _ in LEVEL_M[3:]]
        L.append(f"{LAWN[r['law']]} & {r['a']:g} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "level_comp.tex"), "w").write("\n".join(L) + "\n")
    # false certification over time for the comparators (cells with a = 0.5)
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule", r"Errors & $n$ & covered & LR & HSIC-x & c1 & c2 \\", r"\midrule"]
    for r in rows:
        if r["a"] != 0.5: continue
        for i, n in enumerate(NS):
            cells = [pct(r[f"{m}_false_{n}"], r[f"{m}_false_{n}_se"], 2 if m.startswith("cert") else 1)
                     for m in ("cert_covered", "LR", "HSIC_exclusion", "plugin_predictable", "plugin_current")]
            L.append((f"{LAWN[r['law']]}" if i == 0 else "") + f" & {n} & " + " & ".join(cells) + r" \\")
        if r is not rows[-1]: L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "level_time.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- stopping times
rows = []
for ci, c in enumerate(RB.TIME):
    raw, cpu = load("time", ci)
    if raw is None: continue
    R = len(raw); N = c["nmax"]; nn = min(N, RB.NNULL)
    row = dict(cell=ci, law=c["law_j"], b=c["b"], R=R, nmax=N, nmax_null=nn, cpu_per_path=cpu / R)
    T = {}
    for ip, p in enumerate(PRI):
        t = raw[:, 2 * ip]; cens = int((t < 0).sum()); tt = np.where(t < 0, N, t).astype(float); T[p] = tt
        row[f"{p}_mean"] = tt.mean(); row[f"{p}_mean_se"] = tt.std(ddof=1) / math.sqrt(R) if R > 1 else float("nan")
        row[f"{p}_median"] = float(np.median(tt)); row[f"{p}_censored"] = cens
        w = float((raw[:, 2 * ip + 1] >= 0).mean()); row[f"{p}_wrong"] = w; row[f"{p}_wrong_se"] = se(w, R)
    if R > 1:
        for p in ("covered", "hybrid"):
            row[f"{p}_ratio"], row[f"{p}_ratio_se"] = ratio_se(T[p], T["implemented"])
    for name, j, k, cap in (("LR", 6, 7, nn), ("plugin_predictable", 12, 13, N)):
        t = raw[:, j]; tt = np.where(t < 0, cap, t).astype(float)
        row[f"{name}_mean"] = tt.mean(); row[f"{name}_mean_se"] = tt.std(ddof=1) / math.sqrt(R) if R > 1 else float("nan")
        row[f"{name}_censored"] = int((t < 0).sum())
        w = float((raw[:, k] >= 0).mean()); row[f"{name}_wrong"] = w; row[f"{name}_wrong_se"] = se(w, R)
        fw = float(((raw[:, k] >= 0) & ((t < 0) | (raw[:, k] < t))).mean()); row[f"{name}_firstwrong"] = fw; row[f"{name}_firstwrong_se"] = se(fw, R)
    for name, j, k in (("HSIC_exclusion", 8, 9), ("HSIC_two_direction", 10, 11)):
        a_, b_ = raw[:, j], raw[:, k]; f = first_any(a_, b_); tt = np.where(f < 0, nn, f).astype(float)
        row[f"{name}_mean"] = tt.mean(); row[f"{name}_mean_se"] = tt.std(ddof=1) / math.sqrt(R) if R > 1 else float("nan")
        row[f"{name}_censored"] = int((f < 0).sum())
        fw = float(((b_ >= 0) & ((a_ < 0) | (b_ <= a_))).mean()); row[f"{name}_firstwrong"] = fw; row[f"{name}_firstwrong_se"] = se(fw, R)
    rows.append(row)
NUM["time"] = rows


def mt(r, p, d=0):
    s = f"{r[p + '_mean']:.{d}f} ({r[p + '_mean_se']:.{d}f})"
    return s + (r"$^{\dagger}$" if r.get(p + "_censored", 0) else "")


if rows:
    import csv
    with open(os.path.join(OUTD, f"time{SUF}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda s: (s not in ("cell", "law", "b", "R"), s)))
        w.writeheader(); w.writerows(rows)
    star = lambda r: r"$^{*}$" if r["R"] != 200 else ""
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Mean stopping time, prior} & \multicolumn{2}{c}{Ratio to implemented} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}", r"Errors & $b$ & impl. & covered & hybrid & covered & hybrid \\", r"\midrule"]
    for r in rows:
        rc = f"{r.get('covered_ratio', float('nan')):.2f} ({r.get('covered_ratio_se', float('nan')):.2f})"
        rh = f"{r.get('hybrid_ratio', float('nan')):.2f} ({r.get('hybrid_ratio_se', float('nan')):.2f})"
        L.append(f"{LAWN[r['law']]} & {r['b']:g}{star(r)} & {mt(r, 'implemented')} & {mt(r, 'covered')} & {mt(r, 'hybrid')} & {rc} & {rh}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "time.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Errors & $b$ & LR & HSIC-x & HSIC-2 & c1 & impl. \\", r"\midrule"]
    for r in rows:
        L.append(f"{LAWN[r['law']]} & {r['b']:g}{star(r)} & {mt(r, 'LR')} & {mt(r, 'HSIC_exclusion')} & {mt(r, 'HSIC_two_direction')} & {mt(r, 'plugin_predictable')} & {mt(r, 'implemented')}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "time_comp_times.tex"), "w").write("\n".join(L) + "\n")
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{First claim wrong} & \multicolumn{2}{c}{Wrong claim ever} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
         r"Errors & $b$ & LR & HSIC-x & HSIC-2 & c1 & cert. \\", r"\midrule"]
    for r in rows:
        wc = max(PRI, key=lambda p: r[f"{p}_wrong"])
        L.append(f"{LAWN[r['law']]} & {r['b']:g}{star(r)} & {pct(r['LR_firstwrong'], r['LR_firstwrong_se'])} & {pct(r['HSIC_exclusion_firstwrong'], r['HSIC_exclusion_firstwrong_se'])} & "
                 f"{pct(r['HSIC_two_direction_firstwrong'], r['HSIC_two_direction_firstwrong_se'])} & {pct(r['plugin_predictable_wrong'], r['plugin_predictable_wrong_se'])} & {pct(r[wc + '_wrong'], r[wc + '_wrong_se'])}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "time_comp_wrong.tex"), "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- misspecification
rows = []
KN = dict(tanh="$X_k=2\\tanh(1.5X_j)+e$", quadratic="quadratic", hetero="heteroscedastic", gauss_confounder="Gaussian confounder",
          rounded_gauss="rounded Gaussian")
for ci, c in enumerate(RB.MISSPEC):
    raw, cpu = load("misspec", ci)
    if raw is None: continue
    R = len(raw); row = dict(cell=ci, kind=c["kind"], b=c["b"], unit=c.get("unit"), dequantise=c.get("dequantise"), R=R, nmax=c["nmax"], cpu_per_path=cpu / R)
    for ip, p in enumerate(PRI):
        jk, kj = raw[:, 2 * ip], raw[:, 2 * ip + 1]
        if c["kind"] == "rounded_gauss":          # both nulls hold for the unrounded Gaussian law: any claim is wrong
            fw = (jk >= 0) | (kj >= 0)
        elif c["kind"] == "gauss_confounder":
            fw = (jk >= 0) & ((kj < 0) | (jk < kj))
        else:
            fw = (kj >= 0) & ((jk < 0) | (kj < jk))
        for nm, ev in (("jk", jk >= 0), ("kj", kj >= 0), ("both", (jk >= 0) & (kj >= 0)), ("firstwrong", fw)):
            q = float(ev.mean()); row[f"{p}_{nm}"] = q; row[f"{p}_{nm}_se"] = se(q, R)
        f = first_any(jk, kj); row[f"{p}_median_first"] = float(np.median(f[f >= 0])) if (f >= 0).any() else float("nan")
    rows.append(row)
NUM["misspec"] = rows
if rows:
    import csv
    with open(os.path.join(OUTD, f"misspec{SUF}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda s: (s not in ("cell", "kind", "b", "R"), s)))
        w.writeheader(); w.writerows(rows)
    def lab(r):
        if r["kind"] == "rounded_gauss":
            return f"rounded, unit {r['unit']:g}" + (", repair" if r["dequantise"] == "null-response" else "")
        return dict(tanh="tanh", quadratic=f"quadratic, $b={r['b']:g}$", hetero=f"heterosc., $b={r['b']:g}$", gauss_confounder="confounder")[r["kind"]]
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrr}", r"\toprule",
         r"Setting & prior & $j\to k$ & $k\to j$ & both & wrong first & median $n$ \\", r"\midrule"]
    for r in rows:
        for i, p in enumerate(PRI):
            L.append((lab(r) if i == 0 else "") + f" & {PSH[p]} & " + " & ".join(f"{100 * r[f'{p}_{nm}']:.1f}" for nm in ("jk", "kj", "both", "firstwrong"))
                     + f" & {r[f'{p}_median_first']:.0f}" + r" \\")
        if r is not rows[-1]: L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "misspec.tex"), "w").write("\n".join(L).replace("nan", "--") + "\n")

tf = os.path.join(OUTD, "timing.json")
if os.path.exists(tf):
    NUM["timing"] = json.load(open(tf))


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else round(float(o), 6)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o


json.dump(clean(NUM), open(os.path.join(OUTD, f"numbers{SUF}.json"), "w"), indent=1)
with open(os.path.join(OUTD, f"numbers{SUF}.txt"), "w") as f:
    for exp, rs in NUM.items():
        f.write(f"== {exp}\n")
        for r in (rs if isinstance(rs, list) else [rs]):
            f.write("; ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in (r.items() if isinstance(r, dict) else [])) + "\n")
print("merged", {k: len(v) if isinstance(v, list) else 1 for k, v in NUM.items()})
