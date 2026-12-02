"""Summaries, checks and the supplement table of the group-sequential SD23 comparison (gs.py). Nothing is simulated here
except the small equality check of the SD23 set (item 3 below).

Checks (written to check.txt; the script stops if one fails):
  1. every path reproduces the stored result of ../../sim/out/design/full/range_paths (miss of R_n and of SD23 at some of
     the 61 looks, first empty look), block by block;
  2. negative control: block b compared with the stored block b + 1 of the same cell must differ (the comparison can fail);
  3. gs.sd23 at alpha = 0.05 equals the SD23 set of the original code (experiments2._sets) on 300 random draws per d.
Writes results.csv (one row per cell and design), per_look.csv (one row per cell, design and look), numbers.txt (every
number quoted in the text) and tables/sim_gs.tex (supplement form, labels S:tab:...).
Run: OMP_NUM_THREADS=1 NUMBA_CACHE_DIR=$HOME/.cache/certsim_numba python3 -B summarize.py
"""
import glob
import math
import os
import sys

import numpy as np
import pandas as pd

import gs

HERE = gs.HERE
STORED = os.path.join(gs.SIM, "out", "design", "full", "range_paths")
LAB = {"strong": "strong", "weak_complete_k1": "weak complete, $\\zeta=1$ at $n=1000$", "cancelled_strong": "strong, cancelling",
       "all_zero": "no edge", "b_0.5": "$b=0.5$", "b_k2": "$b=2\\cdot1000^{-1/4}$", "zero": "no edge"}
KEYS = ("orig", "rn", "sd05") + tuple(f"gs_{L}_{al}" for L, al, _ in gs.DESIGNS)
CHK = []


def fail(msg):
    sys.exit("summarize.py: " + msg)


def load(c):
    fs = sorted(glob.glob(os.path.join(gs.OUT, f"c{c:03d}_b*.npz")))
    nb = math.ceil(gs.EXP["cells"][c]["R"] / gs.EXP["block"])
    if len(fs) != nb:
        fail(f"cell {c}: {len(fs)} of {nb} blocks")
    z = [np.load(f) for f in fs]
    return {k: np.concatenate([x[k] for x in z]) for k in KEYS}, sum(float(x["cpu"]) for x in z), fs


# ------------------------------------------------------------------ checks 1 and 2
cpu_total = 0.0
for c in range(len(gs.EXP["cells"])):
    Z, cpu, fs = load(c)
    cpu_total += cpu
    for b, f in enumerate(fs):
        mine = np.load(f)["orig"]
        ref = np.load(os.path.join(STORED, f"c{c:03d}_b{b:05d}.npz"))["raw"][:, :3]
        if not np.array_equal(mine, ref):
            fail(f"cell {c} block {b} differs from the stored range_paths block")
    nxt = np.load(os.path.join(STORED, f"c{c:03d}_b00001.npz"))["raw"][:, :3]
    if np.array_equal(np.load(fs[0])["orig"], nxt):
        fail(f"negative control: cell {c} block 0 equals stored block 1")
    CHK.append(f"cell {c}: {len(fs)} blocks reproduce the stored per-path results exactly; block 0 differs from stored block 1 "
               f"(negative control); cpu {cpu:.0f} s")

# ------------------------------------------------------------------ check 3
from certsim import experiments2 as X2, range3 as R3
g = np.random.default_rng(7)
for d in (2, 3):
    bad = 0
    for t in range(300):
        A = np.tril(g.normal(size=(d, d)) * 0.5, -1) + np.eye(d)
        n = int(g.integers(20, 5000))
        W1 = R3.wishart(g, R3.N0, A, 1)[0]
        W2 = R3.wishart(g, n - R3.N0, A, 1)[0]
        ref = X2._sets(d, W1, W2, n - R3.N0, 0, d - 1, n)[2]
        mine = gs.sd23(d, W1 + W2, n, 0, d - 1, 0.05)
        if not np.allclose(np.nan_to_num(ref, nan=-9.0), np.nan_to_num(mine, nan=-9.0), rtol=1e-10, atol=1e-12):
            bad += 1
    if bad:
        fail(f"SD23 at alpha 0.05 differs from the original code at d = {d} on {bad} of 300 draws")
    CHK.append(f"SD23 at alpha = 0.05 (gs.sd23) equals the original set on 300 of 300 random draws at d = {d}")
CHK.append(f"total cpu of gs.py over the 140 blocks: {cpu_total:.0f} s")

# ------------------------------------------------------------------ summaries
rows, per = [], []
NUM = []


def bse(p, R):
    return math.sqrt(max(p * (1 - p), 0.0) / R)


for c, cell in enumerate(gs.EXP["cells"]):
    Z, _, _ = load(c)
    R = len(Z["orig"])
    rn, sd05 = Z["rn"], Z["sd05"]
    for L, al, a in gs.DESIGNS:
        p = gs.POS10[L]
        G = Z[f"gs_{L}_{al}"]
        miss = (G[:, :, 0] == 0).any(1).mean()
        rmiss = (rn[:, p, 0] == 0).any(1).mean()
        umiss = (sd05[:, p, 0] == 0).any(1).mean()
        rows.append(dict(cell=c, d=cell["d"], truth=cell["truth"], L=L, alloc=al, R=R, gs_miss_any=miss, gs_miss_se=bse(miss, R),
                         Rn_miss_any_same_looks=rmiss, Rn_miss_any_61=Z["orig"][:, 0].mean(), sd23_unadj_miss_any_same_looks=umiss,
                         sd23_unadj_miss_any_61=Z["orig"][:, 1].mean(), Rn_ever_empty_same_looks=(rn[:, p, 2] > 0).any(1).mean()))
        for q, (n, ak) in enumerate(zip(gs.LOOKS[L], a)):
            ne = rn[:, p[q], 2] == 0
            gd, rd = G[ne, q, 1], rn[ne, p[q], 1]
            ratio = gd.mean() / rd.mean()
            rse = (gd - ratio * rd).std(ddof=1) / (math.sqrt(ne.sum()) * rd.mean())
            per.append(dict(cell=c, d=cell["d"], truth=cell["truth"], L=L, alloc=al, look=q + 1, n=n, alpha_k=ak,
                            gs_cover=G[:, q, 0].mean(), gs_diam=gd.mean(), Rn_cover=rn[:, p[q], 0].mean(), Rn_diam=rd.mean(),
                            Rn_empty=1 - ne.mean(), sd23_unadj_diam=sd05[ne, p[q], 1].mean(), ratio_gs_to_Rn=ratio, ratio_se=rse))
res = pd.DataFrame(rows)
pl = pd.DataFrame(per)
res.to_csv(os.path.join(HERE, "results.csv"), index=False, float_format="%.6g")
pl.to_csv(os.path.join(HERE, "per_look.csv"), index=False, float_format="%.6g")

# ------------------------------------------------------------------ numbers quoted in the text
NUM.append("largest miss at some look, group-sequential SD23: " + "; ".join(
    f"L={L} {al}: {res[(res.L == L) & (res.alloc == al)].gs_miss_any.max():.4f} (se {res[(res.L == L) & (res.alloc == al)].gs_miss_se.max():.4f})"
    for L, al, _ in gs.DESIGNS))
for d in (3, 2):
    q = res[(res.d == d)]
    NUM.append(f"d={d}: unadjusted SD23 at the L looks misses on " + "; ".join(
        f"L={L}: {q[(q.L == L) & (q.alloc == 'bonf')].sd23_unadj_miss_any_same_looks.min():.4f} to "
        f"{q[(q.L == L) & (q.alloc == 'bonf')].sd23_unadj_miss_any_same_looks.max():.4f}" for L in (5, 10)))
    NUM.append(f"d={d}: R_n misses at some of the 10 looks on at most {q.Rn_miss_any_same_looks.max():.4f}")
for L, al, _ in gs.DESIGNS:
    q = pl[(pl.L == L) & (pl.alloc == al)]
    last, first = q[q.look == L], q[q.look == 1]
    NUM.append(f"L={L} {al}: ratio to R_n over all looks {q.ratio_gs_to_Rn.min():.3f} to {q.ratio_gs_to_Rn.max():.3f}; first look "
               f"(n={first.n.iloc[0]}) {first.ratio_gs_to_Rn.min():.3f} to {first.ratio_gs_to_Rn.max():.3f}; last look {last.ratio_gs_to_Rn.min():.3f} "
               f"to {last.ratio_gs_to_Rn.max():.3f}; largest ratio se {q.ratio_se.max():.4f}; looks with ratio > 1: "
               f"{sorted(set(q[q.ratio_gs_to_Rn > 1].n))}")
sp = pl[pl.alloc == "spend"]
early = ((sp.d == 3) & (sp.n <= 891)) | ((sp.d == 2) & (sp.n <= 1259))
NUM.append(f"spending, both L: ratio at the looks n <= 891 (d=3) or n <= 1259 (d=2) {sp[early].ratio_gs_to_Rn.min():.3f} to "
           f"{sp[early].ratio_gs_to_Rn.max():.3f}; at the other looks {sp[~early].ratio_gs_to_Rn.min():.3f} to {sp[~early].ratio_gs_to_Rn.max():.3f}")
NUM.append(f"Bonferroni, both L: ratio over all looks {pl[pl.alloc == 'bonf'].ratio_gs_to_Rn.min():.3f} to {pl[pl.alloc == 'bonf'].ratio_gs_to_Rn.max():.3f}")
NUM.append(f"smallest coverage of a group-sequential set at one look: {pl.gs_cover.min():.4f}")
NUM.append(f"R_n ever empty at the 10 looks: largest share {res.Rn_ever_empty_same_looks.max():.4f}")
for L, al, a in gs.DESIGNS:
    NUM.append(f"alpha_k L={L} {al}: " + ", ".join(f"{x:.3g}" for x in a))
with open(os.path.join(HERE, "numbers.txt"), "w") as f:
    f.write("\n".join(CHK + [""] + NUM) + "\n")
with open(os.path.join(HERE, "check.txt"), "w") as f:
    f.write("\n".join(CHK) + "\n")


# ------------------------------------------------------------------ table (supplement form)
def pc(p, R):
    return f"{100 * p:.2f}"


se_unadj = max(bse(p, r) for p, r in zip(res.sd23_unadj_miss_any_same_looks, res.R))
se_gs = res.gs_miss_se.max()


order = list(range(len(gs.EXP["cells"])))
mrows = []
for c in order:
    q = res[res.cell == c]
    r0 = q.iloc[0]
    v = lambda L, al: q[(q.L == L) & (q.alloc == al)].iloc[0]
    mrows.append(f"{int(r0.d)} & {LAB[r0.truth]} & {100 * v(10, 'bonf').Rn_miss_any_same_looks:.2f} & "
                 f"{pc(v(5, 'bonf').sd23_unadj_miss_any_same_looks, r0.R)} & {pc(v(10, 'bonf').sd23_unadj_miss_any_same_looks, r0.R)} & "
                 + " & ".join(pc(v(L, al).gs_miss_any, r0.R) for al in gs.ALLOC for L in (5, 10)) + "\\\\")
NS = gs.LOOKS[10]
SHOW = [NS[0]] + gs.LOOKS[5]                       # 447 and the five looks of L = 5 (all are looks of L = 10)
drows = []
for c in order:
    q = pl[pl.cell == c]
    r0 = q.iloc[0]
    rnd = {n: q[(q.L == 10) & (q.n == n)].Rn_diam.iloc[0] for n in SHOW}
    drows.append(f"{int(r0.d)} & {LAB[r0.truth]} & $R_n$ diameter & " + " & ".join(f"{rnd[n]:.3f}" for n in SHOW) + "\\\\")
    for L, al, _ in gs.DESIGNS:
        cells = []
        for n in SHOW:
            z = q[(q.L == L) & (q.alloc == al) & (q.n == n)]
            cells.append(f"{z.ratio_gs_to_Rn.iloc[0]:.2f}" if len(z) else "--")
        drows.append(f" & & {'Bonferroni' if al == 'bonf' else 'spending'}, $L={L}$ & " + " & ".join(cells) + "\\\\")
    if c != order[-1]:
        drows.append("\\addlinespace")
rse = pl.ratio_se.max()
tex = r"""% written by sim_gs/summarize.py; do not edit
\begin{table}[!htbp]
\centering\scriptsize
\caption{Group-sequential versions of SD23 on the paths of Table~\ref{S:tab:sim_paths} (2000 paths per row), with looks at
$n=631,1259,2512,5012,10^4$ ($L=5$) or $n=447,631,891,\dots,7079,10^4$ ($L=10$, ratio $10^{0.15}$). Percentage of paths on which
the set misses the effect at some look: $R_n$ at the ten looks of $L=10$; SD23 at level $0.05$ at every look;
SD23 at level $\alpha_k$ at look $k$, with $\alpha_k=\alpha/L$ (Bonferroni) or the increments of the O'Brien--Fleming-type
spending function (spending). Both allocations have $\sum_k\alpha_k=\alpha=0.05$. Standard errors are at most """ + f"{100 * se_unadj:.2f}" + r""" points for
SD23 at level $0.05$ and """ + f"{100 * se_gs:.2f}" + r""" points for the group-sequential sets.}\label{S:tab:sim_gs_miss}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}clrrrrrrr@{}}
\toprule
& & & \multicolumn{2}{c}{SD23, level $0.05$} & \multicolumn{2}{c}{SD23, Bonferroni} & \multicolumn{2}{c}{SD23, spending}\\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
$d$ & Truth & $R_n$ & $L=5$ & $L=10$ & $L=5$ & $L=10$ & $L=5$ & $L=10$\\
\midrule
""" + "\n".join(mrows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[!htbp]
\centering\scriptsize
\caption{Mean diameter of $R_n$ at the looks of Table~\ref{S:tab:sim_gs_miss}, and mean diameter of the group-sequential SD23
sets divided by that of $R_n$ on the same paths (-- : not a look of the design). Standard errors of the ratios are at most """ + f"{rse:.3f}" + r""".}\label{S:tab:sim_gs_diam}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}cll""" + "r" * len(SHOW) + r"""@{}}
\toprule
& & & \multicolumn{""" + str(len(SHOW)) + r"""}{c}{$n$}\\
\cmidrule(lr){4-""" + str(3 + len(SHOW)) + r"""}
$d$ & Truth & Set & """ + " & ".join(f"{n:,}".replace(",", "\\,") for n in SHOW) + r"""\\
\midrule
""" + "\n".join(drows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
os.makedirs(os.path.join(HERE, "tables"), exist_ok=True)
with open(os.path.join(HERE, "tables", "sim_gs.tex"), "w") as f:
    f.write(tex)
print("\n".join(CHK + [""] + NUM))
