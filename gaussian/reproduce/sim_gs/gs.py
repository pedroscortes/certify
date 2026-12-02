"""Group-sequential version of the fixed-n confidence set of Strieder and Drton (2023, Theorem 4.1; SD23) on the paths of
Supplement Table S.5 (experiment range_paths of ../../sim/certsim/design.py), against the range R_n at the same n.

Paths. The seven cells of range_paths (d = 3: strong, weak complete, strong cancelling, no edge; d = 2: b = 0.5, b = 2 *
1000^(-1/4), no edge), 2000 paths each, are regenerated draw for draw: block b of cell ci uses
SeedSequence(20261126, spawn_key=(17, ci, b, 0)), 100 paths per block, and the draws of the original kernel
(experiments2.k_range_paths) in the same order. The 61 looks of that kernel are recomputed on every path (R_n and SD23 at
alpha = 0.05), and the per-path results are compared with the stored raw blocks ../../sim/out/design/full/range_paths
(check() in summarize.py). The simulation code there is imported read-only; the numba cache goes to NUMBA_CACHE_DIR.

Group-sequential designs (looks are points of the 61-point grid n = round(10^(1 + k/20)), so they lie on the same paths):
  L = 5 : n = 631, 1259, 2512, 5012, 10000           (ratio 10^0.3, about 2; first look about n_L / 16)
  L = 10: n = 447, 631, 891, ..., 7079, 10000       (ratio 10^0.15, about sqrt 2)
Allocations of alpha = 0.05 over the looks (SD23 at look k is computed at level alpha_k, chi-square quantiles by isf):
  bonf : alpha_k = alpha / L
  spend: alpha_k = f(t_k) - f(t_{k-1}), t_k = n_k / n_L, f(0) = 0, f(t) = 2 - 2 Phi(z_{1-alpha/2} / sqrt(t))
         (the Lan-DeMets O'Brien-Fleming-type spending function; sum_k alpha_k = f(1) = alpha).
Validity of both: P(some look misses) <= sum_k P(look k misses) <= sum_k alpha_k = alpha, where the second inequality is the
level of SD23 at one fixed n (asymptotic, as n_k -> infinity with the ratios n_k / n_L fixed). No joint law of the looks is used.

Output: out/c<cell>_b<block>.npz with, per path,
  orig  (R, 3): miss of R_n at some of the 61 looks, miss of SD23 at some of the 61 looks, first n at which R_n is empty (0 never)
  rn    (R, 10, 3): R_n at the ten L = 10 looks: cover, diameter, empty
  sd05  (R, 10, 2): SD23 at alpha = 0.05 at the same looks: cover, diameter
  gs_<L>_<alloc> (R, L, 2): SD23 at alpha_k at the looks of the design: cover, diameter
Run (one process per cell; resumes from existing blocks):
  OMP_NUM_THREADS=1 NUMBA_CACHE_DIR=$HOME/.cache/certsim_numba nice -n 15 python3 -B gs.py --cell 4 [--blocks 0,1]
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.normpath(os.path.join(HERE, "..", "..", "sim"))
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.expanduser("~/.cache/certsim_numba"))
sys.dont_write_bytecode = True
sys.path.insert(0, SIM)
import numpy as np
from scipy.stats import chi2, norm
from certsim import design as DZ, experiments2 as X2, range3 as R3

ALPHA = 0.05
EXP = DZ.DESIGN["range_paths"]
GRID = np.unique(np.round(np.geomspace(10, 10**4, 61)).astype(int))      # the 61 looks of k_range_paths
IDX = {5: list(range(36, 61, 6)), 10: list(range(33, 61, 3))}            # grid indices of the looks
LOOKS = {L: [int(GRID[k]) for k in IDX[L]] for L in IDX}
POS10 = {L: [IDX[10].index(k) for k in IDX[L]] for L in IDX}             # position of each look among the L = 10 looks
ALLOC = ("bonf", "spend")
OUT = os.path.join(HERE, "out")


def obf_spend(t, alpha=ALPHA):
    return 2.0 * norm.sf(norm.isf(alpha / 2) / math.sqrt(t))


def alphas(L, alloc):
    if alloc == "bonf":
        return [ALPHA / L] * L
    t = [n / LOOKS[L][-1] for n in LOOKS[L]]
    f = [0.0] + [obf_spend(x) for x in t]
    f[-1] = ALPHA                                                         # f(1) = alpha exactly
    return [f[k + 1] - f[k] for k in range(L)]


def sd23(d, W, n, i, j, a):
    """SD23 (Theorem 4.1) at level a on the scatter matrix W of n rows; 7-slot set of range3."""
    S = W / n
    o = np.empty(7)
    o[:] = np.nan
    if d == 3:
        R3.sd23_d3(S, i, j, n, chi2.isf(a, 3), chi2.isf(a, 2), o)
        return o
    P = S if (i, j) == (0, 1) else S[::-1, ::-1]                          # comparators.sd23_set with isf quantiles
    s11, s12, s22 = P[0, 0], P[0, 1], P[1, 1]
    qf, qr = s11 + s22 - s12**2 / s11, s11 + s22 - s12**2 / s22
    qm = min(qf, qr)
    h2 = (qm * math.exp(chi2.isf(a, 2) / (2 * n)) - qf) / s11
    if h2 >= 0:
        o[0], o[1] = s12 / s11 - math.sqrt(h2), s12 / s11 + math.sqrt(h2)
    inside0 = (o[0] <= 0) and (o[1] >= 0)
    o[6] = 1.0 if (inside0 or 2 * n * math.log(qr / qm) <= chi2.isf(a, 1)) else 0.0
    return o


DESIGNS = [(L, al, alphas(L, al)) for L in (5, 10) for al in ALLOC]


def kernel(c, rng, R):
    """k_range_paths (experiments2.py) draw for draw, with the group-sequential sets added at the looks of IDX."""
    A, i, j, tau = X2.range_truth(c)
    d = c["d"]
    looks = np.unique(np.round(np.geomspace(c.get("n_first", 10), c["nmax"], c.get("looks", 61))).astype(int))
    assert np.array_equal(looks, GRID)
    orig = np.zeros((R, 3))
    rn = np.zeros((R, 10, 3))
    sd05 = np.zeros((R, 10, 2))
    gs = {f"gs_{L}_{al}": np.zeros((R, L, 2)) for L, al, _ in DESIGNS}
    for r in range(R):
        W1 = R3.wishart(rng, R3.N0, A, 1)[0]; W2 = np.zeros((d, d)); n2 = 0; miss = [0, 0]; first_empty = 0
        for k, n in enumerate(looks):
            m = n - R3.N0
            if m > n2:
                W2 = W2 + R3.wishart(rng, m - n2, A, 1)[0] if m - n2 >= d else W2 + sum(np.outer(v, v) for v in rng.standard_normal((m - n2, d)) @ A.T)
                n2 = m
            sets = X2._sets(d, W1, W2, n2, i, j, n)
            for q, s in enumerate((sets[0], sets[2])):
                if not R3.covers(s, tau): miss[q] = 1
            if first_empty == 0 and R3.is_empty(sets[0]): first_empty = n
            if k in IDX[10]:
                p = IDX[10].index(k)
                rn[r, p] = R3.covers(sets[0], tau), R3.diam(sets[0]), R3.is_empty(sets[0])
                sd05[r, p] = R3.covers(sets[2], tau), R3.diam(sets[2])
                for L, al, a in DESIGNS:
                    if k in IDX[L]:
                        s = sd23(d, W1 + W2, n, i, j, a[IDX[L].index(k)])
                        gs[f"gs_{L}_{al}"][r, IDX[L].index(k)] = R3.covers(s, tau), R3.diam(s)
        orig[r] = miss[0], miss[1], first_empty
    return dict(orig=orig, rn=rn, sd05=sd05, **gs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", type=int, required=True)
    ap.add_argument("--blocks", default=None)
    a = ap.parse_args()
    c = EXP["cells"][a.cell]
    B = EXP["block"]; nb = math.ceil(c["R"] / B)
    blocks = range(nb) if a.blocks is None else [int(x) for x in a.blocks.split(",")]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for b in blocks:
        f = os.path.join(OUT, f"c{a.cell:03d}_b{b:05d}.npz")
        if os.path.exists(f):
            continue
        r = min(B, c["R"] - b * B)
        rng = np.random.default_rng(np.random.SeedSequence(DZ.ROOT, spawn_key=(EXP["id"], a.cell, b, 0)))
        t1 = time.process_time(); raw = kernel(c, rng, r); cpu = time.process_time() - t1
        np.savez_compressed(f + ".tmp.npz", cpu=cpu, R=r, **raw)
        os.replace(f + ".tmp.npz", f)
    print(f"cell {a.cell} ({c['d']}, {c['truth']}) blocks {len(blocks)} wall {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
