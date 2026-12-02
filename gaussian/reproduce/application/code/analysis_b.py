"""Analysis B of the pre-specified application (protocol section 5, robustness 6(a)-(c)) on lt_spice_v1.

Run (from gaussian/reproduce; nothing is imported from the data folder):
    OMP_NUM_THREADS=1 nice -n 15 python3 -I application/code/analysis_b.py \
        <data dir>/lt_spice_v1  application
Writes <out>/results/analysis_b.json and <out>/results/analysis_b_report.txt.

Rows: all rows of the 18 non-pilot batches of experiments I and II (columns green, current_ls_raw only). Pilot batches are
dropped before any value is used. The calibration files III-1 and III-2 are read for the sd of current_ls_raw (5(d)).
Algorithm 2 is certsim.ratio.report (sim/certsim/ratio.py), called with centre=False: the
sequentially centred rows have mean zero (Section 2.1 of the article) and Algorithm 2 uses sums through the origin. The split of the
r axis (rho_R, rho_F), the first time of each reading and the needed ratio are recomputed here from the same sums, the same
c_n tables (ratio.CTable, ratio.lookup) and the same gate (ratio.gate_logN), and checked against report() at every grid n.
"""
import sys

import hashlib
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "sim")))
from certsim import ratio  # noqa: E402

SEED = 20261201
BATCH = 5500
NB = 20
EXP = {1: "exp_1_low_noise.csv", 2: "exp_2_noisy.csv"}
CAL = {"III-1": ("exp_3_spice_net_noise_1.csv", 13.592), "III-2": ("exp_3_spice_net_noise_2.csv", 37.921)}
PILOT = {1: [7, 17], 2: [5, 16]}
SIGMA_DOC = {1: 13.592, 2: 37.921}
R0_DECLARED = {1: 1.2177, 2: 6.3922}
ALPHA, M0 = 0.05, 5
RS = (1.0, 1.1, 1.25, 1.5, 2.0)
GRID = [10, 30, 100, 300, 1000, 3000, 10_000, 30_000, 100_000]
LAB = {0: "both fit", 1: "only forward", 2: "only reversed", 3: "neither fits",
       4: "undecided (only forward fits, gate closed)", 5: "undecided (only reversed fits, gate closed)"}
LAB_CODE = {"both fit": 0, "j->k": 1, "k->j": 2, "neither fits": 3, "undecided (only forward fits, gate closed)": 4,
            "undecided (only reversed fits, gate closed)": 5}


# ---------------------------------------------------------------- declared ratio r0 (5(c)), documented quantities only
def var_green():
    """Variance of round(Z), Z ~ N(60, 15^2) truncated to [0, 255]: p_k = P([k - 1/2, k + 1/2] cap [0, 255])."""
    k = np.arange(256)
    lo, hi = np.maximum(k - 0.5, 0.0), np.minimum(k + 0.5, 255.0)
    F = stats.norm(60, 15).cdf
    p = (F(hi) - F(lo)) / (F(255.0) - F(0.0))
    mu = float(p @ k)
    return float(p @ (k - mu) ** 2), mu, float(p.sum())


def declared_r0():
    V, mu, ps = var_green()
    out = {"var_green": V, "mean_green": mu, "sum_p": ps}
    for e in (1, 2):
        lam = SIGMA_DOC[e] ** 2 / V
        out[e] = dict(sigma_doc=SIGMA_DOC[e], err_var=SIGMA_DOC[e] ** 2, lambda0=lam, r0_computed=max(lam, 1 / lam),
                      r0_declared=R0_DECLARED[e])
    return out


# ---------------------------------------------------------------- rows, order and sequential centring (5(a))
def load(path, e):
    df = pd.read_csv(path, usecols=["green", "current_ls_raw"])
    assert len(df) == NB * BATCH
    b = np.arange(len(df)) // BATCH + 1
    keep = ~np.isin(b, PILOT[e])
    X = df.loc[keep, ["green", "current_ls_raw"]].to_numpy(float)   # recorded order
    return X, b[keep]


def seq_centre(X, batch, order):
    """Rows in the given order; within each batch the m-th row (m >= 2) becomes sqrt((m-1)/m)(x - mean of the m-1 earlier
    rows of the batch); the first row of each batch is dropped. Returns the centred rows in analysis order."""
    Xo, bo = X[order], batch[order]
    out = np.empty_like(Xo)
    keep = np.zeros(len(Xo), bool)
    s, m = {}, {}
    for t in range(len(Xo)):
        g = bo[t]
        c = m.get(g, 0)
        if c >= 1:
            mean = s[g] / c
            out[t] = math.sqrt(c / (c + 1)) * (Xo[t] - mean)
            keep[t] = True
            s[g] = s[g] + Xo[t]
        else:
            s[g] = Xo[t].copy()
        m[g] = c + 1
    return out[keep]


# ---------------------------------------------------------------- Algorithm 2 trajectories (same sums, tables and gate)
def trajectory(xj, xk, tabA, tabD):
    with np.errstate(divide="ignore", invalid="ignore"):   # n = 1: D = 0 and c_1 infinite; never selected (n >= m0)
        return _trajectory(xj, xk, tabA, tabD)


def _trajectory(xj, xk, tabA, tabD):
    n = np.arange(1, xj.size + 1)
    Sjj, Skk, Sjk = np.cumsum(xj * xj), np.cumsum(xk * xk), np.cumsum(xj * xk)
    D = Sjj * Skk - Sjk * Sjk
    lA, lB = np.log(Skk * Skk / D), np.log(Sjj * Sjj / D)
    la = np.array([ratio.lookup(int(d), *tabA.arrays) for d in n])
    ld = np.array([ratio.lookup(int(d), *tabD.arrays) for d in n])
    valid = n >= M0          # report_path starts the running maxima at n = m0
    neg = np.full(n.size, -np.inf)
    lrR = np.maximum.accumulate(np.where(valid, np.abs(lA) - la, neg))
    lrF = np.maximum.accumulate(np.where(valid, np.abs(lB) - la, neg))
    bnd = {k: np.exp(np.maximum.accumulate(np.where(valid, v - ld, neg)))
           for k, v in {"A": lA, "1/A": -lA, "B": lB, "1/B": -lB}.items()}
    phij = Sjj[M0 - 1] / M0
    R2 = Sjk * Sjk / (Sjj * Skk)
    gate = 0
    for t in range(M0 - 1, n.size):
        if ratio.gate_logN(int(n[t]), Sjj[t], R2[t], phij) >= math.log(1 / ALPHA):
            gate = int(n[t])
            break
    # same running maxima also from n = 2 (Algorithm 2 as printed starts at n = 2); reading check only
    v2 = n >= 2
    lrR2 = np.maximum.accumulate(np.where(v2, np.abs(lA) - la, neg))
    lrF2 = np.maximum.accumulate(np.where(v2, np.abs(lB) - la, neg))
    return dict(n=n, lA=lA, lB=lB, lrR=lrR, lrF=lrF, lrR2=lrR2, lrF2=lrF2, bnd=bnd, gate=gate)


def state(T, r, t):
    lr = math.log(r)
    er, ef = lr < T["lrR"][t], lr < T["lrF"][t]
    g = T["gate"] > 0 and T["n"][t] >= T["gate"]
    if er and ef:
        return 3
    if er:
        return 1 if g else 4
    if ef:
        return 2 if g else 5
    return 0


def first_time(T, r, code):
    """First n at which the reading at r has the given code (vectorised)."""
    lr = math.log(r)
    er, ef = lr < T["lrR"], lr < T["lrF"]
    g = (T["gate"] > 0) & (T["n"] >= T["gate"])
    s = np.where(er & ef, 3, np.where(er, np.where(g, 1, 4), np.where(ef, np.where(g, 2, 5), 0)))
    i = np.flatnonzero(s == code)
    return int(T["n"][i[0]]) if i.size else None


def split(rR, rF, gate_open):
    lo, hi = min(rR, rF), max(rR, rF)
    mid = ("only forward" if rF < rR else "only reversed") if gate_open else "undecided"
    return {"neither fits": [1.0, max(1.0, lo)] if lo > 1 else None,
            mid: [max(1.0, lo), hi] if hi > 1 and hi > lo else None,
            "both fit": [max(1.0, hi), "inf"]}


def run(X, batch, order, r0, tabA, tabD, label, scale_k=1.0, check_centre=False):
    Z = seq_centre(X, batch, order)
    xj, xk = Z[:, 0], Z[:, 1] * scale_k
    N = xj.size
    grid = [g for g in GRID if g < N] + [N]
    rs = tuple(sorted(set(RS) | {r0}))
    rep = ratio.report(xj, xk, rs=rs, alpha=ALPHA, centre=False, checkpoints=grid, m0=M0)
    T = trajectory(xj, xk, tabA, tabD)
    # consistency with report(): states at every grid n and r, gate time, displayed bounds
    assert rep["gate_time"] == T["gate"], (rep["gate_time"], T["gate"])
    for i, g in enumerate(grid):
        for r in rs:
            assert LAB_CODE[rep["output"][float(r)][i]] == state(T, r, g - 1), (label, g, r)
        for k in ("A", "1/A", "B", "1/B"):
            assert abs(rep["bounds"][k][i] / T["bnd"][k][g - 1] - 1) < 1e-9
    out = dict(label=label, N=N, gate_time=T["gate"], r0=r0, grid=[])
    for i, g in enumerate(grid):
        t = g - 1
        rR, rF = float(np.exp(T["lrR"][t])), float(np.exp(T["lrF"][t]))
        go = T["gate"] > 0 and g >= T["gate"]
        out["grid"].append(dict(
            n=g, A_hat=float(np.exp(T["lA"][t])), B_hat=float(np.exp(T["lB"][t])), needed_ratio=float(np.exp(-T["lB"][t])),
            needed_ratio_anytime_lb=float(T["bnd"]["1/B"][t]),
            bounds_c0125={k: float(T["bnd"][k][t]) for k in ("A", "1/A", "B", "1/B")},
            rho_R=rR, rho_F=rF, gate_open=bool(go), split=split(rR, rF, go),
            readings={str(r): LAB[state(T, r, t)] for r in RS}, reading_r0=LAB[state(T, r0, t)],
            rho_from_n2=dict(rho_R=float(np.exp(T["lrR2"][t])), rho_F=float(np.exp(T["lrF2"][t])))))
    out["first_only_forward_at_r0"] = first_time(T, r0, 1)
    out["first_neither_at_r0"] = first_time(T, r0, 3)
    out["first_only_reversed_at_r0"] = first_time(T, r0, 2)
    out["claim"] = out["first_only_forward_at_r0"] is not None
    out["first_only_forward"] = {str(r): first_time(T, r, 1) for r in RS}
    out["n_rho_F_exceeds_r0"] = (int(T["n"][np.flatnonzero(T["lrF"] > math.log(r0))[0]])
                                 if np.any(T["lrF"] > math.log(r0)) else None)
    out["ever"] = {str(k): v for k, v in rep["ever"].items()}
    out["rows_dropped_first_of_batch"] = int(len(X) - N)
    if check_centre:
        # reading check: the same stream with report(..., centre=True), the code default (claim rule only)
        rc = ratio.report(xj, xk, rs=(r0,), alpha=ALPHA, centre=True, checkpoints=grid, m0=M0)
        out["reading_check_centre_true"] = dict(output_r0=rc["output"][float(r0)], ever=rc["ever"][float(r0)],
                                                gate_time=rc["gate_time"])
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(data_dir, out_dir):
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True)
    res = {"code_sha256": sha(os.path.abspath(__file__)),
           "ratio_py_sha256": sha(os.path.join(HERE, "..", "..", "..", "sim", "certsim", "ratio.py")),
           "r0": declared_r0(), "calibration": {}, "exp": {}}
    tabA, tabD = ratio.CTable(ALPHA, 30_000_000), ratio.CTable(ALPHA / 4, 30_000_000)
    for nm, (f, ref) in CAL.items():
        d = pd.read_csv(os.path.join(data_dir, f), usecols=["current_ls_raw"])
        sd = float(d["current_ls_raw"].std(ddof=1))
        res["calibration"][nm] = dict(sd=sd, table7=ref, rel_diff=sd / ref - 1, rows=int(len(d)))
    for e, f in EXP.items():
        X, batch = load(os.path.join(data_dir, f), e)
        N0 = len(X)
        r0 = R0_DECLARED[e]
        E = {"rows": N0, "batches": sorted(set(batch.tolist()))}
        perm = lambda s: np.random.default_rng([SEED, 10 + e, s]).permutation(N0)
        E["primary"] = run(X, batch, perm(0), r0, tabA, tabD, "seed 0 (primary)", check_centre=True)
        E["robust"] = [run(X, batch, perm(s), r0, tabA, tabD, f"seed {s}") for s in (1, 2, 3, 4)]
        E["robust"].append(run(X, batch, np.arange(N0), r0, tabA, tabD, "recorded order"))
        E["robust"].append(run(X, batch, perm(0), r0, tabA, tabD, "current_ls_raw x 2 (seed 0)", scale_k=2.0))
        res["exp"][str(e)] = E
        print(f"exp {e}: claim at r0 = {E['primary']['claim']}, first only-forward at r0 = {E['primary']['first_only_forward_at_r0']}, "
              f"first neither = {E['primary']['first_neither_at_r0']}, gate = {E['primary']['gate_time']}", flush=True)
    with open(os.path.join(out_dir, "results", "analysis_b.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    write_report(res, os.path.join(out_dir, "results", "analysis_b_report.txt"))


def g4(x):
    return "none" if x is None else (f"{x:.5g}" if isinstance(x, float) else str(x))


def write_report(res, path):
    r = res["r0"]
    L = ["Analysis B, lt_spice_v1 (protocol section 5; robustness 6(a)-(c)). Generated by code/analysis_b.py "
         f"(sha256 {res['code_sha256'][:8]}...{res['code_sha256'][-7:]}); ratio.py sha256 {res['ratio_py_sha256'][:8]}...; "
         "full values in results/analysis_b.json.", "",
         f"Declared ratio (5(c)): Var(green) = {r['var_green']:.6g} (mean {r['mean_green']:.6g}); "
         + "; ".join(f"{'I' if e == 1 else 'II'}: sigma_doc^2 = {r[e]['err_var']:.6g}, lambda0 = {r[e]['lambda0']:.5f}, "
                     f"r0 computed {r[e]['r0_computed']:.5f}, declared {r[e]['r0_declared']}" for e in (1, 2)), "",
         "Calibration files (5(d)): " + "; ".join(f"{k}: sd {v['sd']:.6g} (Table 7 {v['table7']}, rel. diff {v['rel_diff']:.2g})"
                                                 for k, v in res["calibration"].items()), ""]
    for e, E in res["exp"].items():
        P = E["primary"]
        L.append(f"Experiment {'I' if e == '1' else 'II'}: rows {E['rows']} in batches {E['batches']}; after dropping the first "
                 f"row of each batch n_max = {P['N']}; r0 = {P['r0']}")
        for R in [P] + E["robust"]:
            L.append(f"  [{R['label']}] gate opens at n = {R['gate_time']}; first 'only forward' at r0: n = "
                     f"{g4(R['first_only_forward_at_r0'])}; first 'neither fits' at r0: n = {g4(R['first_neither_at_r0'])}; "
                     f"rho_F exceeds r0 first at n = {g4(R['n_rho_F_exceeds_r0'])}; claim green -> current_ls_raw made: {R['claim']}")
            for G in R["grid"]:
                if R is not P and G["n"] != R["N"]:
                    continue
                L.append(f"    n = {G['n']:>6}: rho_R = {G['rho_R']:.5g}, rho_F = {G['rho_F']:.5g}, gate {'open' if G['gate_open'] else 'closed'}; "
                         f"reading at r0: {G['reading_r0']}; at r = 1, 1.1, 1.25, 1.5, 2: "
                         + ", ".join(G["readings"][str(x)] for x in RS))
                L.append(f"              needed ratio 1/B_hat = {G['needed_ratio']:.5g} (anytime lower bound {G['needed_ratio_anytime_lb']:.5g}); "
                         f"A_hat = {G['A_hat']:.5g}; bounds at c(0.0125): A >= {G['bounds_c0125']['A']:.5g}, "
                         f"1/A >= {G['bounds_c0125']['1/A']:.4g}, B >= {G['bounds_c0125']['B']:.5g}, 1/B >= {G['bounds_c0125']['1/B']:.5g}")
            if "reading_check_centre_true" in R:
                L.append(f"    reading check, report(centre=True): r0 readings at the grid {R['reading_check_centre_true']['output_r0']}")
        L.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
