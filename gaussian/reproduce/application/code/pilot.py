"""Pilot of the pre-specified application (protocol sections 1(e), 2, 3(a), 5(c)-(d)) on lt_spice_v1.

Run (from gaussian/reproduce; nothing is imported from the data folder):
    OMP_NUM_THREADS=1 nice -n 15 python3 -I application/code/pilot.py \
        <data dir>/lt_spice_v1  application
Writes <out>/PILOT_REPORT.txt and <out>/results/pilot.json.

Rows read with outcome values: the pilot batches only (I: 7, 17; II: 5, 16). The full files are read only for the
structure check P0 (column list, row counts, missing values, design columns, timestamp order), as section 1(e) states.
The calibration files III-1, III-2 are read in full for the sd of current_ls_raw (section 5(d), last sentence).
"""
import sys

# numba lives in the user site, which python3 -I drops; restore it at its usual place (before dist-packages),
# without the script directory or the working directory.
import itertools
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "sim")))
from certsim import ancestral  # noqa: E402  (code at the protocol commit, called unchanged)

SEED = 20261201
BATCH = 5500
NB = 20
BAND = (50, 70)
EXP = {1: "exp_1_low_noise.csv", 2: "exp_2_noisy.csv"}
CAL = {"III-1": "exp_3_spice_net_noise_1.csv", "III-2": "exp_3_spice_net_noise_2.csv"}
NEED = ["green", "ir_1", "ir_2", "ir_3", "led_2_uv", "led_3_uv", "current_ls_raw"]
DESIGN = {"red": 0, "blue": 0, "slope_f2": 0.0624, "slope_f3": 0.0624, "offset_current_ls": 2950}
SLOPES = ("slope_f2", "slope_f3")  # compared in single precision
SPS = {1: 4, 2: 7}
SIGMA_DOC = {1: 13.592, 2: 37.921}
R0 = {1: 1.2177, 2: 6.3922}
VGREEN = 224.963
PILOT_DECLARED = {1: [7, 17], 2: [5, 16]}
IR = ["ir_1", "ir_2", "ir_3"]
LOG20 = math.log(20.0)


def pilot_batches(e):
    return sorted(int(b) for b in np.random.default_rng([SEED, 0, e]).choice(20, size=2, replace=False) + 1)


# ---------------------------------------------------------------- P0 (structure only, no outcome values summarised)
def p0(path, e):
    df = pd.read_csv(path)
    out = {"file": os.path.basename(path), "rows": int(len(df))}
    out["columns_present"] = {c: c in df.columns for c in NEED}
    out["rows_expected"] = 110000 if e in (1, 2) else 5000
    out["missing"] = {c: int(df[c].isna().sum()) for c in NEED if c in df.columns}
    des = {}
    for c, v in DESIGN.items():
        if c in df.columns:
            u = np.unique(df[c].to_numpy())
            if c in SLOPES:  # equal after conversion to single precision
                same = bool(np.float32(u[0]) == np.float32(v))
            else:
                same = bool(abs(u[0] - v) < 1e-9)
            des[c] = {"documented": v, "values": [float(x) for x in u[:5]], "ok": bool(len(u) == 1 and same)}
    if e in SPS and "sps_current_ls" in df.columns:
        u = np.unique(df["sps_current_ls"].to_numpy())
        des["sps_current_ls"] = {"documented": SPS[e], "values": [float(x) for x in u[:5]],
                                 "ok": bool(len(u) == 1 and u[0] == SPS[e])}
    elif "sps_current_ls" in df.columns:
        des["sps_current_ls"] = {"documented": None, "values": [float(x) for x in np.unique(df["sps_current_ls"])[:5]],
                                 "ok": True}
    out["design"] = des
    if "timestamp" in df.columns:
        dt = np.diff(df["timestamp"].to_numpy(float))
        out["timestamp_strictly_increasing"] = bool(np.all(dt > 0))
        out["timestamp_nondecreasing"] = bool(np.all(dt >= 0))
    ok = (all(out["columns_present"].values()) and out["rows"] == out["rows_expected"]
          and all(v == 0 for v in out["missing"].values()) and all(d["ok"] for d in des.values())
          and out.get("timestamp_strictly_increasing", True))
    out["pass"] = bool(ok)
    return df, out


# ---------------------------------------------------------------- helpers on the pilot band
def centre(X, keys):
    """Subtract the stratum mean (strata = unique rows of keys); return centred X, number of strata."""
    g = pd.Series(list(map(tuple, keys))).astype("category").cat.codes.to_numpy().astype(np.int64)
    G = int(g.max()) + 1
    cnt = np.bincount(g, minlength=G).astype(float)
    M = np.stack([np.bincount(g, weights=X[:, j], minlength=G) for j in range(X.shape[1])], 1) / cnt[:, None]
    return X - M[g], G, g, cnt


def pooled_within(X, keys):
    C, G, g, cnt = centre(X, keys)
    n = X.shape[0]
    return C.T @ C / (n - G), C, n, G


def chain(S):
    s1 = S[0, 0]
    c2 = S[0, 1] / S[0, 0]
    s2 = S[1, 1] - S[0, 1] ** 2 / S[0, 0]
    c3 = S[1, 2] / S[1, 1]
    s3 = S[2, 2] - S[1, 2] ** 2 / S[1, 1]
    return dict(s1=s1, c2=c2, s2=s2, c3=c3, s3=s3)


def residuals(C, ch):
    return np.stack([C[:, 0], C[:, 1] - ch["c2"] * C[:, 0], C[:, 2] - ch["c3"] * C[:, 1]], 1)


def order_sums(S):
    """Sum of residual variances for each of the six orders (population form at S)."""
    res = {}
    for o in itertools.permutations(range(3)):
        tot = 0.0
        for p, k in enumerate(o):
            T = list(o[:p])
            v = S[k, k]
            if T:
                v -= S[k, T] @ np.linalg.solve(S[np.ix_(T, T)], S[T, k])
            tot += v
        res["".join(str(i + 1) for i in o)] = float(tot)
    return res


def separations(S):
    cM, anc, par = ancestral.null_costs(np.ascontiguousarray(S, dtype=float))
    ld = np.linalg.slogdet(S)[1]
    K = lambda c: 0.5 * 3 * math.log(c / 3) - 0.5 * ld
    return K(cM), {"12": K(anc[0, 1]), "23": K(anc[1, 2]), "13": K(anc[0, 2]),
                   "21": K(anc[1, 0]), "32": K(anc[2, 1]), "31": K(anc[2, 0])}


def gauss_stats(r):
    z = (r - r.mean()) / r.std()
    return dict(skew=float(stats.skew(r)), exkurt=float(stats.kurtosis(r)), ks=float(stats.kstest(z, "norm").statistic))


def autocorr_drift(series_by_batch, blocks_by_batch):
    """Pooled autocorrelations rho_1..rho_10 and drift statistic D (P6).
    series_by_batch: list of centred series in recorded order; blocks_by_batch: block index (0..9) of each element."""
    num = np.zeros(11)
    den = 0.0
    ys = []
    for y in series_by_batch:
        y = y - y.mean()  # batch mean of the centred series
        ys.append(y)
        den += y @ y
        for k in range(1, 11):
            num[k] += y[:-k] @ y[k:]
    rho = num[1:] / den
    N = sum(len(y) for y in ys)
    sig2 = den / N
    D = 0.0
    nblocks = 0
    for y, b in zip(ys, blocks_by_batch):
        for i in np.unique(b):
            m = y[b == i]
            D += len(m) * m.mean() ** 2
            nblocks += 1
    D /= (nblocks - len(ys)) * sig2
    return rho, float(D), nblocks


def ci_var(rss, df):
    return [float(rss / stats.chi2.ppf(0.95, df)), float(rss / stats.chi2.ppf(0.05, df))]


# ---------------------------------------------------------------- pilot of one experiment
def pilot(df, e):
    R = {}
    bat = pilot_batches(e)
    assert bat == PILOT_DECLARED[e], (bat, PILOT_DECLARED[e])
    R["pilot_batches"] = bat
    batch_of_row = np.arange(len(df)) // BATCH + 1
    R["confirmatory_rows"] = int(np.sum(~np.isin(batch_of_row, bat)))  # row count only
    R["confirmatory_batches"] = int(len(set(range(1, NB + 1)) - set(bat)))
    P = df.loc[np.isin(batch_of_row, bat)].copy()
    P["batch"] = batch_of_row[np.isin(batch_of_row, bat)]
    del df  # nothing else is read from the non-pilot rows
    R["pilot_rows"] = int(len(P))
    band = P[(P.green >= BAND[0]) & (P.green <= BAND[1])]
    X = band[IR].to_numpy(float)
    keys = band[["batch", "green"]].to_numpy()
    S, C, n, G = pooled_within(X, keys)
    df_w = n - G
    ch = chain(S)
    b2, b3 = ch["c2"], ch["c3"]
    bmin = min(abs(b2), abs(b3))
    R["band"] = dict(n_p=int(n), G=int(G), S_w=S.tolist(), **{k: float(v) for k, v in ch.items()}, b2=b2, b3=b3, b_min=bmin)
    E = residuals(C, ch)
    rss = (E ** 2).sum(0)
    dfs = [df_w, df_w - 1, df_w - 1]
    R["intervals90"] = {
        "s1": ci_var(rss[0], dfs[0]), "s2": ci_var(rss[1], dfs[1]), "s3": ci_var(rss[2], dfs[2]),
        "b2": [b2 - 1.645 * math.sqrt(rss[1] / dfs[1] / (C[:, 0] @ C[:, 0])), b2 + 1.645 * math.sqrt(rss[1] / dfs[1] / (C[:, 0] @ C[:, 0]))],
        "b3": [b3 - 1.645 * math.sqrt(rss[2] / dfs[2] / (C[:, 1] @ C[:, 1])), b3 + 1.645 * math.sqrt(rss[2] / dfs[2] / (C[:, 1] @ C[:, 1]))],
        "method": "Gaussian theory: chi-square for s_k (df n_p-G, n_p-G-1, n_p-G-1), normal for slopes, "
                  "normal for log ratios with se sqrt(2/df_i + 2/df_j)",
    }
    chk = {}

    # P1 saturation
    sat = ((band[IR].isin([0, 65535])).any(axis=1) | (band[["led_2_uv", "led_3_uv"]].isin([0, 4095])).any(axis=1))
    chk["P1"] = dict(value=int(sat.sum()), threshold="== 0", pass_=bool(sat.sum() == 0))

    # P2 resolution
    sd = [math.sqrt(ch["s1"]), math.sqrt(ch["s2"]), math.sqrt(ch["s3"])]
    led = [0.0624 * math.sqrt(S[0, 0]), 0.0624 * math.sqrt(S[1, 1])]
    chk["P2"] = dict(value=dict(sqrt_s=sd, led_sd=led), threshold="all >= 3",
                     pass_=bool(min(sd) >= 3 and min(led) >= 3))

    # P3 equal error variances
    s = np.array([ch["s1"], ch["s2"], ch["s3"]])
    spread = float(math.log(s.max() / s.min()))
    tol = float(min(bmin ** 2 / 2, math.log(1.25)))
    imax, imin = int(s.argmax()), int(s.argmin())
    se_lr = math.sqrt(2 / dfs[imax] + 2 / dfs[imin])
    osum = order_sums(S)
    best = sorted(osum.items(), key=lambda kv: kv[1])
    unique_123 = best[0][0] == "123" and best[1][1] > best[0][1]
    KM, Kc = separations(S)
    kmin = min(Kc["12"], Kc["23"], Kc["13"])
    p3i = spread <= tol
    p3ii = bool(unique_123 and KM <= kmin / 4)
    logratios = {f"log(s{i+1}/s{j+1})": [float(math.log(s[i] / s[j])),
                                          float(math.log(s[i] / s[j]) - 1.645 * math.sqrt(2 / dfs[i] + 2 / dfs[j])),
                                          float(math.log(s[i] / s[j]) + 1.645 * math.sqrt(2 / dfs[i] + 2 / dfs[j]))]
                 for i, j in [(1, 0), (2, 0), (2, 1)]}
    chk["P3"] = dict(value=dict(spread=spread, spread_ci90=[spread - 1.645 * se_lr, spread + 1.645 * se_lr], tol=tol,
                                log_ratios_with_ci90=logratios, order_sums=osum, best_order=best[0][0],
                                K_M=KM, K_claims=Kc, K_true_min=kmin, K_M_over_Kmin=KM / kmin if kmin > 0 else math.inf),
                     threshold="(i) spread <= tol = min(b_min^2/2, log 1.25); (ii) order 123 unique minimiser and K_M <= min(K12,K23,K13)/4",
                     pass_i=bool(p3i), pass_ii=p3ii, pass_=bool(p3i and p3ii))

    # P4 Gaussianity after uniform jitter on every count (ir_1, ir_2, ir_3 of the band rows, recorded order)
    U = np.random.default_rng([SEED, 9, e]).uniform(-0.5, 0.5, size=X.shape)
    Sj, Cj, _, _ = pooled_within(X + U, keys)
    Ej = residuals(Cj, chain(Sj))
    g4 = [gauss_stats(Ej[:, k]) for k in range(3)]
    g4_nojit = [gauss_stats(E[:, k]) for k in range(3)]
    p4 = all(abs(g["skew"]) <= 0.3 and abs(g["exkurt"]) <= 0.5 and g["ks"] <= 0.03 for g in g4)
    chk["P4"] = dict(value={f"e{k+1}": g4[k] for k in range(3)}, value_without_jitter={f"e{k+1}": g4_nojit[k] for k in range(3)},
                     threshold="|skew| <= 0.3, |exkurt| <= 0.5, KS <= 0.03 for each e_k", pass_=bool(p4))

    # P5 shared noise
    Pm = np.linalg.inv(S)
    rho = float(-Pm[0, 2] / math.sqrt(Pm[0, 0] * Pm[2, 2]))
    lhs = abs(rho) + 1.96 / math.sqrt(n - G - 1)
    rep = {}
    for tag, y, ledc, par in [("ir_2 link", "ir_2", "led_2_uv", "ir_1"), ("ir_3 link", "ir_3", "led_3_uv", "ir_2")]:
        rem = band[par].to_numpy(float) - band[ledc].to_numpy(float) / 0.0624
        Z, _, _, _ = centre(np.stack([band[y].to_numpy(float), band[ledc].to_numpy(float), rem], 1), keys)
        A = Z[:, 1:]
        coef, res_, _, _ = np.linalg.lstsq(A, Z[:, 0], rcond=None)
        sig2 = ((Z[:, 0] - A @ coef) ** 2).sum() / (n - G - 2)
        se = np.sqrt(np.diag(sig2 * np.linalg.inv(A.T @ A)))
        rep[tag] = dict(coef_led=float(coef[0]), coef_remainder=float(coef[1]), se_remainder=float(se[1]),
                        sd_remainder_within=float(Z[:, 2].std()))
    cur, _, _, _ = centre(band[["current_ls_raw"]].to_numpy(float), keys)
    rep["corr(e_j, current_ls_raw within)"] = [float(np.corrcoef(E[:, k], cur[:, 0])[0, 1]) for k in range(3)]
    chk["P5"] = dict(value=dict(rho=rho, lhs=lhs, rhs=bmin / 4), reported=rep,
                     threshold="|rho| + 1.96/sqrt(n_p-G-1) <= b_min/4", pass_=bool(lhs <= bmin / 4))

    # P6 independence (each pilot batch, all green levels, recorded order)
    p6 = {}
    p6_ok = True
    for j in IR:
        ser, blk = [], []
        for b in bat:
            Bt = P[P.batch == b]
            pos = np.arange(len(Bt))
            Cb, _, gb, cnt = centre(Bt[[j]].to_numpy(float), Bt[["green"]].to_numpy())
            keep = cnt[gb] > 1
            ser.append(Cb[keep, 0])
            blk.append(pos[keep] // 550)
        rho_k, D, nbl = autocorr_drift(ser, blk)
        ok = abs(rho_k[0]) <= 0.05 and abs(rho_k.sum()) <= 0.1 and D <= 2
        p6_ok &= bool(ok)
        p6[j] = dict(rho_1=float(rho_k[0]), sum_rho_1_10=float(rho_k.sum()), rho=rho_k.tolist(), D=D, blocks=nbl,
                     dropped_singleton_rows=int(sum(BATCH - len(x) for x in ser)), pass_=bool(ok))
    chk["P6"] = dict(value=p6, threshold="per j: |rho_1| <= 0.05, |rho_1+...+rho_10| <= 0.1, D <= 2", pass_=bool(p6_ok))

    # P7 homogeneity across the band
    halves = {}
    for nm, lo, hi in [("low", 50, 60), ("high", 61, 70)]:
        m = (band.green >= lo) & (band.green <= hi)
        Sh, _, nh, Gh = pooled_within(X[m.to_numpy()], keys[m.to_numpy()])
        halves[nm] = dict(n=int(nh), G=int(Gh), **{k: float(v) for k, v in chain(Sh).items()})
    lr = [float(math.log(halves["low"][f"s{k}"] / halves["high"][f"s{k}"])) for k in (1, 2, 3)]
    chk["P7"] = dict(value=dict(log_ratio_low_high=lr, halves=halves), threshold=f"|log ratio| <= log 1.2 = {math.log(1.2):.4f}",
                     pass_=bool(max(abs(x) for x in lr) <= math.log(1.2)))

    # P8 edge size against the cost bound
    Kanc, _ = ancestral.separation(ancestral.edges(3, (0, 1, b2), (1, 2, b3)), 1.0)
    p8 = {}
    for nm, (i, j) in {"12": (0, 1), "23": (1, 2), "13": (0, 2)}.items():
        K = float(Kanc[i, j])
        nlb = LOG20 / K if K > 0 else math.inf
        p8[nm] = dict(K=K, n_lb=nlb, window=[4 * nlb, 12 * nlb])
    chk["P8"] = dict(value=p8, threshold="12 n_lb <= 50,000 for at least one true claim",
                     pass_=bool(any(12 * v["n_lb"] <= 50000 for v in p8.values())))
    R["checks"] = chk
    R["predicted_class_rejection_rows"] = LOG20 / KM if KM > 0 else math.inf

    # Analysis B pilot quantities (5(c)-(d)): pilot batches, all rows, within-batch centring
    Bx, _, gB, _ = centre(P[["green", "current_ls_raw"]].to_numpy(float), P[["batch"]].to_numpy())
    nB = len(Bx)
    k = float(Bx[:, 0] @ Bx[:, 1] / (Bx[:, 0] @ Bx[:, 0]))
    rB = Bx[:, 1] - k * Bx[:, 0]
    sig = math.sqrt((rB @ rB) / (nB - len(bat) - 1))
    g2, _, _, _ = centre((P["green"].to_numpy(float) ** 2)[:, None], P[["batch"]].to_numpy())
    A2 = np.stack([Bx[:, 0], g2[:, 0]], 1)
    cf2, _, _, _ = np.linalg.lstsq(A2, Bx[:, 1], rcond=None)
    rB2 = Bx[:, 1] - A2 @ cf2
    q3 = float(1 - (rB2 @ rB2) / (rB @ rB))
    UB = np.random.default_rng([SEED, 9, e]).uniform(-0.5, 0.5, size=nB)
    q2 = gauss_stats(rB + UB)
    q2n = gauss_stats(rB)
    ser = [rB[P.batch.to_numpy() == b] for b in bat]
    blk = [np.arange(len(x)) // 550 for x in ser]
    rk, DB, _ = autocorr_drift(ser, blk)
    A_id = lambda sg: (k ** 2 * VGREEN + sg ** 2) ** 2 / (VGREEN * sg ** 2)
    R["B"] = dict(n=int(nB), slope_k=k, sigma_hat=sig, sigma_doc=SIGMA_DOC[e],
                  Q1=dict(value=abs(sig / SIGMA_DOC[e] - 1), threshold="<= 0.2", pass_=bool(abs(sig / SIGMA_DOC[e] - 1) <= 0.2)),
                  Q2=dict(value=q2, value_without_jitter=q2n, threshold="P4 thresholds",
                          pass_=bool(abs(q2["skew"]) <= 0.3 and abs(q2["exkurt"]) <= 0.5 and q2["ks"] <= 0.03)),
                  Q3=dict(value=q3, threshold="<= 0.01", pass_=bool(q3 <= 0.01)),
                  Q4=dict(value=dict(rho_1=float(rk[0]), sum_rho=float(rk.sum()), D=DB), threshold="P6 thresholds",
                          pass_=bool(abs(rk[0]) <= 0.05 and abs(rk.sum()) <= 0.1 and DB <= 2)),
                  r0=R0[e], A_sigma_hat=A_id(sig), A_sigma_doc=A_id(SIGMA_DOC[e]),
                  predicted_reading_at_r0="only forward" if R0[e] < A_id(sig) else "not identified at r0")
    if not R["B"]["Q1"]["pass_"]:
        lam = sig ** 2 / VGREEN
        r0h = max(lam, 1 / lam)
        R["B"]["r0_sigma_hat"] = r0h
        R["B"]["predicted_reading_at_r0_sigma_hat"] = "only forward" if r0h < A_id(sig) else "not identified"
    return R


def main(data_dir, out_dir):
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True)
    out = {"P0": {}, "pilot": {}, "calibration": {}}
    frames = {}
    for e, f in EXP.items():
        frames[e], out["P0"][f"exp{e}"] = p0(os.path.join(data_dir, f), e)
    for nm, f in CAL.items():
        d, out["P0"][nm] = p0(os.path.join(data_dir, f), 3)
        sdv = float(d["current_ls_raw"].std(ddof=1))
        sps = float(d["sps_current_ls"].iloc[0])
        ref = {4: 13.592, 7: 37.921}.get(int(sps))
        out["calibration"][nm] = dict(sd_current_ls_raw=sdv, sps=sps, table7=ref,
                                      rel_diff=(sdv / ref - 1) if ref else None,
                                      green_values=[float(x) for x in np.unique(d["green"])[:5]])
    for e in EXP:
        if not out["P0"][f"exp{e}"]["pass"]:
            out["pilot"][f"exp{e}"] = "P0 failed: analysis stops (protocol 1(e))"
            continue
        out["pilot"][f"exp{e}"] = pilot(frames.pop(e), e)
    # go / no-go (protocol 3(a))
    gates = {}
    for e in EXP:
        r = out["pilot"][f"exp{e}"]
        if isinstance(r, str):
            gates[e] = (False, ["P0"])
            continue
        failed = [c for c, v in r["checks"].items() if not v["pass_"]]
        gates[e] = (len(failed) == 0, failed)
    goI = gates[1][0]
    goII = goI and gates[2][0]
    out["decision"] = dict(A_on_I="GO" if goI else "NO-GO (fallback 3(b))", failed_I=gates[1][1],
                           A_replication_II="GO" if goII else "NOT RUN", failed_II=gates[2][1],
                           B="runs in both branches (section 5)")
    with open(os.path.join(out_dir, "results", "pilot.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    write_report(out, os.path.join(out_dir, "PILOT_REPORT.txt"))
    print(json.dumps(out["decision"], indent=1))


def f(x, p=4):
    return f"{x:.{p}g}" if isinstance(x, float) else str(x)


def write_report(out, path):
    L = ["Pilot report, lt_spice_v1 (protocol sections 1(e), 2, 3(a), 5(c)-(d)). Generated by code/pilot.py; full values in results/pilot.json.", ""]
    L.append("P0 structure")
    for k, v in out["P0"].items():
        L.append(f"  {k}: rows {v['rows']} (expected {v['rows_expected']}), columns present {all(v['columns_present'].values())}, "
                 f"missing {sum(v['missing'].values())}, design ok {all(d['ok'] for d in v['design'].values())}, "
                 f"timestamp strictly increasing {v.get('timestamp_strictly_increasing')}  -> {'PASS' if v['pass'] else 'FAIL'}")
        for c, d in v["design"].items():
            if not d["ok"]:
                L.append(f"      {c}: documented {d['documented']}, found {d['values']}")
    for e in (1, 2):
        r = out["pilot"][f"exp{e}"]
        L.append("")
        L.append(f"Experiment {'I' if e == 1 else 'II'}")
        if isinstance(r, str):
            L.append("  " + r)
            continue
        bd = r["band"]
        L.append(f"  pilot batches {r['pilot_batches']}; pilot rows {r['pilot_rows']}; confirmatory rows {r['confirmatory_rows']} "
                 f"in {r['confirmatory_batches']} batches (count only)")
        L.append(f"  band rows n_p = {bd['n_p']}, strata G = {bd['G']}")
        ci = r["intervals90"]
        L.append(f"  b2 = {f(bd['b2'])} [{f(ci['b2'][0])}, {f(ci['b2'][1])}], b3 = {f(bd['b3'])} [{f(ci['b3'][0])}, {f(ci['b3'][1])}], b_min = {f(bd['b_min'])}")
        for k in (1, 2, 3):
            L.append(f"  s{k} = {f(bd[f's{k}'])} [{f(ci[f's{k}'][0])}, {f(ci[f's{k}'][1])}]")
        L.append("  (90 percent intervals: " + ci["method"] + ")")
        for c, v in r["checks"].items():
            L.append(f"  {c}: {'PASS' if v['pass_'] else 'FAIL'}   threshold {v['threshold']}")
            L.append(f"      value {json.dumps(v['value'], default=float)[:1500]}")
            if "reported" in v:
                L.append(f"      reported (not gated) {json.dumps(v['reported'], default=float)}")
            if "value_without_jitter" in v:
                L.append(f"      without jitter (reported) {json.dumps(v['value_without_jitter'], default=float)}")
        p8 = r["checks"]["P8"]["value"]
        for nm, v in p8.items():
            L.append(f"  claim Anc({nm[0]},{nm[1]}): n_lb = {f(v['n_lb'])}, predicted window [{f(v['window'][0])}, {f(v['window'][1])}] rows")
        L.append(f"  predicted class-rejection time log(20)/K_M(S_w) = {f(r['predicted_class_rejection_rows'])} rows")
        B = r["B"]
        L.append(f"  B (green -> current_ls_raw), pilot rows {B['n']}: slope k = {f(B['slope_k'])}, sigma_hat = {f(B['sigma_hat'])}, "
                 f"sigma_doc = {B['sigma_doc']}; A(sigma_hat) = {f(B['A_sigma_hat'])}, A(sigma_doc) = {f(B['A_sigma_doc'])}, "
                 f"r0 = {B['r0']}: predicted reading at r0 = {B['predicted_reading_at_r0']}")
        for q in ("Q1", "Q2", "Q3", "Q4"):
            L.append(f"    {q}: {'met' if B[q]['pass_'] else 'NOT met'} (not gating) value {json.dumps(B[q]['value'], default=float)}; threshold {B[q]['threshold']}")
        if "r0_sigma_hat" in B:
            L.append(f"    Q1 failed: r0 with sigma_hat = {f(B['r0_sigma_hat'])}, predicted reading {B['predicted_reading_at_r0_sigma_hat']}")
    L.append("")
    L.append("Calibration files (sd of current_ls_raw, all rows)")
    for k, v in out["calibration"].items():
        L.append(f"  {k}: sps {v['sps']}, sd {f(v['sd_current_ls_raw'], 6)}, Table 7 {v['table7']}, relative difference "
                 f"{f(v['rel_diff']) if v['rel_diff'] is not None else 'n/a'}{'  -> above 1 percent' if v['rel_diff'] is not None and abs(v['rel_diff']) > 0.01 else ''}")
    L.append("")
    d = out["decision"]
    L.append(f"Decision (protocol 3(a)): analysis A on I: {d['A_on_I']} (failed: {d['failed_I'] or 'none'}); "
             f"replication on II: {d['A_replication_II']} (failed on II: {d['failed_II'] or 'none'}); analysis B: {d['B']}.")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
