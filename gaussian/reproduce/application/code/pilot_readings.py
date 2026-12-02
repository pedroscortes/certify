"""Second readings of two pilot definitions, to show whether a gated outcome depends on them (pilot rows only).

pilot.py makes choices the text of the written protocol does not fix exactly; this script computes the literal alternative
for the two that touch gated values:
  P4: residuals of the jittered counts with the chain coefficients of the unjittered counts (pilot.py refits after jittering).
  P6: (a) block term 550 (block mean)^2 as written (pilot.py uses the retained count of the block);
      (b) lags in recorded positions, pairs with a dropped singleton row left out, and block term 550 (block mean)^2.
If every gated pass/fail is the same under both readings, the outcome does not depend on the choice.

Run: OMP_NUM_THREADS=1 nice -n 15 python3 -I application/code/pilot_readings.py <data dir> <application dir>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pilot as pl  # noqa: E402  (same helpers, same seeds)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def p6_literal(series, blocks, gaps):
    """series: centred values at retained positions; blocks: block of each; gaps: positions (recorded) of each."""
    num = np.zeros(11)
    numg = np.zeros(11)
    den = 0.0
    N = 0
    D = 0.0
    nbl = 0
    for y, b, pos in zip(series, blocks, gaps):
        y = y - y.mean()
        den += y @ y
        N += len(y)
        for k in range(1, 11):
            num[k] += y[:-k] @ y[k:]
            full = np.full(pos.max() + 1, np.nan)
            full[pos] = y
            prod = full[:-k] * full[k:]
            numg[k] += np.nansum(prod)
        for i in np.unique(b):
            D += 550 * y[b == i].mean() ** 2
            nbl += 1
    sig2 = den / N
    D /= (nbl - len(series)) * sig2
    return num[1:] / den, numg[1:] / den, float(D)


def ok6(rho, D):
    return bool(abs(rho[0]) <= 0.05 and abs(rho.sum()) <= 0.1 and D <= 2)


def run(path, e):
    cols = pl.IR + ["green"]
    df = pd.read_csv(path, usecols=cols)
    bat = pl.PILOT_DECLARED[e]
    b_of = np.arange(len(df)) // pl.BATCH + 1
    P = df.loc[np.isin(b_of, bat)].copy()
    P["batch"] = b_of[np.isin(b_of, bat)]
    del df
    out = {}
    band = P[(P.green >= pl.BAND[0]) & (P.green <= pl.BAND[1])]
    X = band[pl.IR].to_numpy(float)
    keys = band[["batch", "green"]].to_numpy()
    S, C, n, G = pl.pooled_within(X, keys)
    ch = pl.chain(S)
    U = np.random.default_rng([pl.SEED, 9, e]).uniform(-0.5, 0.5, size=X.shape)
    _, Cj, _, _ = pl.pooled_within(X + U, keys)
    Ej = pl.residuals(Cj, ch)  # coefficients of the unjittered counts
    g = [pl.gauss_stats(Ej[:, k]) for k in range(3)]
    out["P4_no_refit"] = dict(value={f"e{k+1}": g[k] for k in range(3)},
                              pass_=bool(all(abs(x["skew"]) <= 0.3 and abs(x["exkurt"]) <= 0.5 and x["ks"] <= 0.03 for x in g)))
    p6 = {}
    for j in pl.IR:
        ser, blk, pos_l = [], [], []
        for b in bat:
            Bt = P[P.batch == b]
            pos = np.arange(len(Bt))
            Cb, _, gb, cnt = pl.centre(Bt[[j]].to_numpy(float), Bt[["green"]].to_numpy())
            keep = cnt[gb] > 1
            ser.append(Cb[keep, 0])
            blk.append(pos[keep] // 550)
            pos_l.append(pos[keep])
        rho_close, rho_gap, D550 = p6_literal(ser, blk, pos_l)
        p6[j] = dict(a_rho1=float(rho_close[0]), a_sum=float(rho_close.sum()), D_550=D550, a_pass=ok6(rho_close, D550),
                     b_rho1=float(rho_gap[0]), b_sum=float(rho_gap.sum()), b_pass=ok6(rho_gap, D550))
    out["P6_literal"] = dict(value=p6, pass_a=bool(all(v["a_pass"] for v in p6.values())),
                             pass_b=bool(all(v["b_pass"] for v in p6.values())))
    return out


def main(data_dir, out_dir):
    res = {f"exp{e}": run(os.path.join(data_dir, f), e) for e, f in pl.EXP.items()}
    with open(os.path.join(out_dir, "results", "pilot_readings.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
