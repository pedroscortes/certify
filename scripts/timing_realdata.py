"""CPU time and exact sweeps of the hybrid certificate on the public pairs (alpha/2 per direction, rows and seeds of
realdata.py half) and on the Causal Chambers primary runs (rows and seeds of chambers.py).
  python timing_realdata.py PAIRS.npz CHAMBERS_DATA OUTDIR      (writes OUTDIR/realdata_timing.csv)"""
import csv, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from certify import certificate as T, pair as L
import chambers as C

ALPHA = 0.05


def main(pairs, data, outd):
    out = []
    # public pairs, alpha/2 per direction
    L.PRIOR = "hybrid"
    Z = np.load(pairs, allow_pickle=False)
    INFO = json.loads(str(Z["info"])); S0 = 20261125; NMAX = 5000
    x0, y0 = Z["x0"], Z["y0"]; L.one(x0[:60], y0[:60], [S0, 0, 0, 0], alpha=0.025, final=False)   # compile
    for i, inf in enumerate(INFO):
        if inf["id"] == "flightsAll": continue
        xa, ya = Z[f"x{i}"], Z[f"y{i}"]; p = np.random.default_rng([S0, 0]).permutation(len(xa))[:NMAX]
        x, y = xa[p], ya[p]; rec = dict(set="ng", id=inf["id"], N=len(p))
        for d, (u, v, sd) in enumerate(((x, y, 0), (y, x, 1))):
            L.prior(len(p))
            w0 = time.perf_counter(); t0 = time.process_time(); o = L.one(u, v, [S0, 0, i, sd], alpha=0.025, final=False)
            rec[f"cpu{d}"] = time.process_time() - t0; rec[f"wall{d}"] = time.perf_counter() - w0; rec[f"t{d}"] = o[0]; rec[f"nex{d}"] = o[3]
        rec["out"] = {(1, 0): "AGREE", (0, 1): "DISAGREE", (1, 1): "BOTH", (0, 0): "UNDECIDED"}[(int(rec["t0"] > 0), int(rec["t1"] > 0))]
        out.append(rec); print(json.dumps(rec), flush=True)
    # Causal Chambers primary runs: seed 0, alpha/2 per direction
    C.set_data(data)
    jobs = [("C1", C.c1(), c, e) for c, e in C.C1_PAIRS]
    b1, _ = C.c3_blocks(); jobs += [("C3", b1, c, e) for c, e in C.C3_PAIRS]
    for s, df, c, e in jobs:
        n = len(df); p0 = C.rows(n, 0); x = df[c].values.astype(float)[p0]; y = df[e].values.astype(float)[p0]; N = len(p0)
        P = T.hybrid(N); rec = dict(set="pos_" + s, id=f"{c}->{e}", N=N)
        for d, (u, v, sd) in enumerate(((x, y, 0), (y, x, 1))):     # seeds of certificate.both: [0, 0], [0, 1]
            w0 = time.perf_counter(); t0 = time.process_time(); o = T.one(u, v, [0, sd], P, ALPHA / 2, 10)
            rec[f"cpu{d}"] = time.process_time() - t0; rec[f"wall{d}"] = time.perf_counter() - w0; rec[f"t{d}"] = o[0]; rec[f"nex{d}"] = o[1]
        rec["out"] = {(1, 0): "AGREE", (0, 1): "DISAGREE", (1, 1): "BOTH", (0, 0): "UNDECIDED"}[(int(rec["t0"] > 0), int(rec["t1"] > 0))]
        out.append(rec); print(json.dumps(rec), flush=True)
    os.makedirs(outd, exist_ok=True)
    with open(os.path.join(outd, "realdata_timing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
