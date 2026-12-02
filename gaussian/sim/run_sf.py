"""Runs with a data-chosen prior scale (the first three rows). Nothing written by run.py or run_design.py is touched.
  python3 run_sf.py EXP [--shard k --nshards K]     EXP in loc_time, loc_level, loc_off, range_split
Outputs: out/v2/EXP/c<cell>_b<block>.npz (resumable, blocks with index k mod K), then python3 merge_sf.py.
Seeds: SeedSequence(20261127, spawn_key=(experiment id, cell, block)).
  loc_time   = experiment ii of config.FULL (Table sim_loc): forward truth, stop at the first certificate, cap 2e8
  loc_level  = experiment i of config.FULL (Tables sim_monitor, sim_speed, Figure sim_monitoring): reversed truth, every n
  loc_off    = experiment iv of config.FULL (Table sim_evoff (a)): forward truth with unequal variances, n <= 5000
  range_split = range column of experiment iii (Table sim_split, Figure sim_ranges(b)): R_n with the prior scale from the
               first three rows (likelihood on the other n - 3) and, on the same draws, R_n with the true scale on all n rows
Run under: source env.sh; nice -n 19 (one thread per process)."""
import argparse, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from certsim import certificate as C, certificate_sf as SF, comparators as Q, config as cfg
from certsim.range import effect_range, diameter, covers

ROOT = 20261127
THR = math.log(1 / cfg.ALPHA)
F = cfg.FULL


def cells_loc_time():
    return [dict(b=b, R=F["ii"]["R"][b], cap=F["ii"]["cap"], L=C.chol(C.sigma_forward(b)), stop_first=True) for b in F["ii"]["b"]]


def cells_loc_level():
    return [dict(a=a, R=R, cap=nmax, L=C.chol(C.sigma_reversed(a)), stop_first=False) for a, nmax, R in F["i"]["cells"]]


def cells_loc_off():
    c = F["iv"]
    cl = [(b, r) for b in c["b"] for r in c["r"]] + list(c["eq"])
    return [dict(b=b, r=r, R=c["R"], cap=max(c["n"]), L=C.chol(C.sigma_forward(b, 1.0, r)), stop_first=False) for b, r in cl]


def cells_range_split():
    c = F["iii"]; out = []
    for n in c["n"]:
        for h in c["h"]:
            for truth in ("forward", "reversed"):
                if not (h == 0 and truth == "reversed"):
                    out.append(dict(n=n, h=h, truth=truth, R=c["R"]))
    return out


EXPS = dict(loc_time=(21, cells_loc_time, 250), loc_level=(22, cells_loc_level, 300), loc_off=(23, cells_loc_off, 2000),
            range_split=(24, cells_range_split, 40_000))


def kern_loc(c, rng, r):
    o, g = SF.run_paths_sf(rng, r, *c["L"], c["cap"], c["stop_first"], cfg.NU, cfg.ETA, THR, SF.N0)
    return np.c_[o, g]


def kern_range(c, rng, r):
    """Per replicate: [diam, cover, empty, claim12, claim21] for the scale-free range, then the same five for the
    true-scale range (psi0 = 1, all n rows), on the same draws."""
    n, h, truth = c["n"], c["h"], c["truth"]
    e = h * n ** -.25
    Sig = (C.sigma_forward if truth == "forward" else C.sigma_reversed)(e)
    psi = e if truth == "forward" else 0.0
    a = Q.wishart(rng, 3, Sig, r)            # second moments of the first 3 rows
    b = Q.wishart(rng, n - 3, Sig, r)        # of the remaining n - 3 rows
    g = (a[0] + a[2]) / 2                    # tr(W_first) / (n0 d) with W = 3 * second moments
    m = n - 3
    Ssf = (b[0] / g, b[1] / g, b[2] / g, b[3] / g**2)
    s = tuple((3 * u + m * v) / n for u, v in zip(a[:3], b[:3]))
    Sor = (*s, s[0] * s[2] - s[1] ** 2)
    res = []
    for (nn, S) in ((m, Ssf), (n, Sor)):
        A = effect_range(nn, *S, psi0=1.0, nu=3.0)
        B = effect_range(nn, S[2], S[1], S[0], S[3], psi0=1.0, nu=3.0)
        f, gg = Q.decisions((A, B))
        res += [diameter(*A), covers(psi, *A).astype(float), np.isnan(A[0]) & ~A[2], f, gg]
    return np.column_stack([np.asarray(x, float) for x in res])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    eid, cf, B = EXPS[a.exp]
    cells = cf()
    kern = kern_range if a.exp == "range_split" else kern_loc
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "v2", a.exp); os.makedirs(OUT, exist_ok=True)
    if kern is kern_loc:
        kern(dict(cells[0], cap=60), np.random.default_rng(0), 1)   # compile outside the timed blocks
    t_all = time.time()
    k = 0
    for ci, c in enumerate(cells):
        blk = 100 if (a.exp == "loc_level" and c["cap"] >= 1_000_000) else B
        for bi in range(math.ceil(c["R"] / blk)):
            k += 1
            if (k - 1) % a.nshards != a.shard:
                continue
            f = os.path.join(OUT, f"c{ci:03d}_b{bi:05d}.npz")
            if os.path.exists(f):
                continue
            r = min(blk, c["R"] - bi * blk)
            rng = np.random.default_rng(np.random.SeedSequence(ROOT, spawn_key=(eid, ci, bi)))
            t0 = time.process_time(); raw = kern(c, rng, r); cpu = time.process_time() - t0
            np.savez_compressed(f + ".tmp.npz", raw=raw, cpu=cpu, R=r)
            os.replace(f + ".tmp.npz", f)
        print(f"{a.exp} cell {ci} done", flush=True)
    print(f"{a.exp} shard {a.shard}/{a.nshards} wall {time.time() - t_all:.0f} s", flush=True)
