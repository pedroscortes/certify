"""Simulations of the rank certificate (three priors) and monitored comparators.
  python simulate.py EXP [--pilot] [--shard k --nshards K] [--cells 0,3] [--out DIR]
EXP: level, time, misspec. Block b of cell c is seeded by SeedSequence(ROOT, spawn_key=(experiment id, c, b, pilot)) and
written to DIR/EXP[_pilot]/c<cell>_b<block>.npz; finished blocks are skipped; shard k of K runs blocks with index k mod K.
Raw columns (first certified n, -1 never, -2 not run):
  0..5   certificate j->k, k->j for the implemented, covered and hybrid priors (alpha/2 each direction)
  6, 7   pairwise likelihood ratio, cut log(2/alpha), every n from 10
  8..11  HSIC exclusion j->k, k->j; HSIC two-direction j->k, k->j (alpha/2), at looks
  12, 13 plug-in e-process c1 (predictable OLS slope), every n from 10, alpha/2
  14, 15 plug-in e-process c2 (current OLS slope), looks every 10 (level only)
"""
import argparse, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from certify import certificate as T, comparators as CB
from certify.data import rank_data, draw_seed

ROOT = 20261128
ALPHA = 0.05

LAWS_LEVEL = ("gauss", "laplace", "t5", "uniform", "gumbel")
LEVEL = []
for law in LAWS_LEVEL:
    for a in (0.0, 0.5, 2.0):
        LEVEL.append(dict(kind="reversed", law_j=law, law_k=law, b=a, nmax=1000, R=6000 if a == 0.5 else 2000, R_pilot=40))

# nmax for the true claim j -> k; the claim k -> j and the comparators are monitored to NNULL
NNULL = 4000
_NT = {("laplace", 2): 6000, ("laplace", 1): 6000, ("laplace", 0.5): 6000, ("laplace", 0.3): 8000, ("laplace", 0.2): 12000,
       ("t5", 2): 8000, ("t5", 1): 8000, ("t5", 0.5): 12000, ("t5", 0.3): 20000, ("t5", 0.2): 30000,
       ("uniform", 2): 6000, ("uniform", 1): 6000, ("uniform", 0.5): 6000, ("uniform", 0.3): 6000, ("uniform", 0.2): 8000,
       ("gumbel", 2): 6000, ("gumbel", 1): 6000, ("gumbel", 0.5): 6000, ("gumbel", 0.3): 8000, ("gumbel", 0.2): 12000}
TIME = [dict(kind="lingam", law_j=l, law_k=l, b=b, nmax=n, R=100 if (l, b) == ("t5", 0.2) else 200, R_pilot=3) for (l, b), n in _NT.items()]

MISSPEC = [dict(kind=k, b=b, nmax=2000, R=200, R_pilot=4) for k, b in
           (("tanh", 0), ("quadratic", 0.15), ("quadratic", 0.4), ("hetero", 0.3), ("hetero", 0.8), ("gauss_confounder", 0))]
MISSPEC += [dict(kind="rounded_gauss", b=1.0, unit=u, dequantise=m, nmax=1000, R=200, R_pilot=4)
            for u, m in ((1.0, "none"), (1.0, "null-response"), (0.5, "none"), (0.5, "null-response"))]

DESIGN = dict(level=dict(id=21, cells=LEVEL, block=100), time=dict(id=22, cells=TIME, block=5),
              misspec=dict(id=23, cells=MISSPEC, block=10))


def priors(N):
    return [T.implemented(), T.covered(N), T.hybrid(N)]


def k_level(c, rng, R):
    N = c["nmax"]; PR = priors(N); out = np.full((R, 16), -2, np.int64)
    looks = np.arange(20, N + 1, 20); a2 = ALPHA / 2; thr = math.log(1 / a2)
    for r in range(R):
        xj, xk = rank_data(c, rng, N); s = draw_seed(rng)
        for ip, p in enumerate(PR):
            out[r, 2 * ip] = T.one(xj, xk, [s, 0], p, a2)[0]; out[r, 2 * ip + 1] = T.one(xk, xj, [s, 1], p, a2)[0]
        out[r, 6], out[r, 7], _ = CB.lr_path(xj, xk, 10, N, thr)
        out[r, 8:12] = CB.hsic_path(xj, xk, looks, ALPHA)
        out[r, 12] = CB.plugin(xj, xk, [s, 0], PR[0], a2, "pred"); out[r, 13] = CB.plugin(xk, xj, [s, 1], PR[0], a2, "pred")
        out[r, 14] = CB.plugin(xj, xk, [s, 0], PR[0], a2, "cur"); out[r, 15] = CB.plugin(xk, xj, [s, 1], PR[0], a2, "cur")
    return out


def k_time(c, rng, R):
    N = c["nmax"]; PR = priors(N); out = np.full((R, 16), -2, np.int64)
    a2 = ALPHA / 2; thr = math.log(1 / a2); nn = min(N, NNULL); PN = priors(nn)
    looks = sorted({int(math.ceil(20 * 1.05 ** l)) for l in range(200) if 20 * 1.05 ** l <= nn})
    for r in range(R):
        xj, xk = rank_data(c, rng, N); s = draw_seed(rng)
        for ip, (p, q) in enumerate(zip(PR, PN)):
            out[r, 2 * ip] = T.one(xj, xk, [s, 0], p, a2)[0]
            out[r, 2 * ip + 1] = T.one(xk[:nn], xj[:nn], [s, 1], q, a2)[0]
        out[r, 6], out[r, 7], _ = CB.lr_path(xj, xk, 10, nn, thr)
        out[r, 8:12] = CB.hsic_path(xj, xk, looks, ALPHA, stop_first=True)
        out[r, 12] = CB.plugin(xj, xk, [s, 0], PR[0], a2, "pred"); out[r, 13] = CB.plugin(xk[:nn], xj[:nn], [s, 1], PR[0], a2, "pred")
    return out


def k_misspec(c, rng, R):
    N = c["nmax"]; PR = priors(N); out = np.full((R, 6), -2, np.int64)
    for r in range(R):
        xj, xk = rank_data(c, rng, N); s = draw_seed(rng)
        for ip, p in enumerate(PR):
            res = T.both(xj, xk, [s], p, ALPHA, True, c.get("dequantise", "none"))
            out[r, 2 * ip], out[r, 2 * ip + 1] = res["t_ce"], res["t_ec"]
    return out


KERN = dict(level=k_level, time=k_time, misspec=k_misspec)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(DESIGN)); ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--cells", default=None); ap.add_argument("--out", default="out")
    a = ap.parse_args()
    E = DESIGN[a.exp]; kern = KERN[a.exp]
    OUT = os.path.join(a.out, a.exp + ("_pilot" if a.pilot else "")); os.makedirs(OUT, exist_ok=True)
    cells = range(len(E["cells"])) if a.cells is None else [int(c) for c in a.cells.split(",")]
    cw = dict(E["cells"][cells[0]]); cw["nmax"] = 60 if a.exp != "time" else 200
    kern(cw, np.random.default_rng(0), 1)          # numba compilation outside the timed blocks
    t_all = time.time()
    for ci in cells:
        c = dict(E["cells"][ci]); R = c["R_pilot"] if a.pilot else c["R"]
        B = E["block"] if not a.pilot else 1; nb = math.ceil(R / B)
        for b in range(nb):
            if b % a.nshards != a.shard:
                continue
            f = os.path.join(OUT, f"c{ci:03d}_b{b:05d}.npz")
            if os.path.exists(f):
                continue
            r = min(B, R - b * B)
            rng = np.random.default_rng(np.random.SeedSequence(ROOT, spawn_key=(E["id"], ci, b, int(a.pilot))))
            t0 = time.process_time(); raw = kern(c, rng, r); cpu = time.process_time() - t0
            np.savez_compressed(f + ".tmp.npz", raw=raw, cpu=cpu, R=r)
            os.replace(f + ".tmp.npz", f)
        print(f"{a.exp} cell {ci} done", flush=True)
    print(f"{a.exp} shard {a.shard}/{a.nshards} wall {time.time() - t_all:.0f} s", flush=True)
