"""Rounding and dequantisation: how often the certificate excludes a null that is true before rounding.
  python rounding.py [REPS] [hybrid|implemented]
Designs (b = 1, unit-variance errors, both variables rounded to unit h): G latent Gaussian (both latent nulls true),
L latent LiNGAM with Laplace cause and error (the null of the wrong direction is true latently), R recorded values exactly
in the null. Treatments: raw; noise U(-h/2, h/2) on both variables; noise on the response of the null model only."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from certify import pair as rc
rc.PRIOR = sys.argv[2] if len(sys.argv) > 2 else "hybrid"

g = np.random.default_rng(20261126)
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20


def lap(n): return g.laplace(0, 1 / np.sqrt(2), n)


def test(eff, cau, seed):   # certificate against R = {cause independent of effect - a cause}; True if that null is excluded
    return rc.one(eff, cau, seed, final=False)[0] > 0


t0 = time.time()
for design, n, h in (("G", 1000, 1.0), ("G", 1000, 0.5), ("L", 1000, 1.0), ("L", 1000, 0.5), ("L", 1000, 0.25), ("R", 1000, 1.0), ("L", 3000, 1.0)):
    reps = REPS if n <= 1000 else max(4, REPS // 4)
    res = {k: 0 for k in ("raw", "both", "resp")}; resG = {k: [0, 0] for k in ("raw", "both")}
    for r in range(reps):
        if design == "R":
            xj = g.poisson(3, n).astype(float); xk = xj + g.integers(-2, 3, n)     # integer cause, residual on 5 integers, slope 1
            xjr, xkr = xj, xk
        else:
            xj = g.standard_normal(n) if design == "G" else lap(n); e = g.standard_normal(n) if design == "G" else lap(n); xk = xj + e
            xjr, xkr = h * np.round(xj / h), h * np.round(xk / h)
        U1, U2 = g.uniform(-h / 2, h / 2, (2, n))
        s = [20261126, r, int(n), int(100 * h), ord(design)]
        if design == "G":   # both nulls true: count each direction certified
            for k, (a, b) in (("raw", (xjr, xkr)), ("both", (xjr + U1, xkr + U2))):
                resG[k][0] += test(a, b, s + [0]); resG[k][1] += test(b, a, s + [1])
            continue
        # null R_j: cause x_j, effect x_k
        res["raw"] += test(xkr, xjr, s + [1])
        res["both"] += test(xkr + U2, xjr + U1, s + [1])
        res["resp"] += test(xkr + U2, xjr, s + [1])
    if design == "G": print(f"{design} n={n} h={h} reps={reps}: certificates (x_j->x_k, x_k->x_j) raw {resG['raw']}, dequantised both {resG['both']}  [{time.time() - t0:.0f}s]", flush=True)
    else: print(f"{design} n={n} h={h} reps={reps}: true null excluded: raw {res['raw']}, dequantised both {res['both']}, noise on null response only {res['resp']}  [{time.time() - t0:.0f}s]", flush=True)
