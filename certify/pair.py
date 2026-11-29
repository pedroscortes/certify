"""Certificate on a recorded pair with the final exact infimum and its minimiser; prior chosen by PRIOR."""
import math
import numpy as np
from . import certificate as RT
from .ranks import seq_u

PRIOR = "hybrid"          # "hybrid" or "implemented"
_cache = {}


def prior(N):
    k = (PRIOR, int(N) if PRIOR != "implemented" else 0)
    if k not in _cache:
        _cache[k] = RT.PRIORS[PRIOR](int(N))
    return _cache[k]


def one(xj, xk, seed, alpha=.05, nmin=10, final=True):
    """Test of R_k: (first certified n or -1, final log inf, minimiser, exact searches, lattice data, minimiser is a breakpoint)."""
    pr = prior(np.asarray(xj).size)
    xj, xk, rk, xi, ze, eta, exact, sc = RT.prep(xj, xk, seed)
    t, nex = RT.certifyG(xj, xk, rk, xi, eta, ze, sc, math.log(1 / alpha), nmin, exact, *pr.args())
    v = a = np.nan; p = -1
    if final:
        v, a, p = RT.exact_infG(xj, seq_u(rk, xi), xk, eta, ze, xj.size, exact, *pr.args())
    return int(t), float(v), float(a), int(nex), bool(exact), int(p)


def both(xc, xe, seed, final=True, alpha=.05):
    """Both directions at alpha each; output, first exclusion, stopping times and final values."""
    f = one(xc, xe, list(seed) + [0], alpha=alpha, final=final); r = one(xe, xc, list(seed) + [1], alpha=alpha, final=final)
    out = {(1, 0): "AGREE", (0, 1): "DISAGREE", (1, 1): "BOTH", (0, 0): "UNDECIDED"}[(int(f[0] > 0), int(r[0] > 0))]
    if out == "UNDECIDED": first = "none"
    elif out != "BOTH": first = out
    else: first = "AGREE" if f[0] < r[0] else ("DISAGREE" if r[0] < f[0] else "TIE")
    thr = math.log(1 / alpha)
    miss = int(final and ((f[0] < 0 and f[1] >= thr) or (r[0] < 0 and r[1] >= thr)))
    return dict(out=out, first=first, t_jk=f[0], t_kj=r[0], logE_jk=f[1], logE_kj=r[1], a_jk=f[2], a_kj=r[2], pt_jk=f[5], pt_kj=r[5],
                exact_slopes=f[4], nex=f[3] + r[3], monitor_miss=miss)
