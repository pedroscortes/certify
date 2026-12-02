"""Sketch for d >= 4: certified {psi : T(psi) < cut} for any d (plain Python, not optimised).

Fix a class: prefix set P (nodes before i), ordered middle m_1..m_q, the rest after j. V_i, V_l, V_j = residual variances of
i, m_l, j in this order, c_l = effect of m_l on j in the fitted model, centre = effect of i on j in the fitted model.
Substituting a_l = bhat_l'v_l + z_l sqrt(W_l), W_1 = 1/V_i, W_{l+1} = W_l (1 + z_l^2 / V_l) (block inverse), the condition
T < cut becomes |z|^2 < rho = cut - T0, z in R^{q+1}, and
    psi - centre = sum_l c_l z_l sqrt(W_l) + z_{q+1} sqrt(W_{q+1}).
The set is the image of a ball under a continuous odd function: an interval symmetric about the centre. Half-width:
    cap   = sqrt(rho/V_i) sqrt( sum_l c_l^2 prod_{k<l} (1 + rho/V_k) + prod_k (1 + rho/V_k) )    (upper bound, always safe)
    floor = sqrt(rho/V_i) sqrt( 1 + sum_l c_l^2 )                                                (lower bound)
so cap/floor <= prod_k (1 + rho/V_k)^(1/2) = 1 + O(rho). Refinement: q = 1 exact (concave), q = 2 branch and bound in x1 = z_1^2
with the exact concave inner maximum over x2; q >= 3: cap (or one-level branching in x1)."""
import itertools, math
import numpy as np
from numba import njit
from range_d3 import half_width_C


def rss(S, k, P):
    P = list(P)
    if not P: return S[k, k], np.zeros(0)
    b = np.linalg.solve(S[np.ix_(P, P)], S[P, k])
    return S[k, k] - S[P, k] @ b, b


@njit(cache=True)
def hw_q2(c1, c2, rho, V1, V2, tol=1e-6, maxcell=200000):
    """Upper bound on max c1 sqrt(x1) + sqrt(1+x1/V1) H(rho - x1), H(r) = max_{x2<=r} c2 sqrt(x2) + sqrt((r-x2)(1+x2/V2)).
    Best-first is not needed: cells (in sqrt(x1)) are halved until every bound is within tol of the best attained value."""
    sr = math.sqrt(rho)
    lo = np.empty(maxcell); hi = np.empty(maxcell)
    lo[0], hi[0], top = 0.0, sr, 1
    best, up, n = 0.0, 0.0, 0
    while top > 0:
        top -= 1
        a, b = lo[top], hi[top]
        n += 1
        mid = 0.5 * (a + b)
        r = rho - mid * mid
        if r > 0:
            best = max(best, c1 * mid + math.sqrt(1 + mid * mid / V1) * half_width_C(c2, r, V2)[1])
        ub = c1 * b + math.sqrt(1 + b * b / V1) * half_width_C(c2, max(rho - a * a, 1e-300), V2)[0]
        if ub <= best * (1 + tol) or top + 2 >= maxcell or n > 2000000:
            up = max(up, ub)
        else:
            lo[top], hi[top] = a, mid; top += 1
            lo[top], hi[top] = mid, b; top += 1
    return up, best, n


def level_set_d(S, i, j, cut, refine=True):
    """List of (class, centre, floor, half-width used, cap) and the flag for an isolated 0."""
    d = len(S); oth = [k for k in range(d) if k not in (i, j)]
    cache = {}

    def V(k, P):
        key = (k, frozenset(P))
        if key not in cache: cache[key] = rss(S, k, sorted(P))
        return cache[key][0]
    from functools import lru_cache

    @lru_cache(None)
    def arrange(base, rest):
        """min over orders of the nodes in rest, placed after the set base, of the sum of residual variances."""
        if not rest: return 0.0
        return min(V(k, base) + arrange(base | {k}, rest - {k}) for k in rest)
    res = []
    for r in range(len(oth) + 1):
        for pre in itertools.combinations(oth, r):
            left = [k for k in oth if k not in pre]
            for q in range(len(left) + 1):
                for mid in itertools.permutations(left, q):
                    suf = frozenset(left) - frozenset(mid)
                    P = list(pre) + [i] + list(mid)
                    T0 = arrange(frozenset(), frozenset(pre)) + V(i, pre) + V(j, P)
                    Vm = [V(m, list(pre) + [i] + list(mid[:l])) for l, m in enumerate(mid)]
                    T0 += sum(Vm) + arrange(frozenset(P + [j]), suf)
                    rho = cut * (1 + 1e-11) - T0
                    if rho <= 0: continue
                    # fitted effects of i and of each m_l on j through the middle nodes
                    nodes = [i] + list(mid) + [j]
                    Mf = np.zeros((q + 2, q + 2))
                    for l in range(1, q + 2):
                        Q = list(pre) + nodes[:l]
                        Mf[l, :l] = rss(S, nodes[l], Q)[1][len(pre):]
                    eff = np.linalg.inv(np.eye(q + 2) - Mf)[-1]
                    c, g, Vi = np.abs(eff[1:-1]), eff[0], V(i, pre)
                    Pi = np.cumprod(np.r_[1.0, 1 + rho / np.array(Vm)]) if q else np.ones(1)
                    cap = math.sqrt(rho / Vi * (float((c**2 * Pi[:-1]).sum()) + Pi[-1]))
                    floor = math.sqrt(rho / Vi * (1 + float((c**2).sum())))
                    hw = cap
                    if refine and q == 1: hw = min(cap, half_width_C(c[0], rho, Vm[0])[0] / math.sqrt(Vi))
                    if refine and q == 2: hw = min(cap, hw_q2(c[0], c[1], rho, Vm[0], Vm[1])[0] / math.sqrt(Vi))
                    res.append(((pre, mid), g, floor, hw, cap))
    # orders with j before i: T0 = best arrangement with j before i
    @lru_cache(None)
    def best(S0):
        if len(S0) == d: return 0.0
        return min(V(k, S0) + best(S0 | {k}) for k in range(d) if k not in S0 and not (k == i and j not in S0))
    return res, best(frozenset()) < cut
