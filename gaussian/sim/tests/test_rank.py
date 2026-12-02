"""Rank certificate with exact lexicographic ties."""
import math
from fractions import Fraction as Fr
import numpy as np
from certsim import rank as K


def test_exact_sort_matches_fractions():
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = 200; p = rng.integers(-50, 50, m).astype(float); q = rng.integers(1, 9, m).astype(float); ph = rng.integers(0, 2, m)
        o = K.msort(p, q, ph)
        keys = [(Fr(int(p[i]), int(q[i])), int(ph[i]), i) for i in range(m)]
        assert [k[2] for k in sorted(keys)] == list(o)          # stable: ties by original index


def brute(xj, U, xk, eta, ze, n):
    s = sorted({Fr(int(xj[t] - xj[i]), int(xk[t] - xk[i])) for t in range(n) for i in range(t) if xk[t] != xk[i]})
    pts = [s[0] - 1] + s + [(a + b) / 2 for a, b in zip(s[:-1], s[1:])] + [s[-1] + 1]
    best = math.inf
    for a in pts:
        ld = np.zeros(K.D); lh = np.zeros((K.MS.size, K.AL.size)); cnt = np.zeros((K.MS.size, 272))
        r = [Fr(int(xj[t])) - a * int(xk[t]) for t in range(n)]
        for t in range(n):
            c = sum(1 for i in range(t) if (r[i] < r[t]) or (r[i] == r[t] and eta[i] < eta[t]))
            K.add_point(U[t], (c + ze[t]) / (t + 1), ld, lh, cnt, K.LT, K.MS, K.AL)
        best = min(best, K.mix(ld, lh, K.LW_D, K.LW_H))
    return best


def test_exact_infimum_with_ties_cells_and_breakpoints():
    rng = np.random.default_rng(1)
    for rep in range(5):
        n = 22; xk = rng.integers(0, 4, n).astype(float); xj = np.round(rng.laplace(size=n) * 2) + (rep % 3) * xk
        lab, xi, ze, eta = rng.uniform(size=(4, n)); rk = np.empty(n, np.int64); rk[np.lexsort((lab, xk))] = np.arange(n)
        U = K.seq_u(rk, xi)
        e = K.exact_inf(xj, U, xk, eta, ze, n, True, K.LT, K.MS, K.AL, K.D, K.LW_D, K.LW_H)
        assert abs(e[0] - brute(xj, U, xk, eta, ze, n)) < 1e-9


def test_bets_are_conditional():
    q = np.exp(K.LT).reshape(16, 16, -1)
    assert np.allclose(q.mean(0), 1.0, atol=1e-12)            # every bet averages to one over u for each v cell
    assert abs(np.exp(K.LW_D).sum() + 16 * math.exp(K.LW_H) - 1.0) < 1e-12


def test_positive_negative_invariance_labels():
    rng = np.random.default_rng(2)
    xj = rng.laplace(size=700); xk = xj + rng.laplace(size=700)
    t = K.one(xj, xk, [1])[0]
    assert 0 < t < 700                                        # positive control: 'j causes k' certified
    assert K.one(3 * xj + 7, 0.1 * xk - 2, [1])[0] == t       # positive affine maps of each variable: unchanged
    assert K.one(xk, xj, [1])[0] == -1                        # the true direction's null is not rejected
    b = K.both(xj, xk, [4]); c = K.both(xk, xj, [4])
    assert b["out"] == "AGREE" and c["out"] == "DISAGREE"     # label swap
    g = rng.standard_normal((2, 500)); gx, gy = g[0], 0.8 * g[0] + g[1]
    assert K.both(gx, gy, [5])["out"] == "UNDECIDED"          # Gaussian pair: both nulls true


def test_ties_in_cause_and_dequantisation_options():
    rng = np.random.default_rng(3); fired = 0
    for r in range(6):                                        # Poisson cause independent of the effect (U-3 failure mode)
        xk = rng.poisson(2.0, 400).astype(float); xj = np.round(rng.laplace(size=400) * 3)
        fired += K.one(xj, xk, [r])[0] > 0
    assert fired <= 1
    x = np.round(rng.standard_normal(300), 1); y = np.round(0.8 * x + rng.standard_normal(300), 1)
    assert K.to_int(x)[1] and K.unit(x) > 0
    for mode in ("none", "null-response", "both"):
        assert K.both(x, y, [6], dequantise=mode)["out"] in ("AGREE", "DISAGREE", "BOTH", "UNDECIDED")
