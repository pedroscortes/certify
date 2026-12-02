"""Variance ratio: boundary table, Theorem E (null {A <= 1 or no edge}, common gate), Theorem A report, robust bound."""
import math
import numpy as np
import pytest
from certsim import ratio as Rt

TA = Rt.CTable(0.05)
TE = Rt.CTable(0.01)


def fwd(rng, n, b, ratio=1.0, scale=1.0, mean=(0.0, 0.0)):
    xj = rng.standard_normal(n)
    xk = b * xj + math.sqrt(ratio) * rng.standard_normal(n)
    return scale * xj + mean[0], scale * xk + mean[1]


def test_boundary_matches_note_and_is_conservative():
    # reference values: c_10 ... c_1e5 = 9.59, 3.12, 1.86, 1.45, 1.24, 1.075, 1.024 at alpha = 0.05
    for n, c in ((10, 9.59), (30, 3.12), (100, 1.86), (300, 1.45), (1000, 1.24), (10**4, 1.075), (10**5, 1.024)):
        assert abs(math.exp(TA(n)) - c) < 0.006
    rng = np.random.default_rng(0)
    for df in rng.integers(2001, 3 * 10**7, 12):
        exact = Rt.logc_exact(int(df), math.log(20), Rt.HGRID, Rt.LOGW)
        assert TA(int(df)) >= exact - 1e-12          # the step rule never lowers the boundary
        assert TA(int(df)) - exact < 0.02 * exact      # and loses little
    # the mixture at the boundary equals 1/alpha
    assert abs(Rt.log_mix(TA(500), 500, Rt.HGRID, Rt.LOGW) - math.log(20)) < 1e-8


def test_slope_set_and_h():
    # h(a) is log A at the EV forward model with reversed slope a: a = b/(1+b^2), A = (1+b^2)^2
    for b in (0.05, 0.3, 0.9):
        assert abs(Rt.h_of_a(b / (1 + b * b)) - 2 * math.log1p(b * b)) < 1e-12
    assert Rt.h_of_a(0.7) == 2 * math.log(2.0)
    # the slope set widens as eta*alpha decreases and is the whole line while lambda <= psi
    assert Rt.slope_halfwidth(100, 50.0, 40.0, 1.0, math.log(0.005)) > Rt.slope_halfwidth(100, 50.0, 40.0, 1.0, math.log(0.05))
    assert Rt.slope_halfwidth(3, 5.0, 4.0, 1.0, math.log(1e-6)) == math.inf


def test_theoremE_positive_negative_and_labels():
    rng = np.random.default_rng(1)
    xj, xk = fwd(rng, 3000, 1.0)
    r = Rt.theorem_E(xj, xk)
    assert r["claim"] == "j->k" and 0 < r["tau_jk"] < 500
    s = Rt.theorem_E(xk, xj)                    # labels exchanged: the same claim, mirrored
    assert s["claim"] == "k->j" and s["tau_kj"] == r["tau_jk"] and s["gate"] != 0
    # scale and location (centred version): identical times
    for c, m in ((1e-3, (5.0, -2.0)), (1e3, (0.0, 1e4))):
        t = Rt.theorem_E(c * xj + m[0], c * xk + m[1])
        assert (t["tau_jk"], t["tau_kj"], t["gate"]) == (r["tau_jk"], r["tau_kj"], r["gate"])


def test_theoremE_gate_controls_no_edge_with_unequal_variances():
    # independent variables with q/p = 2 are certified j -> k without the gate
    rng = np.random.default_rng(2); ung = gat = 0; R = 120
    for _ in range(R):
        xj, xk = fwd(rng, 4000, 0.0, ratio=2.0)
        r = Rt.theorem_E(xj, xk)
        ung += r["tau_jk_ungated"] > 0; gat += r["tau_jk"] > 0 or r["tau_kj"] > 0
    assert ung / R > 0.8 and gat / R < 0.12


def test_theoremE_level_reversed_null():
    # reversed truth with A = 1 (in the null of 'j -> k'): wrong claims rare (0.006 to 0.031 by n = 20000 in long runs)
    rng = np.random.default_rng(3); wrong = 0; R = 200
    for _ in range(R):
        xk = rng.standard_normal(3000) * math.sqrt(2.0); xj = 0.5 * xk + rng.standard_normal(3000) * math.sqrt(2.0)
        wrong += Rt.theorem_E(xj, xk)["tau_jk"] > 0
    assert wrong <= 12


def test_gate_valid_both_regressors():
    rng = np.random.default_rng(4); R = 300; o = np.zeros((2, R))
    for g in (Rt.GATE_J, Rt.GATE_K):
        for r in range(R):
            xj = rng.standard_normal(1500); xk = 3 * rng.standard_normal(1500)
            o[g, r] = Rt.monitor_E_arrays(xj, xk, True, g, 5, *TE.arrays, 0.05, 0.1, 0.2)[2] > 0
    assert o.mean(1).max() < 0.06 + 3 * math.sqrt(0.05 * 0.95 / R)


def test_report_controls():
    rng = np.random.default_rng(5)
    xj, xk = fwd(rng, 4000, 0.5)
    r = Rt.report(xj, xk, checkpoints=[1000, 4000])
    assert r["output"][1.0][-1] == "j->k" and r["gate_time"] > 0
    assert r["bounds"]["A"][-1] > 1.0 and r["bounds"]["B"][-1] < 1.2
    m = Rt.report(xk, xj, checkpoints=[1000, 4000])                      # label swap mirrors
    assert m["output"][1.0][-1] == "k->j" and abs(m["bounds"]["B"][-1] - r["bounds"]["A"][-1]) < 1e-12
    s = Rt.report(7 * xj + 3, 7 * xk - 1, checkpoints=[1000, 4000])      # common scale and location
    assert s["output"] == r["output"] and np.allclose(s["bounds"]["A"], r["bounds"]["A"], rtol=1e-9)
    xj, xk = fwd(rng, 4000, 0.0, ratio=2.0)                              # no edge, q/p = 2: neither fits at r = 1, no claim at 1.5 with gate
    q = Rt.report(xj, xk)
    assert q["output"][1.0][-1] == "neither fits" and q["ever"][1.5]["jk"] == 0 and q["ever"][1.5]["kj"] == 0


def test_robust_moments_streaming_equal_direct():
    rng = np.random.default_rng(6)
    for n in (40, 700):
        xj = rng.laplace(size=n) * 3 + 5; xk = 0.4 * xj + rng.standard_t(6, size=n) * 2 - 7
        x, y = xk - xk[0], xj - xj[0]
        P = np.array([[np.sum(x**p * y**q) if p + q <= 8 else 0.0 for q in range(9)] for p in range(9)])
        r = Rt.stud_bounds(n, P)
        xc, yc = xk - xk.mean(), xj - xj.mean(); T = xc @ xc; be = xc @ yc / T; e = yc - be * xc; V = e @ e
        ph = xc**2 / (T / n) - e**2 / (V / n); s2 = np.mean(ph**2)
        assert abs(r[0] - math.log(T / V)) < 1e-9 and abs(r[2] - math.sqrt(s2)) < 1e-9
        assert abs(r[3] - np.mean(ph**3) / s2**1.5) < 1e-8 and abs(r[4] - np.mean(ph**4) / s2**2) < 1e-8


def test_robust_bound_invariances_and_controls():
    rng = np.random.default_rng(7); n = 1500
    xj = rng.laplace(size=n); xk = 1.0 * xj + rng.laplace(size=n)
    yt = Rt.y_table(0.0125); o = np.empty((n, 4)); o2 = np.empty((n, 4)); o3 = np.empty((n, 4))
    Rt.robust_path(xj, xk, 200, 2.0, yt, 20, o)
    Rt.robust_path(5 * xj + 2, 5 * xk - 3, 200, 2.0, yt, 20, o2)              # common scale and location: unchanged
    Rt.robust_path(xk, xj, 200, 2.0, yt, 20, o3)                              # labels swapped: A <-> B
    assert np.allclose(o[-1], o2[-1], atol=1e-8) and np.allclose(o[-1], o3[-1][[2, 3, 0, 1]], atol=1e-8)
    assert o[-1, 0] > 0                                                       # positive control: reversed class excluded at r = 1
    z = Rt.robust_report(rng.laplace(size=1200), rng.laplace(size=1200), rule="R3")   # independent, equal scales
    assert z["output"][1.25] == "both fit" and "not claimed" in z["direction"]
    assert abs(Rt.Psi1(Rt.a_of(0.05)) - 0.05) < 1e-12 and abs(Rt.y_at(1.0, Rt.y_table(0.05)) - Rt.a_of(0.05)) < 1e-9
