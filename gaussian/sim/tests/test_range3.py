"""Effect range T4 for d = 2, 3: scale-free prior (first three rows), centring, empty set as class rejection."""
import math
import numpy as np
from certsim import range3 as R3
from certsim.ancestral import helmert

STRONG = {(0, 1): .8, (1, 2): .8, (0, 2): .5}


def data(rng, n, edges, scale=None, d=3):
    if d == 3:
        A = R3.model3(edges, scale=scale)
    else:
        b = edges.get((0, 1), 0.0); A = np.array([[1.0, 0.0], [b, 1.0]])
        if scale is not None: A = np.diag(scale) @ A
    return rng.standard_normal((n, d)) @ A.T, A


def test_helmert_rows_give_centred_scatter():
    rng = np.random.default_rng(0); X = rng.normal(size=(50, 3)) + 4
    Y = helmert(X); Xc = X - X.mean(0)
    assert Y.shape == (49, 3) and np.allclose(Y.T @ Y, Xc.T @ Xc)


def test_scale_location_label_invariance_d3():
    rng = np.random.default_rng(1); X, A = data(rng, 600, STRONG)
    r = R3.t4_from_data(X, 0, 2)
    for c, m in ((7.0, 3.0), (1 / 30, -100.0)):
        s = R3.t4_from_data(c * X + m, 0, 2)
        assert np.allclose(np.nan_to_num(s["raw"]), np.nan_to_num(r["raw"]), rtol=1e-8, atol=1e-10)
    p = [1, 2, 0]; Y = np.empty_like(X); Y[:, p] = X                 # relabel nodes, target (0,2) -> (1,0)
    t = R3.t4_from_data(Y, p[0], p[2])
    assert np.allclose(t["diameter"], r["diameter"], rtol=1e-9)


def test_positive_and_negative_controls_d3():
    rng = np.random.default_rng(2); cov = emp = 0; wrong = 0; R = 60
    for _ in range(R):
        X, A = data(rng, 1000, STRONG); tau = A[2, 0] / A[0, 0]
        r = R3.t4_from_data(X, 0, 2)
        cov += R3.covers(r["raw"], tau); wrong += R3.covers(r["raw"], A[0, 2] if abs(A[0, 2]) > 1e-12 else 99.0)
        Xu, _ = data(rng, 1000, STRONG, scale=[3.0, 1.0, 1.0])         # node 0 scaled by 3: unequal variances
        emp += R3.t4_from_data(Xu, 0, 2)["empty"]
    assert cov == R and emp >= 0.9 * R
    # swapped pair: effect of 2 on 0 is 0, the set must contain 0 but not the forward value 0.5 + 0.64
    X, A = data(rng, 3000, STRONG); s = R3.t4_from_data(X, 2, 0)
    assert R3.covers(s["raw"], 0.0) and not R3.covers(s["raw"], A[2, 0])
    e = R3.t4_from_data(Xu, 0, 2)
    assert e["empty"] and e["diameter"] == 0.0 and e["reading"].startswith("class rejected")


def test_d2_controls_and_invariance():
    rng = np.random.default_rng(3); cov = 0; R = 80
    for _ in range(R):
        X, A = data(rng, 2000, {(0, 1): 0.7}, d=2)
        r = R3.t4_from_data(X, 0, 1); cov += R3.covers(r["raw"], 0.7)
    assert cov == R
    s = R3.t4_from_data(5 * X - 2, 0, 1)
    assert np.allclose(np.nan_to_num(s["raw"]), np.nan_to_num(r["raw"]))
    t = R3.t4_from_data(X[:, ::-1], 1, 0)                              # label swap
    assert np.allclose(np.nan_to_num(t["raw"]), np.nan_to_num(r["raw"]))
    Xr, _ = data(rng, 3000, {(0, 1): 0.0}, scale=[1.0, 2.0], d=2)      # independent, q/p = 4: empty
    assert R3.t4_from_data(Xr, 0, 1)["empty"]


def test_wishart_scatter_moments():
    rng = np.random.default_rng(4); A = R3.model3(STRONG)
    W = R3.wishart(rng, 20, A, 20000)
    assert np.allclose(W.mean(0) / 20, A @ A.T, rtol=0.03, atol=0.02)
