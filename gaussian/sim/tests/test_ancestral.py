"""Ancestral certificate (d = 3, subset recursions, order-mixture numerator)."""
import itertools, math
import numpy as np
from certsim import ancestral as An

ORD3 = An.all_orders(3)
THR = math.log(20)


def brute_costs(S):
    """Enumeration of orders: residual variances per order, minimised over orders in the null of each claim."""
    d = len(S); full = math.inf; anc = np.full((d, d), math.inf)
    for o in itertools.permutations(range(d)):
        tot = 0.0
        for x, k in enumerate(o):
            P = list(o[:x])
            tot += S[k, k] - (S[k, P] @ np.linalg.solve(S[np.ix_(P, P)], S[P, k]) if P else 0.0)
        full = min(full, tot)
        for x in range(d):
            for y in range(x):
                anc[o[x], o[y]] = min(anc[o[x], o[y]], tot)   # o[y] before o[x]: null of 'o[x] ancestor of o[y]'
    return full, anc


def test_subset_recursion_equals_enumeration_d3_d4():
    rng = np.random.default_rng(0)
    for d in (3, 4):
        for _ in range(30):
            Z = rng.normal(size=(d, d)); S = Z @ Z.T + 0.05 * np.eye(d)
            f0, a0 = brute_costs(S); f1, a1, p1 = An.null_costs(S)
            m = ~np.eye(d, dtype=bool)
            assert abs(f1 - f0) < 1e-10 * f0 and np.allclose(a1[m], a0[m], rtol=1e-10)
            assert np.all(p1[m] <= a1[m] * (1 + 1e-12))   # parent null contains the ancestral null (E^P <= E^A)


def test_identity_and_transitivity():
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(3, 400)); X = rng.normal(size=(n, 3)) @ rng.normal(size=(3, 3))
        W = X.T @ X
        eM, eA, eP = An.log_e_all(W, n, ORD3, 0, 1.0, 1.0, 4.0, 1.0)
        for i in range(3):
            for j in range(i + 1, 3):
                assert abs(min(eA[i, j], eA[j, i]) - eM) < 1e-9 * max(1, abs(eM))   # Theorem 3 (iii) at a given n
        C = eA >= THR
        for i, j, k in itertools.permutations(range(3)):
            if C[i, j] and C[j, k]:
                assert C[i, k]


def test_positive_negative_and_label_controls():
    rng = np.random.default_rng(2)
    M = An.edges(3, (0, 1, 0.9), (1, 2, 0.9))
    X = rng.normal(size=(1500, 3)) @ np.linalg.cholesky(An.model_cov(M)).T
    r = An.certify(X)
    assert (0, 2) in r["ancestral"] and (0, 1) in r["ancestral"] and not r["class_rejected"]
    assert not any((j, i) in r["ancestral"] for (i, j) in r["ancestral"])
    p = [2, 0, 1]                                          # relabel: node a becomes p[a]
    Y = np.empty_like(X); Y[:, p] = X
    rp = An.certify(Y)
    assert sorted(rp["ancestral"]) == sorted((p[i], p[j]) for i, j in r["ancestral"])
    # unknown mean: Helmert rows give the same certificate after any shift
    rs = An.certify(X + np.array([5.0, -3.0, 1e3]), centre=True); r0 = An.certify(X, centre=True)
    assert rs["ancestral"] == r0["ancestral"]
    # inverse-Wishart numerator: common scale c with psi0 scaled by c^2 gives identical log E
    W = X[:400].T @ X[:400]
    a = An.log_e_all(W, 400, ORD3, 1, 1, 1, 4.0, 1.0)[1]; b = An.log_e_all(49 * W, 400, ORD3, 1, 1, 1, 4.0, 49.0)[1]
    m = ~np.eye(3, dtype=bool); assert np.allclose(a[m], b[m], atol=1e-8)
    # negative control: independent equal-variance nodes, nothing certified in 60 paths of 800
    false = 0
    for _ in range(60):
        false += len(An.certify(rng.normal(size=(800, 3)))["ancestral"]) > 0
    assert false <= 4


def test_path_kernel_matches_batch_certify():
    rng = np.random.default_rng(3)
    M = An.edges(3, (0, 1, 1.0)); Lc = np.linalg.cholesky(An.model_cov(M))
    tA, tP, tr = An.run_path(np.random.default_rng(9), Lc, 300, ORD3, 0, 1.0, 1.0, 4.0, 1.0, THR, 0, 1, False, np.arange(3, 301))
    z = np.random.default_rng(9).standard_normal((300, 3)); X = z @ Lc.T
    r = An.certify(X)
    assert sorted(r["ancestral"]) == sorted((i, j) for i in range(3) for j in range(3) if tA[i, j] > 0)
