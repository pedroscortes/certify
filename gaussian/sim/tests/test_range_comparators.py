import math
import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import beta, chi2, multivariate_normal as mvn
from certsim import certificate as C, comparators as Q
from certsim.range import effect_range, diameter, covers, log_marginal_v


def cp(k, n, level=0.99):
    q = (1 - level) / 2
    return (0.0 if k == 0 else beta.ppf(q, k, n - k + 1)), (1.0 if k == n else beta.ppf(1 - q, k + 1, n - k))


def ll(X, S):
    return mvn([0, 0], S).logpdf(X).sum()


def sup_f(X, psi):
    return -minimize_scalar(lambda u: -ll(X, C.sigma_forward(psi, math.exp(u))), bounds=(-4, 4), method="bounded", options=dict(xatol=1e-10)).fun


def sup_r(X):
    return -min((minimize(lambda p: -ll(X, C.sigma_reversed(p[0], math.exp(p[1]))), [x, 0.0], method="Nelder-Mead",
                 options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000)).fun for x in (-.5, .5)))


def sup_fwd(X):
    return -min((minimize(lambda p: -ll(X, C.sigma_forward(p[0], math.exp(p[1]))), [x, 0.0], method="Nelder-Mead",
                 options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000)).fun for x in (-.5, .5)))


def data(rng, n):
    S = C.sigma_forward(rng.normal() * .6) if rng.random() < .5 else C.sigma_reversed(rng.normal() * .6)
    return rng.standard_normal((n, 2)) @ np.linalg.cholesky(S).T


def test_range_membership_against_numerical_suprema():
    rng = np.random.default_rng(1); n_in = n_out = 0
    for _ in range(40):
        n = int(rng.integers(4, 80)); X = data(rng, n); T = X.T @ X / n; al = float(rng.choice([.5, .05]))
        lm = C.log_marginal(n, T[0, 0], T[0, 1], T[1, 1], 1., 0., 1., 3.)
        assert lm == pytest.approx(float(log_marginal_v(n, T[0, 0], T[0, 1], T[1, 1], np.linalg.det(T))), rel=1e-10)
        lo, hi, z = effect_range(n, T[0, 0], T[0, 1], T[1, 1], alpha=al)
        assert bool(z) == (lm - sup_r(X) < math.log(1 / al))
        if not np.isnan(lo):
            w = hi - lo
            for psi in (lo + 1e-3 * w, hi - 1e-3 * w, lo - 1e-3 * w, hi + 1e-3 * w):
                inside = lm - sup_f(X, psi) < math.log(1 / al)
                assert inside == (lo < psi < hi); n_in += inside; n_out += not inside
        else:
            bh = T[0, 1] / T[0, 0]
            assert lm - sup_f(X, bh) >= math.log(1 / al)
    assert n_in > 20 and n_out > 20


def test_range_direction_and_scale_controls():
    n = 20_000
    S = C.sigma_forward(0.8); lo, hi, z = effect_range(n, S[0, 0], S[0, 1], S[1, 1])
    assert lo < 0.8 < hi and not z and hi - lo < 0.1          # forward: around b, zero excluded
    S = C.sigma_reversed(0.8); lo, hi, z = effect_range(n, S[0, 0], S[0, 1], S[1, 1])
    assert np.isnan(lo) and z                                 # reversed: only zero
    rng = np.random.default_rng(2); X = data(rng, 50); T = X.T @ X / 50; c = 49.0
    a = effect_range(50, T[0, 0], T[0, 1], T[1, 1]); b = effect_range(50, c * T[0, 0], c * T[0, 1], c * T[1, 1], psi0=c)
    assert np.allclose(a[0], b[0], equal_nan=True) and np.allclose(a[1], b[1], equal_nan=True) and a[2] == b[2]
    d = effect_range(50, c * T[0, 0], c * T[0, 1], c * T[1, 1])
    assert not np.allclose(a[0], d[0], equal_nan=True)


def test_range_coverage_binomial():
    rng = np.random.default_rng(3); R = 20_000
    for n in (5, 50, 1000):
        for S, psi in ((np.eye(2), 0.), (C.sigma_forward(1.3 * n**-.25, 2.), 1.3 * n**-.25), (C.sigma_reversed(1.3 * n**-.25, .5), 0.)):
            s = Q.wishart(rng, n, S, R); lo, hi, z = effect_range(n, *s)
            assert cp(int((~covers(psi, lo, hi, z)).sum()), R)[0] <= 0.05


def test_diameter_cases():
    nan = np.nan
    assert diameter(np.array([.1, -.1, nan, .1]), np.array([.3, .3, nan, .3]), np.array([True, True, True, False])) == pytest.approx([.3, .4, 0, .2])


def test_sd23_set_against_numerical_likelihood_ratio():
    rng = np.random.default_rng(4)
    for _ in range(25):
        n = int(rng.integers(5, 60)); X = data(rng, n); T = X.T @ X / n; a = T[0, 0], T[0, 1], T[1, 1]
        M = max(sup_fwd(X), sup_r(X))
        lo, hi, z = Q.sd23_set(n, *a)
        if not np.isnan(lo):
            assert 2 * (M - sup_f(X, lo)) == pytest.approx(chi2.ppf(.95, 2), abs=1e-4)
            assert 2 * (M - sup_f(X, hi)) == pytest.approx(chi2.ppf(.95, 2), abs=1e-4)
        acc0 = 2 * (M - sup_r(X)) <= chi2.ppf(.95, 1) or 2 * (M - sup_f(X, 0.)) <= chi2.ppf(.95, 2)
        assert bool(z) == acc0
        assert Q.lr_direction(n, *a) == pytest.approx(2 * (sup_fwd(X) - sup_r(X)), abs=1e-4)
        m = Q.ev_mle(*a)
        assert ll(X, np.array([[m[0], m[1]], [m[1], m[2]]])) == pytest.approx(M, abs=1e-4)


def test_split_ui_against_numerical():
    rng = np.random.default_rng(5)
    for _ in range(25):
        X0, X1 = data(rng, 30), data(rng, 30); S0, S1 = X0.T @ X0 / 30, X1.T @ X1 / 30
        t = lambda S: (S[0, 0], S[0, 1], S[1, 1])
        m = Q.ev_mle(*t(S1)); l = ll(X0, np.array([[m[0], m[1]], [m[1], m[2]]]))
        lo, hi, z = Q.split_ui_set(30, t(S0), t(S1))
        assert bool(z) == (l - sup_r(X0) <= math.log(20))
        if not np.isnan(lo):
            assert l - sup_f(X0, hi) == pytest.approx(math.log(20), abs=1e-4)


def test_wald_is_least_squares_and_direction_rule():
    rng = np.random.default_rng(6); X = rng.standard_normal((400, 2)) @ np.linalg.cholesky(C.sigma_forward(1.)).T
    T = X.T @ X / 400; lo, hi, z = Q.learn_then_wald(400, T[0, 0], T[0, 1], T[1, 1])
    bh = (X[:, 0] @ X[:, 1]) / (X[:, 0] @ X[:, 0]); res = X[:, 1] - bh * X[:, 0]
    se = math.sqrt(res @ res / 399 / (X[:, 0] @ X[:, 0]))
    assert not z and lo == pytest.approx(bh - 1.959964 * se, abs=1e-6) and hi == pytest.approx(bh + 1.959964 * se, abs=1e-6)
    lo, hi, z = Q.learn_then_wald(400, T[1, 1], T[0, 1], T[0, 0])
    assert z and np.isnan(lo)


def test_wishart_sampler_moments():
    rng = np.random.default_rng(7); S = C.sigma_forward(.7, 1.5); s = Q.wishart(rng, 8, S, 200_000)
    for m, t in zip(s[:3], (S[0, 0], S[0, 1], S[1, 1])):
        assert abs(m.mean() - t) < 5 * m.std() / 200_000**.5
    assert np.allclose(s[0] * s[2] - s[1]**2, s[3])
