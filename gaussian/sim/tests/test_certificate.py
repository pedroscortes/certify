import math
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import beta, binom, chi2, multivariate_t, multivariate_normal as mvn
from certsim import certificate as C

THR = math.log(20)


def moments(X):
    n = len(X); T = X.T @ X / n
    return n, T[0, 0], T[0, 1], T[1, 1]


def rand_data(rng, n=None):
    n = n or int(rng.integers(1, 60))
    L = np.linalg.cholesky(C.sigma_forward(rng.normal(), math.exp(rng.normal()), math.exp(0.5 * rng.normal())))
    X = rng.standard_normal((n, 2)) @ L.T
    return X[:, ::-1] if rng.random() < 0.5 else X


def rand_psi(rng):
    A = rng.normal(size=(2, 2)); P = A @ A.T + 0.2 * np.eye(2)
    return P[0, 0], P[0, 1], P[1, 1]


def cp(k, n, level=0.99):
    q = (1 - level) / 2
    return (0.0 if k == 0 else beta.ppf(q, k, n - k + 1)), (1.0 if k == n else beta.ppf(1 - q, k + 1, n - k))


def test_marginal_is_product_of_student_predictives():
    rng = np.random.default_rng(1)
    for _ in range(20):
        X, psi, nu = rand_data(rng), rand_psi(rng), float(rng.choice([1.2, 2, 3, 7]))
        P = np.array([[psi[0], psi[1]], [psi[1], psi[2]]]); lp = 0.0
        for t, x in enumerate(X):
            df = nu + t - 1
            lp += multivariate_t.logpdf(x, loc=[0, 0], shape=P / df, df=df)
            P = P + np.outer(x, x)
        assert C.log_marginal(*moments(X), *psi, nu) == pytest.approx(lp, abs=1e-8 * max(1, abs(lp)))


def log_M_raw(X, a, s, psi, nu, eta, logm, claim):
    """log M_n at one null element from raw densities (no sufficient statistics)."""
    null, mirror = C.sigma_reversed(a, s), C.sigma_forward(a, s)
    if claim == "kj":
        null, mirror = null[::-1, ::-1], mirror[::-1, ::-1]
    l0 = mvn([0, 0], null).logpdf(X).sum(); l1 = mvn([0, 0], mirror).logpdf(X).sum()
    return np.logaddexp(math.log(1 - eta) + l1 - l0, math.log(eta) + logm - l0)


@pytest.mark.parametrize("claim", ["jk", "kj"])
def test_infimum_against_dense_grid(claim):
    """Grid over (a, log s) from raw densities, refined around its minimum: never below the bracket, and converges to it."""
    rng = np.random.default_rng(2)
    for _ in range(12):
        X, psi, nu, eta = rand_data(rng, int(rng.integers(2, 60))), rand_psi(rng), 3.0, float(rng.choice([0.1, 0.5]))
        n, jj, jk, kk = moments(X); lm = C.log_marginal(n, jj, jk, kk, *psi, nu)
        low, up = C.log_e_bracket(n, jj, jk, kk, psi, nu, eta, claim)
        assert up - low < 1e-7 * max(1, abs(up))
        # dense grid from sufficient statistics, vectorised in (a, t)
        J, K = (jj, kk) if claim == "jk" else (kk, jj)

        def M(a, ls):
            t = np.exp(-2 * ls)
            lx = math.log(1 - eta) + n / 2 * t * a * a * (K - J)
            ly = math.log(eta) + lm + n * math.log(2 * math.pi) + 2 * n * ls + n / 2 * t * (J - 2 * a * jk + (1 + a * a) * K)
            return np.logaddexp(lx, ly)
        amax, lsm, ca, cl = 6 * (abs(jk) / K + 1), 3.0, 0.0, 0.5 * math.log((J + K) / 2)
        best = np.inf
        for _z in range(9):
            a = np.linspace(ca - amax, ca + amax, 401)[:, None]; ls = np.linspace(cl - lsm, cl + lsm, 401)[None, :]
            g = M(a, ls); i, j = np.unravel_index(g.argmin(), g.shape)
            assert g.min() >= low - 1e-7 * max(1, abs(low))
            best, ca, cl = min(best, g.min()), a[i, 0], ls[0, j]
            amax *= 0.15; lsm *= 0.15
        assert best == pytest.approx(low, abs=1e-5 * max(1, abs(low)))
        assert log_M_raw(X, ca, math.exp(cl), psi, nu, eta, lm, claim) == pytest.approx(M(ca, cl), abs=1e-7 * max(1, abs(low)))


def test_streaming_class_equals_path_kernel():
    for b, seed in ((0.8, 4), (-0.8, 5), (0.0, 6)):
        l = C.chol(C.sigma_forward(b))
        t1 = C.run_path(np.random.default_rng(seed), *l, 400, False, np.array([1., 0, 1.]), 3.0, 0.1, THR)
        rng, c = np.random.default_rng(seed), C.TwoNodeCertificate()
        for _ in range(400):
            z1 = rng.standard_normal(); z2 = rng.standard_normal()
            c.update(l[0] * z1, l[1] * z1 + l[2] * z2)
        assert (c.tau_jk or 0, c.tau_kj or 0) == t1


def run(Sig, R, nmax, seed, psi=(1., 0., 1.), alpha=0.05, eta=0.1, stop_first=True):
    return C.run_paths(np.random.default_rng(seed), R, *C.chol(Sig), nmax, stop_first, np.array(psi), 3.0, eta, math.log(1 / alpha))


def test_direction_positive_and_negative_controls():
    for b in (1.0, -1.0):
        f = run(C.sigma_forward(b), 200, 2000, 7); r = run(C.sigma_reversed(b), 200, 2000, 8)
        assert (f[:, 0] > 0).mean() > 0.95 and (f[:, 1] > 0).mean() < 0.05     # forward truth: j->k
        assert (r[:, 1] > 0).mean() > 0.95 and (r[:, 0] > 0).mean() < 0.05     # reversed truth: k->j
    i = run(np.eye(2), 200, 2000, 9)
    assert (i > 0).any(axis=1).mean() < 0.05                                  # independence: abstains


def test_direction_at_population_moments():
    """Deterministic: at n large and S = Sigma, log E grows for the true claim and is negative for the false one."""
    for b in (0.5, -0.5, 1.5):
        S = C.sigma_forward(b)
        n = 4000
        assert C.log_e_bracket(n, S[0, 0], S[0, 1], S[1, 1], claim="jk")[0] > 10
        assert C.log_e_bracket(n, S[0, 0], S[0, 1], S[1, 1], claim="kj")[1] < -1
        S = C.sigma_reversed(b)
        assert C.log_e_bracket(n, S[0, 0], S[0, 1], S[1, 1], claim="kj")[0] > 10
        assert C.log_e_bracket(n, S[0, 0], S[0, 1], S[1, 1], claim="jk")[1] < -1


def test_scale_equivariance_and_its_negative_control():
    rng = np.random.default_rng(10)
    X = rand_data(rng, 80); n, jj, jk, kk = moments(X); psi = (1.3, 0.2, 0.7)
    base = C.log_e_bracket(n, jj, jk, kk, psi)[0]
    for c in (0.1, 3.0):
        q = c * c
        assert C.log_e_bracket(n, q * jj, q * jk, q * kk, tuple(q * p for p in psi))[0] == pytest.approx(base, abs=1e-6)
        assert abs(C.log_e_bracket(n, q * jj, q * jk, q * kk, psi)[0] - base) > 0.1               # Psi not rescaled
        assert abs(C.log_e_bracket(n, q * jj, q * jk, q * kk, tuple(p / q for p in psi))[0] - base) > 0.1  # wrong way


def test_psi_in_squared_units():
    """Matched prior Psi = s^2 I gives the same stopping time as s = 1 (same seeds); Psi = s I does not."""
    s = 9.0
    t0 = run(C.sigma_forward(1.0), 50, 3000, 11)
    assert np.array_equal(t0, run(C.sigma_forward(1.0, s), 50, 3000, 11, psi=(s**2, 0, s**2)))
    assert not np.array_equal(t0, run(C.sigma_forward(1.0, s), 50, 3000, 11, psi=(s, 0, s)))


def test_mirror_factor_is_unit_mean_under_the_null_only():
    """E[Lambda_n] = 1 under the null element itself; with the direction exchanged it is far from 1."""
    rng = np.random.default_rng(12); a, s, n, R = 0.4, 1.7, 4, 200_000
    X = rng.standard_normal((R, n, 2)) @ np.linalg.cholesky(C.sigma_reversed(a, s)).T
    d = (X[..., 1] ** 2 - X[..., 0] ** 2).sum(1) / n                          # S_kk - S_jj
    L = np.exp(0.5 * n * a * a / s**2 * d); Lw = np.exp(-0.5 * n * a * a / s**2 * d)
    assert abs(L.mean() - 1) < 4 * L.std() / R**0.5
    assert abs(Lw.mean() - 1) > 20 * Lw.std() / R**0.5


def test_K_formula():
    for b in (0.1, 0.3, 1.0, 2.0):
        Sf = C.sigma_forward(b)

        def kl(p):
            P = np.linalg.inv(C.sigma_reversed(p[0], math.exp(p[1])))
            return 0.5 * (np.trace(P @ Sf) - 2 - np.linalg.slogdet(P @ Sf)[1])
        r = min((minimize(kl, [x, 0.1], method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-15, maxiter=4000)).fun for x in (b, b / 2)))
        assert C.K_forward(b) == pytest.approx(r, rel=1e-5)


@pytest.mark.parametrize("a,s", [(0.0, 1.0), (0.2, 1.0), (0.5, 1.0), (0.2, 3.0), (0.5, 0.4)])
def test_level_binomial(a, s):
    """P(some false claim by n = 1500) <= alpha = 0.2 (a large alpha makes the test stronger): the 99.5 percent lower
    Clopper-Pearson limit of the false-claim rate must not exceed alpha."""
    o = run(C.sigma_reversed(a, s), 400, 1500, 13, alpha=0.2, stop_first=False)
    false = (o > 0).any(1).sum() if a == 0 else (o[:, 0] > 0).sum()
    assert cp(false, 400)[0] <= 0.2


def test_ev_equivalent_point_certifies_wrong_direction():
    S = C.sigma_forward(0.3, 1.0, 0.81)
    R = C.sigma_reversed(1 / 3, math.sqrt(0.9))
    assert np.allclose(S, R)
    o = run(S, 60, 20_000, 14)
    assert (o[:, 1] > 0).mean() > 0.9 and (o[:, 0] > 0).mean() < 0.1
