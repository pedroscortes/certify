"""Simulated pairs (x_j, x_k) for the simulation designs."""
import math
import numpy as np
from .ranks import sample_law


def draw_seed(rng):
    return int(rng.integers(1, 2**31 - 1))


def rank_data(c, rng, n):
    b = c.get("b", 0.0); kind = c.get("kind", "lingam")
    if kind == "lingam":        # j causes k
        ej = sample_law(c["law_j"], rng, n); ek = sample_law(c["law_k"], rng, n)
        xj = ej; xk = b * ej + ek
    elif kind == "reversed":    # k causes j
        ek = sample_law(c["law_k"], rng, n); ej = sample_law(c["law_j"], rng, n)
        xk = ek; xj = b * ek + ej
    elif kind == "tanh":
        xj = rng.standard_normal(n); xk = 2 * np.tanh(1.5 * xj) + rng.standard_normal(n)
    elif kind == "quadratic":
        xj = sample_law("laplace", rng, n); xk = xj + b * xj**2 + sample_law("laplace", rng, n)
    elif kind == "hetero":
        xj = rng.standard_normal(n); xk = 0.5 * xj + np.exp(0.5 * b * xj) * rng.standard_normal(n)
    elif kind == "gauss_confounder":   # true k -> j with a Gaussian confounder
        h = rng.standard_normal(n); ej = math.sqrt(2) * rng.standard_normal(n); ek = 4 * (rng.exponential(size=n) - 1)
        xk = -3 * h + ek; xj = xk + h + ej
    elif kind == "rounded_gauss":
        xj = rng.standard_normal(n); xk = b * xj + rng.standard_normal(n); u = c.get("unit", 1.0)
        xj, xk = np.round(xj / u) * u, np.round(xk / u) * u
    else:
        raise KeyError(kind)
    return xj, xk
