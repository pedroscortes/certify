"""Localised certificate with the prior scale from the first three rows: agrees with the streaming reference on the
same rows, and is invariant under a common rescaling of the data."""
import math
import numpy as np
from certsim import certificate as C, certificate_sf as SF

THR = math.log(20)


def test_matches_reference_and_equivariant():
    for seed in range(12):
        b = [0.3, 0.5, 1.0, 0.0][seed % 4]
        L = C.chol(C.sigma_forward(b)) if b > 0 else (1.0, 0.0, 1.0)
        nmax = 2000
        o = SF.run_path_sf(np.random.default_rng(seed), *L, nmax, False, 3.0, 0.1, THR, 3)
        z = np.random.default_rng(seed).standard_normal(2 * nmax).reshape(nmax, 2)
        X = np.c_[L[0] * z[:, 0], L[1] * z[:, 0] + L[2] * z[:, 1]]
        assert (o[0], o[1]) == SF.times_from_rows(X)
        for c in (7.3, 0.02):
            assert SF.run_path_sf(np.random.default_rng(seed), *(c * np.array(L)), nmax, False, 3.0, 0.1, THR, 3)[:2] == o[:2]
