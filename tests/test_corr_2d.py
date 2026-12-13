"""Tests of the 2D object-wise leakage fit `leakage.corr_2d`."""

import numpy as np
import pytest
from lmfit import Parameters, minimize

from shear_psf_leakage import leakage


def _lmfit_corr_2d(x, y, weights, order, mix):
    """The same fit by iterative least squares with lmfit."""
    names = [list(b) for b in leakage._bias_2d_basis(x[0], x[1], order, mix)]
    params = Parameters()
    for name in names[0] + names[1]:
        params.add(name, value=0.0)
    err = 1 / np.sqrt(weights)

    def residuals(p):
        y1, y2 = leakage.func_bias_2d(p, x[0], x[1], order=order, mix=mix)
        return np.concatenate([(y1 - y[0]) / err, (y2 - y[1]) / err])

    return minimize(residuals, params)


@pytest.mark.parametrize("order", ["lin", "quad"])
@pytest.mark.parametrize("mix", [False, True])
def test_corr_2d_matches_lmfit(order, mix):
    rng = np.random.default_rng(3)
    n = 2000
    x = [rng.normal(0, 0.03, n), rng.normal(0, 0.03, n)]
    w = rng.uniform(0.2, 2.0, n)
    y = [
        0.02 * x[0] - 0.01 * x[1] + 3 * x[0] ** 2 + 1e-3 + rng.normal(0, 0.25, n),
        0.005 * x[0] + 0.03 * x[1] - 2 * x[0] * x[1] - 2e-3 + rng.normal(0, 0.25, n),
    ]

    params = leakage.corr_2d(x, y, weights=w, order=order, mix=mix, chunk_size=333)
    ref = _lmfit_corr_2d(x, y, w, order, mix)

    assert set(params) == set(ref.params)
    for name in ref.params:
        tol = 1e-6 * ref.params[name].stderr
        assert params[name].value == pytest.approx(ref.params[name].value, abs=tol)
        assert params[name].stderr == pytest.approx(ref.params[name].stderr, rel=1e-5)


def test_corr_2d_recovers_leakage():
    rng = np.random.default_rng(4)
    x = [rng.normal(0, 0.03, 500), rng.normal(0, 0.03, 500)]
    noise = rng.normal(0, 1e-6, (2, 500))
    y = [0.04 * x[0] + 1e-3 + noise[0], -0.02 * x[1] + 2e-3 + noise[1]]

    params = leakage.corr_2d(x, y, chunk_size=64)

    assert params["a11"].value == pytest.approx(0.04, abs=1e-5)
    assert params["a22"].value == pytest.approx(-0.02, abs=1e-5)
    assert params["c1"].value == pytest.approx(1e-3, abs=1e-7)
    assert params["c2"].value == pytest.approx(2e-3, abs=1e-7)
