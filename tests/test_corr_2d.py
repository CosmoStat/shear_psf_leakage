"""Tests of the chunked QR WLS fits in `leakage`."""

import warnings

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


def test_corr_2d_noiseless():
    rng = np.random.default_rng(4)
    x = [rng.normal(0, 0.03, 500), rng.normal(0, 0.03, 500)]
    y = [0.04 * x[0] + 1e-3, -0.02 * x[1] + 2e-3]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        params = leakage.corr_2d(x, y, chunk_size=64)
        zeros = leakage.corr_2d(x, [np.zeros(500), np.zeros(500)], chunk_size=64)

    assert params["a11"].value == pytest.approx(0.04, abs=1e-12)
    assert params["a22"].value == pytest.approx(-0.02, abs=1e-12)
    assert params["c1"].value == pytest.approx(1e-3, abs=1e-12)
    assert params["c2"].value == pytest.approx(2e-3, abs=1e-12)
    for p in (*params.values(), *zeros.values()):
        assert np.isfinite(p.stderr)
        assert p.stderr == pytest.approx(0.0, abs=1e-12)


def test_affine_corr_matches_lmfit():
    rng = np.random.default_rng(5)
    n = 1000
    x = rng.normal(0, 0.05, n)
    w = rng.uniform(0.2, 2.0, n)
    y = [
        0.03 * x + 1e-3 + rng.normal(0, 0.2, n),
        -0.02 * x - 2e-3 + rng.normal(0, 0.2, n),
    ]

    m_arr, m_err_arr, _ = leakage.affine_corr(x, y, "x", "y", weights=w, n_bin=5)

    for jdx in range(2):
        p = Parameters()
        p.add("m", value=0.0)
        p.add("c", value=0.0)
        ref = minimize(leakage.loss_bias_lin_1d, p, args=(x, y[jdx], 1 / np.sqrt(w)))
        assert m_arr[jdx] == pytest.approx(
            ref.params["m"].value, abs=1e-6 * ref.params["m"].stderr
        )
        assert m_err_arr[jdx] == pytest.approx(ref.params["m"].stderr, rel=1e-5)


def test_quad_corr_quant_matches_lmfit():
    rng = np.random.default_rng(6)
    n = 1000
    x = rng.normal(0, 0.05, n)
    w = rng.uniform(0.2, 2.0, n)
    y = [
        2.5 * x**2 + 0.03 * x + 1e-3 + rng.normal(0, 0.2, n),
        -1.5 * x**2 - 0.02 * x - 2e-3 + rng.normal(0, 0.2, n),
    ]

    slope, qslope, _, m_err, q_err = leakage.quad_corr_quant(
        x, y, "x", "y", weights=w, n_bin=5, colors=["C0", "C1"]
    )

    err = 1 / np.sqrt(w)
    for jdx in range(2):
        p = Parameters()
        for name in ("q", "m", "c"):
            p.add(name, value=0.0)
        ref = minimize(
            lambda par: (leakage.func_bias_quad_1D(par, x) - y[jdx]) / err, p
        )
        assert slope[jdx] == pytest.approx(
            ref.params["m"].value, abs=1e-6 * ref.params["m"].stderr
        )
        assert m_err[jdx] == pytest.approx(ref.params["m"].stderr, rel=1e-5)
        assert qslope[jdx] == pytest.approx(
            ref.params["q"].value, abs=1e-6 * ref.params["q"].stderr
        )
        assert q_err[jdx] == pytest.approx(ref.params["q"].stderr, rel=1e-5)
