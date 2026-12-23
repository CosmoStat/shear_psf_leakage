"""Tests of the leakage fit with a parameter-dependent residual covariance."""

import warnings

import numpy as np
import pytest

from shear_psf_leakage.rho_tau_cov import fit_leakage


def test_fit_leakage_removes_the_attenuation_of_noisy_templates():
    rng = np.random.default_rng(11)
    ndata, truth = 40, np.array([1.5])
    x_true = np.geomspace(1.0, 0.05, ndata)[:, None]
    v0 = np.diag(np.full(ndata, 0.02**2))
    w = np.diag(np.full(ndata, 0.15**2))[None, None]
    profile, gls = [], []
    for _ in range(400):
        x = x_true + rng.normal(0.0, 0.15, size=(ndata, 1))
        y = x_true @ truth + rng.normal(0.0, 0.02, size=ndata)
        fit = fit_leakage(x, y, v0, w)
        profile.append(fit["theta"][0])
        gls.append(fit["theta_gls"][0])
    error = np.std(profile) / np.sqrt(len(profile))
    assert abs(np.mean(profile) - truth[0]) < 4 * error
    assert np.mean(gls) < truth[0] - 10 * error
    # Fixed covariance: the fit is generalised least squares.
    fixed = fit_leakage(x, y, v0)
    assert np.array_equal(fixed["theta"], fixed["theta_gls"])
    assert np.allclose(
        fixed["cov"], np.linalg.inv(x.T @ np.linalg.solve(v0, x)), rtol=1e-12
    )
    assert np.array_equal(
        fit_leakage(x, y, v0, np.zeros_like(w))["theta"], fixed["theta"]
    )


def test_fit_leakage_floors_tiny_negative_eigenvalue_in_correlation_space():
    # Two blocks separated by 6 orders of magnitude (like tau_0 and tau_5),
    # with a small negative correlation eigenvalue from noisy empirical rho.
    scale = np.array([1e-5, 1e-5, 1e-8, 1e-8])
    corr = np.eye(4)
    corr[0, 2] = corr[2, 0] = -1.003
    v0 = corr * np.outer(scale, scale)
    assert np.linalg.eigvalsh(v0)[0] < 0.0

    design = np.array([[1.0, 0.2], [0.8, 0.3], [1e-3, -0.5e-3], [0.7e-3, -0.4e-3]])
    truth = np.array([0.02, 1.0])
    tau = design @ truth
    w = np.zeros((2, 2, 4, 4))
    w[0, 0] = np.diag((0.05 * scale) ** 2)
    w[1, 1] = np.diag((0.05 * scale) ** 2)

    with pytest.warns(RuntimeWarning, match="not positive definite"):
        fit = fit_leakage(design, tau, v0, w)
    assert np.linalg.eigvalsh(fit["residual_cov"])[0] > 0.0
    assert fit["chi2"] >= 0.0
    assert np.allclose(fit["theta"], truth, atol=1e-6)

    # An already positive-definite covariance passes through untouched with no warning.
    psd = np.diag(scale**2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fixed = fit_leakage(design, tau, psd)
    assert not caught
    assert np.array_equal(fixed["residual_cov"], psd)
