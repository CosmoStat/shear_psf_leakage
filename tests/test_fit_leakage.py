"""Tests of the leakage fit with a parameter-dependent residual covariance."""

import numpy as np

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
