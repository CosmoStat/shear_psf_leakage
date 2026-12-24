"""Synthetic Gaussian calibration tests for covariance debiasing and jackknife.

Modeled on Calum Murray's ``detection-significance-pitfalls`` Lesson 1:
verifies Hartlap held-out chi^2 calibration, Dodelson-Schneider / Percival (2014)
68% empirical parameter coverage in GLS MC sampling (``get_least_squares_params_samples``)
and MCMC (``run_chain``), and delete-1 spatial/block jackknife calibration in
``jackknife_mean_std``.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from shear_psf_leakage.leakage import jackknife_mean_std
from shear_psf_leakage.rho_tau_stat import PSFErrorFit


def _ar1_cov(p, rho=0.55, scale=1e-12):
    i = np.arange(p)
    return scale * (rho ** np.abs(i[:, None] - i[None, :]))


def _percival_m1_m2(n_samples, n_data, n_params):
    f_h = (n_samples - n_data - 2) / (n_samples - 1)
    denom = (n_samples - n_data - 1) * (n_samples - n_data - 4)
    a_fac = 2.0 / denom
    b_fac = (n_samples - n_data - 2) / denom
    m1 = (1.0 + b_fac * (n_data - n_params)) / (1.0 + a_fac + b_fac * (n_params + 1))
    m2 = m1 / f_h
    return f_h, m1, m2


def _make_fitter(rho_dict, tau_dict, cov_tau, cov_rho=None, *, use_eta=True):
    rho_h = SimpleNamespace(rho_stats=rho_dict, catalogs=SimpleNamespace(_output="."))
    tau_h = SimpleNamespace(tau_stats=tau_dict, catalogs=SimpleNamespace(_output="."))
    fitter = PSFErrorFit(
        rho_h,
        tau_h,
        data_directory=".",
        use_eta=use_eta,
        use_fourth_moment=False,
    )
    fitter.cov_tau = cov_tau
    fitter.cov_rho = cov_rho
    return fitter


def _synthetic_rho_dict(n_theta):
    theta = np.geomspace(2.0, 200.0, n_theta)
    t = np.log(theta / 10.0)
    return {
        "theta": theta,
        "rho_0_p": 1e-4 * np.exp(-0.25 * (t + 0.5) ** 2),
        "rho_1_p": 2e-6 * np.exp(-0.6 * (t - 0.1) ** 2),
        "rho_2_p": 1.2e-5 * np.exp(-0.4 * (t + 0.2) ** 2),
        "rho_3_p": 1.5e-6 * np.exp(-0.5 * (t - 0.6) ** 2),
        "rho_4_p": 1.0e-6 * np.exp(-0.45 * (t - 0.3) ** 2),
        "rho_5_p": 0.9e-5 * np.exp(-0.35 * (t + 0.4) ** 2),
    }


def _tau_dict_from_vec(tau_vec, n_theta, use_eta=True):
    out = {
        "tau_0_p": tau_vec[:n_theta],
        "tau_2_p": tau_vec[n_theta : 2 * n_theta],
    }
    if use_eta:
        out["tau_5_p"] = tau_vec[2 * n_theta : 3 * n_theta]
    return out


def test_lsq_samples_debias_widens_by_percival_m2_and_calibrates_coverage():
    """``get_least_squares_params_samples(apply_debias=True)`` inflates errors by sqrt(m2).

    Verifies:
      1. Hartlap restores held-out null chi^2 to n_data.
      2. ``apply_debias=True`` widens sampled parameter std by sqrt(m2) (Percival 2014 /
         Dodelson-Schneider).
      3. Across independent noisy sample covariances (Lesson 1), empirical 68% coverage
         of the debiased LSQ samples is calibrated (~68%), whereas un-debiased under-covers.
    """
    rng = np.random.default_rng(2026)
    n_theta = 16
    n_data = 3 * n_theta  # 48 data points (tau_0, tau_2, tau_5)
    n_params = 3
    n_patch = 110  # strong Hartlap (0.55) + DS/Percival (m2 ~ 2.97, sqrt(m2) ~ 1.72)

    rho_dict = _synthetic_rho_dict(n_theta)
    sigma_true = _ar1_cov(n_data, rho=0.5, scale=1e-13)
    L = np.linalg.cholesky(sigma_true)
    cov_rho_zero = np.zeros((6 * n_theta, 6 * n_theta))

    dummy_tau = _tau_dict_from_vec(np.zeros(n_data), n_theta, use_eta=True)
    base_fitter = _make_fitter(rho_dict, dummy_tau, sigma_true, cov_rho=cov_rho_zero, use_eta=True)
    R = base_fitter.build_rho_matrix()
    theta_true = np.array([0.02, 1.2, -0.5])
    tau_signal = R @ theta_true

    f_h, m1, m2 = _percival_m1_m2(n_patch, n_data, n_params)

    # Direct check on get_least_squares_params_samples: debiasing MUST widen by sqrt(m2)
    fitter_mc = _make_fitter(
        rho_dict,
        _tau_dict_from_vec(tau_signal, n_theta, use_eta=True),
        sigma_true,
        cov_rho=cov_rho_zero,
        use_eta=True,
    )
    np.random.seed(11)
    s_raw, _, _ = fitter_mc.get_least_squares_params_samples(
        npatch=n_patch, apply_debias=False, n_samples=2000, verbose=False
    )
    np.random.seed(11)
    s_deb, _, _ = fitter_mc.get_least_squares_params_samples(
        npatch=n_patch, apply_debias=True, n_samples=2000, verbose=False
    )
    ratio_mc = np.std(s_deb, axis=0) / np.std(s_raw, axis=0)
    np.testing.assert_allclose(ratio_mc, np.sqrt(m2), rtol=0.06)

    # Lesson 1 empirical 68% coverage & null chi^2 across independent noisy sample covariances
    n_trials = 150
    chi2_raw = np.empty(n_trials)
    chi2_deb = np.empty(n_trials)
    covered_raw = np.empty((n_trials, n_params), dtype=bool)
    covered_deb = np.empty((n_trials, n_params), dtype=bool)

    for t in range(n_trials):
        sims = rng.standard_normal((n_patch, n_data)) @ L.T
        S = np.cov(sims, rowvar=False)
        tau_obs = tau_signal + L @ rng.standard_normal(n_data)

        fitter = _make_fitter(
            rho_dict,
            _tau_dict_from_vec(tau_obs, n_theta, use_eta=True),
            S,
            cov_rho=cov_rho_zero,
            use_eta=True,
        )
        chi2_raw[t] = fitter.eval_chi_square(theta_true, npatch=n_patch, apply_debias=False)
        chi2_deb[t] = fitter.eval_chi_square(theta_true, npatch=n_patch, apply_debias=True)

        sr, _, _ = fitter.get_least_squares_params_samples(
            npatch=n_patch, apply_debias=False, n_samples=250, verbose=False
        )
        sd, _, _ = fitter.get_least_squares_params_samples(
            npatch=n_patch, apply_debias=True, n_samples=250, verbose=False
        )
        hat = fitter.get_least_squares_params(npatch=n_patch, apply_debias=True)
        covered_raw[t] = np.abs(hat - theta_true) <= np.std(sr, axis=0)
        covered_deb[t] = np.abs(hat - theta_true) <= np.std(sd, axis=0)

    expected_raw_chi2 = n_data / f_h
    assert abs(chi2_raw.mean() - expected_raw_chi2) / expected_raw_chi2 < 0.08
    assert abs(chi2_deb.mean() - n_data) / n_data < 0.08
    assert covered_raw.mean() < 0.55, f"Raw under-coverage check failed: {covered_raw.mean():.3f}"
    assert 0.62 <= covered_deb.mean() <= 0.75, f"Debiased 68% coverage miscalibrated: {covered_deb.mean():.3f}"


def test_run_chain_applies_percival_dodelson_schneider_inflation():
    """``run_chain(apply_debias=True)`` includes Percival/DS inflation beyond Hartlap."""
    n_theta = 10
    n_data = 2 * n_theta  # 20 data points, use_eta=False -> 2 params
    n_params = 2
    n_patch = 55  # f_h = 0.611 (sqrt(1/f_h) = 1.28), m1 = 1.44, m2 = 2.36 (sqrt(m2) = 1.54)

    rho_dict = _synthetic_rho_dict(n_theta)
    sigma = _ar1_cov(n_data, rho=0.4, scale=1e-13)
    dummy_tau = _tau_dict_from_vec(np.zeros(n_data), n_theta, use_eta=False)
    fitter = _make_fitter(rho_dict, dummy_tau, sigma, use_eta=False)
    R = fitter.build_rho_matrix()
    theta_true = np.array([0.05, 1.0])
    fitter.tau_stat_handler.tau_stats = _tau_dict_from_vec(
        R @ theta_true, n_theta, use_eta=False
    )

    np.random.seed(7)
    s_raw, _, _ = fitter.run_chain(
        init=np.array([0.05, 1.0, 0.0, 0.0, 0.0]),
        nwalkers=24,
        nsamples=600,
        discard=150,
        thin=5,
        verbose=False,
        npatch=n_patch,
        apply_debias=False,
    )
    np.random.seed(7)
    s_deb, _, _ = fitter.run_chain(
        init=np.array([0.05, 1.0, 0.0, 0.0, 0.0]),
        nwalkers=24,
        nsamples=600,
        discard=150,
        thin=5,
        verbose=False,
        npatch=n_patch,
        apply_debias=True,
    )
    f_h, m1, m2 = _percival_m1_m2(n_patch, n_data, n_params)
    ratio = np.std(s_deb, axis=0) / np.std(s_raw, axis=0)
    assert np.all(ratio > np.sqrt(1.0 / f_h) * 1.05), (
        f"MCMC error bars are Hartlap-only ({ratio}, sqrt(1/f_h)={np.sqrt(1/f_h):.3f}) "
        f"instead of Percival ({np.sqrt(m2):.3f})"
    )
    np.testing.assert_allclose(ratio, np.sqrt(m2), rtol=0.12)


def test_jackknife_mean_std_iid_scaling_and_zero_mean():
    """``jackknife_mean_std`` uses disjoint blocks without replacement and exact delete-1 scaling."""
    rng = np.random.default_rng(123)
    n = 4000
    w = rng.gamma(2.0, 1.0, size=n)
    y = rng.normal(0.0, 0.3, size=n)
    analytic_se = 0.3 * np.sqrt(np.sum(w**2)) / np.sum(w)

    errs_05 = [
        jackknife_mean_std(rng.normal(0.0, 0.3, size=n), w, remove_size=0.5, n_realization=50)[1]
        for _ in range(40)
    ]
    assert abs(np.mean(errs_05) / analytic_se - 1.0) < 0.12, (
        f"remove_size=0.5 SE ratio={np.mean(errs_05)/analytic_se:.3f} (expected 1.0)"
    )

    # Exact zero-mean weighted data produces finite mean and standard error.
    y_zero = y - np.average(y, weights=w)
    m0, e0 = jackknife_mean_std(y_zero, w, remove_size=0.2, n_realization=50)
    assert np.isfinite(m0) and abs(m0) < 1e-12
    assert np.isfinite(e0) and abs(e0 / analytic_se - 1.0) < 0.15


def test_jackknife_mean_std_spatial_patches_coverage():
    """Delete-1 spatial patch jackknife via ``patch_ids`` recovers correlated spatial variance."""
    rng = np.random.default_rng(456)
    n_patches = 40
    n_per_patch = 200
    patch_ids = np.repeat(np.arange(n_patches), n_per_patch)
    sigma_patch = 0.02
    sigma_gal = 0.01
    true_se = np.sqrt((sigma_patch**2 + sigma_gal**2 / n_per_patch) / n_patches)

    n_trials = 200
    means = np.empty(n_trials)
    errs_spatial = np.empty(n_trials)
    for t in range(n_trials):
        p_eff = rng.normal(0.0, sigma_patch, size=n_patches)
        y = p_eff[patch_ids] + rng.normal(0.0, sigma_gal, size=n_patches * n_per_patch)
        w = rng.uniform(0.5, 1.5, size=y.size)
        m_sp, e_sp = jackknife_mean_std(y, w, patch_ids=patch_ids)
        means[t] = m_sp
        errs_spatial[t] = e_sp

    assert abs(errs_spatial.mean() / true_se - 1.0) < 0.08
    cov68 = float(np.mean(np.abs(means) <= errs_spatial))
    assert 0.62 <= cov68 <= 0.75, f"Spatial patch JK 68% coverage={cov68:.3f}"
