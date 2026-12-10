"""Tests of the joint rho/tau covariance, the leakage-fit residual covariance and the fit."""

import numpy as np
import treecorr

from shear_psf_leakage.rho_tau_cov import CovTauTh, _Corr, _make_interp, fit_leakage, residual_cov

from .test_cov_tau_th import TC_CFG, _synthetic_catalogues

QUAD = dict(nbin_ang=33, nbin_rad=60)


def _rho_design(cov):
    """``D[b]`` with ``(rho @ theta)_tau = sum_b theta_b D[b] @ rho`` on build_joint_cov's vector."""
    n, nf = len(cov.bins), len(cov.fields)
    out = np.zeros((nf, nf * n, len(cov.rho_stats_order) * n))
    for ib, b in enumerate(cov.fields):
        for ic, c in enumerate(cov.fields):
            k = cov.rho_stats_order.index(tuple(sorted((b, c))))
            out[ib, ic * n : (ic + 1) * n, k * n : (k + 1) * n] = np.eye(n)
    return out


def _cov(center_stars=False, **kwargs):
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=300, n_star=300)
    theta = np.geomspace(0.05, 500.0, 50)
    return CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        area=4.0,
        center_stars=center_stars,
        xi_plus=(theta, 1e-4 * theta**-0.8),
        xi_minus=(theta, 3e-5 * theta**-0.6),
        **kwargs,
    )


def test_joint_cov_contains_the_tau_cov():
    cov = _cov()
    joint = cov.build_joint_cov(**QUAD)
    n = TC_CFG["nbins"]
    assert joint.shape == (9 * n, 9 * n)
    assert np.allclose(joint, joint.T, rtol=1e-12, atol=0)
    assert np.allclose(joint[6 * n :, 6 * n :], cov.build_cov(**QUAD), rtol=1e-12, atol=0)


def test_residual_cov_is_the_contraction_of_the_joint_cov():
    """V(theta) in closed form equals C_tt - B C_rt - C_tr B^T + B C_rr B^T of the model."""
    theta = np.array([0.03, 1.4, -0.8])
    for center_stars in (False, True):
        cov = _cov(center_stars)
        n = TC_CFG["nbins"]
        joint = cov.build_joint_cov(theta, **QUAD)
        b = np.einsum("i,iab->ab", theta, _rho_design(cov))
        c_rr, c_rt, c_tt = joint[: 6 * n, : 6 * n], joint[: 6 * n, 6 * n :], joint[6 * n :, 6 * n :]
        contracted = c_tt - b @ c_rt - c_rt.T @ b.T + b @ c_rr @ b.T
        closed = residual_cov(theta, *cov.residual_cov_terms(**QUAD))
        scale = np.sqrt(np.outer(np.diag(closed), np.diag(closed)))
        print("contraction vs closed form:", np.max(np.abs(contracted - closed) / scale),
              "largest cancelling term / result:", np.max(np.abs(b @ c_rr @ b.T) / scale))
        assert np.max(np.abs(contracted - closed) / scale) < 1e-8
        # The template noise is positive: the residual is noisier than tau alone.
        v0, w = cov.residual_cov_terms(**QUAD)
        assert np.all(np.diag(closed) > np.diag(v0))
        assert np.allclose(closed, residual_cov(theta, v0, w), rtol=1e-14)


def test_exact_template_carries_no_noise():
    cov = _cov()
    _, w = cov.residual_cov_terms(noisy_templates=("2", "5"), **QUAD)
    assert np.all(w[0] == 0) and np.all(w[:, 0] == 0)
    assert np.any(w[1, 1] != 0)


def test_rho_shot_noise_against_noise_realisations():
    """Cov(rho, rho) of pure point noise on fixed positions is the shot-noise term."""
    rng = np.random.default_rng(5)
    n_star, n_real = 250, 600
    ra, dec = rng.uniform(0.0, 2.0, n_star), rng.uniform(0.0, 2.0, n_star)
    chol = np.linalg.cholesky(np.array([[4.0, 1.0], [1.0, 1.0]]) * 1e-4)
    config = dict(TC_CFG, num_threads=1, bin_slop=0)

    def measure(a, b=None):
        gg = treecorr.GGCorrelation(config)
        gg.process(a, b)
        return gg.xip, gg.weight

    rows = []
    for _ in range(n_real):
        f = np.einsum("ab,bsk->ask", chol, rng.normal(size=(2, n_star, 2)))
        cats = [
            treecorr.Catalog(ra=ra, dec=dec, g1=x[:, 0], g2=x[:, 1], ra_units="deg", dec_units="deg")
            for x in f
        ]
        aa, npairs = measure(cats[0])
        bb, _ = measure(cats[1])
        ab, _ = measure(cats[0], cats[1])
        rows.append(np.concatenate([aa, bb, ab]))
    sample = np.cov(np.array(rows).T)

    s_aa, s_bb, s_ab = 4.0e-4, 1.0e-4, 1.0e-4
    n = TC_CFG["nbins"]
    expected = {
        (0, 0): 2 * s_aa**2,
        (1, 1): 2 * s_bb**2,
        (2, 2): s_aa * s_bb + s_ab**2,
        (0, 1): 2 * s_ab**2,
        (0, 2): 2 * s_aa * s_ab,
        (1, 2): 2 * s_bb * s_ab,
    }
    for (i, j), value in expected.items():
        measured = np.diag(sample[i * n : (i + 1) * n, j * n : (j + 1) * n]) * npairs
        assert abs(np.mean(measured) / value - 1) < (0.1 if i == j else 0.2), (i, j, measured / value)


def test_rho_shot_noise_term_matches_pair_counts():
    cov = _cov(num_threads=1)
    gg = treecorr.GGCorrelation(dict(TC_CFG, num_threads=1))
    gg.process(cov.psf)
    s = cov._sigma_cen
    block = cov._sn(("0", "2"), ("2", "5"))
    expected = (s[("0", "2")] * s[("2", "5")] + s[("0", "5")] * s[("2", "2")]) / gg.weight
    assert np.allclose(np.diag(block), expected, rtol=1e-12)
    assert np.all(cov._sn(("0", "2"), ("g", "2")) == 0)
    # TreeCorr's own shot noise of an auto-correlation.
    assert np.allclose(np.diag(cov._sn(("0", "0"), ("0", "0"))), gg.varxip, rtol=1e-10)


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
    assert np.allclose(fixed["cov"], np.linalg.inv(x.T @ np.linalg.solve(v0, x)), rtol=1e-12)
    assert np.array_equal(fit_leakage(x, y, v0, np.zeros_like(w))["theta"], fixed["theta"])


def test_a_constant_star_field_has_zero_rho_and_template_covariance():
    # A star field that is only its constant mean does not fluctuate: shot noise,
    # mixed term, cosmic variance and template noise W[0, 0] all vanish.
    cov = _cov()
    r = np.geomspace(0.08, 850.0, 30)
    floor = 2e-4
    const = _make_interp(r, np.full(30, floor))
    zero = _make_interp(r, np.zeros(30))
    stat = ("0", "0")
    cov._sigma[stat] = 0.5 * floor
    cov._sigma_cen[stat] = 0.0
    cov._corr[stat] = _Corr(const, zero)
    raw_cv = cov._cv(stat, stat, compute_minus=False, **QUAD)
    raw_mt = cov._mt(stat, stat, **QUAD)
    cov._corr[stat] = _Corr(const, zero, floor=floor)
    assert np.max(np.abs(cov._cv(stat, stat, compute_minus=False, **QUAD))) < 1e-12 * np.max(raw_cv)
    assert np.max(np.abs(cov._mt(stat, stat, **QUAD))) < 1e-12 * np.max(raw_mt)
    assert np.max(np.abs(cov.cov_block(stat, stat, compute_minus=False, **QUAD))) < 1e-12 * np.max(
        raw_cv + raw_mt
    )
    _, w = cov.residual_cov_terms(noisy_templates=("0",), compute_minus=False, **QUAD)
    n = TC_CFG["nbins"]
    assert np.max(np.abs(w[0, 0, :n, :n])) < 1e-12 * np.max(raw_mt)


def test_residual_cov_respects_include_star_mt_false():
    theta = np.array([0.03, 1.4, -0.8])
    cov = _cov(center_stars=False)
    n = TC_CFG["nbins"]
    joint = cov.build_joint_cov(theta, include_star_mt=False, **QUAD)
    b = np.einsum("i,iab->ab", theta, _rho_design(cov))
    c_rr, c_rt, c_tt = joint[: 6 * n, : 6 * n], joint[: 6 * n, 6 * n :], joint[6 * n :, 6 * n :]
    contracted = c_tt - b @ c_rt - c_rt.T @ b.T + b @ c_rr @ b.T
    closed = residual_cov(theta, *cov.residual_cov_terms(include_star_mt=False, **QUAD))
    scale = np.sqrt(np.outer(np.diag(closed), np.diag(closed)))
    assert np.max(np.abs(contracted - closed) / scale) < 1e-8
