"""Unit tests for CovTauTh fixes (area, MT factor-of-2, star MT, cross SN, blind-safety, centring)."""

from unittest.mock import patch

import healpy as hp
import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.special import j0

from shear_psf_leakage.rho_tau_cov import CovTauTh


def _synthetic_catalogues(n_gal=400, n_star=300, seed=42, add_star_mean=True):
    rng = np.random.default_rng(seed)
    ra_g = rng.uniform(0.0, 2.0, n_gal)
    dec_g = rng.uniform(0.0, 2.0, n_gal)
    e1_g = rng.normal(0.0, 0.28, n_gal)
    e2_g = rng.normal(0.0, 0.28, n_gal)
    w_g = rng.uniform(0.5, 1.5, n_gal)

    ra_s = rng.uniform(0.0, 2.0, n_star)
    dec_s = rng.uniform(0.0, 2.0, n_star)
    p1 = rng.normal(0.015 if add_star_mean else 0.0, 0.02, n_star)
    p2 = rng.normal(-0.01 if add_star_mean else 0.0, 0.02, n_star)
    # Correlated PSF error & size error so cross-shot-noise is non-zero
    de1 = 0.25 * p1 + rng.normal(0.002 if add_star_mean else 0.0, 0.005, n_star)
    de2 = 0.25 * p2 + rng.normal(-0.002 if add_star_mean else 0.0, 0.005, n_star)
    t_psf = np.full(n_star, 0.40)
    t_star = t_psf * (1.0 + rng.normal(0.005 if add_star_mean else 0.0, 0.02, n_star))

    cat_gal = {
        "RA": ra_g,
        "Dec": dec_g,
        "e1": e1_g,
        "e2": e2_g,
        "w": w_g,
    }
    cat_psf = {
        "RA": ra_s,
        "Dec": dec_s,
        "HSM_G1_PSF": p1,
        "HSM_G2_PSF": p2,
        "HSM_G1_STAR": p1 + de1,
        "HSM_G2_STAR": p2 + de2,
        "HSM_T_PSF": t_psf,
        "HSM_T_STAR": t_star,
    }
    return cat_gal, cat_psf


TC_CFG = {
    "nbins": 5,
    "min_sep": 1.0,
    "max_sep": 60.0,
    "sep_units": "arcmin",
}


def test_area_from_footprint_mask_beats_sparse_pixels():
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=100, n_star=100)
    nside = 64
    mask = np.zeros(hp.nside2npix(nside), dtype=np.float32)
    mask[:20] = 1.0
    expected_deg2 = 20 * hp.nside2pixarea(nside, degrees=True)

    cov_mask = CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        footprint_mask=mask,
        xi_plus=lambda x: np.zeros_like(x),
        xi_minus=lambda x: np.zeros_like(x),
    )
    cov_sparse = CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        nside=4096,
        xi_plus=lambda x: np.zeros_like(x),
        xi_minus=lambda x: np.zeros_like(x),
    )
    assert np.isclose(cov_mask.A, expected_deg2 * 3600.0, rtol=1e-12)
    assert cov_sparse.A < cov_mask.A
    assert np.isclose(cov_mask.n_star, 100 / cov_mask.A, rtol=1e-12)


def test_area_from_footprint_mask_fractional_and_native_ordering(tmp_path):
    nside = 16
    pixarea = hp.nside2pixarea(nside, degrees=True)
    # Fractional [0, 1] mask with hp.UNSEEN (negative) pixels ignored
    frac = np.full(hp.nside2npix(nside), hp.UNSEEN, dtype=np.float64)
    frac[:10] = 0.5
    frac[10:15] = 1.0
    assert np.isclose(
        CovTauTh.get_area_from_mask(frac), (10 * 0.5 + 5 * 1.0) * pixarea, rtol=1e-12
    )
    # Binary uint8 NESTED FITS file read natively without passing nest=True
    nest_mask = np.zeros(hp.nside2npix(nside), dtype=np.uint8)
    nest_mask[:12] = 1
    nest_path = tmp_path / "mask_nest.fits"
    hp.write_map(str(nest_path), nest_mask, nest=True, dtype=np.uint8, overwrite=True)
    assert np.isclose(
        CovTauTh.get_area_from_mask(nest_path), 12 * pixarea, rtol=1e-12
    )


def test_blind_safe_default_refuses_omitted_xi_pm():
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=60, n_star=60)
    with pytest.raises(ValueError, match="blinded catalogues"):
        CovTauTh(cat_gal, cat_psf, 1, TC_CFG, area=4.0)
    # Opting in explicitly works on synthetic/unblinded catalogues
    cov = CovTauTh(cat_gal, cat_psf, 1, TC_CFG, area=4.0, use_data_xi_pm=True)
    assert cov.xi_plus_itp is not None and cov.xi_minus_itp is not None


def test_blind_safe_skips_galaxy_galaxy_treecorr():
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=100, n_star=100)
    theta = np.geomspace(0.05, 500.0, 50)
    xip = 1e-4 * (theta / 1.0) ** (-0.8)
    xim = 2e-5 * (theta / 1.0) ** (-0.8)

    orig_build = CovTauTh.build_interpolator
    seen_gal_gal = []

    def spy_build(self, cat_1, cat_2, type):
        if cat_1 is self.gal and cat_2 is self.gal:
            seen_gal_gal.append(type)
        return orig_build(self, cat_1, cat_2, type)

    with patch.object(CovTauTh, "build_interpolator", spy_build):
        cov = CovTauTh(
            cat_gal,
            cat_psf,
            1,
            TC_CFG,
            area=4.0,
            xi_plus=(theta, xip),
            xi_minus=(theta, xim),
        )

    assert seen_gal_gal == []
    assert np.isclose(cov.xi_plus_itp(1.0), 1e-4, rtol=5e-3)
    # Small-scale extrapolation holds value below theta[0]
    assert np.isclose(cov.xi_plus_itp(0.01), xip[0], rtol=1e-12)


def test_compute_mt_factor_of_2_and_star_mixed_term():
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=200, n_star=200)
    rho_const = 2.5e-5
    xi_const = 4.0e-5
    cov = CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        area=4.0,
        xi_plus=lambda x: np.full_like(x, xi_const, dtype=float),
        xi_minus=lambda x: np.zeros_like(x, dtype=float),
    )
    # Override rho_0 interpolator with a constant so integral over [0, pi] is exact = pi * rho_const
    cov.component_dict["00"]["bc"]["p"] = lambda x: np.full_like(x, rho_const, dtype=float)

    mt_gal_only = cov.compute_mt("00", include_star_mt=False)
    expected_gal = cov.sigma_e * rho_const / (cov.A * cov.n_e)
    assert np.allclose(mt_gal_only, expected_gal, rtol=1e-10)

    mt_both = cov.compute_mt("00", include_star_mt=True)
    expected_star = cov.sigma_00 * xi_const / (cov.A * cov.n_star)
    assert np.allclose(mt_both, expected_gal + expected_star, rtol=1e-10)


def test_cross_shot_noise_and_symmetry():
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=300, n_star=300)
    theta = np.geomspace(0.05, 500.0, 50)
    xip = 1e-4 * (theta / 1.0) ** (-0.8)
    xim = 3e-5 * (theta / 1.0) ** (-0.6)
    cov = CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        area=4.0,
        xi_plus=(theta, xip),
        xi_minus=(theta, xim),
    )
    sn_00 = cov.compute_sn("00")
    sn_22 = cov.compute_sn("22")
    sn_02 = cov.compute_sn("02")

    corr_02 = cov.sigma_02 / np.sqrt(cov.sigma_00 * cov.sigma_22)
    expected_diag = corr_02 * np.sqrt(np.diag(sn_00) * np.diag(sn_22))
    assert np.allclose(np.diag(sn_02), expected_diag, rtol=1e-12)
    assert np.allclose(sn_02 - np.diag(np.diag(sn_02)), 0.0)

    # Off-switch yields zeros
    assert np.allclose(cov.compute_sn("02", include_cross_sn=False), 0.0)

    full = cov.build_cov(nbin_ang=33, nbin_rad=40)
    assert full.shape == (15, 15)
    assert np.allclose(full, full.T, rtol=1e-10, atol=1e-15)


def test_star_centring_default_uncentred_and_opt_in_removes_mean():
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=100, n_star=200, add_star_mean=True)
    cov_default = CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        area=4.0,
        xi_plus=lambda x: np.zeros_like(x, dtype=float),
        xi_minus=lambda x: np.zeros_like(x, dtype=float),
    )
    cov_cen = CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        area=4.0,
        center_stars=True,
        xi_plus=lambda x: np.zeros_like(x, dtype=float),
        xi_minus=lambda x: np.zeros_like(x, dtype=float),
    )
    cov_raw = CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        area=4.0,
        center_stars=False,
        xi_plus=lambda x: np.zeros_like(x, dtype=float),
        xi_minus=lambda x: np.zeros_like(x, dtype=float),
    )
    assert cov_default.center_stars is False
    assert np.isclose(cov_default.sigma_00, cov_raw.sigma_00, rtol=1e-14)
    assert np.isclose(np.mean(cov_default.psf.g1), np.mean(cov_raw.psf.g1), rtol=1e-14)
    assert np.isclose(np.mean(cov_cen.psf.g1), 0.0, atol=1e-14)
    assert np.isclose(np.mean(cov_cen.psf_error.g1), 0.0, atol=1e-14)
    assert np.isclose(np.mean(cov_cen.size_error.g1), 0.0, atol=1e-14)
    assert abs(np.mean(cov_raw.psf.g1)) > 5e-3
    assert cov_cen.sigma_00 < cov_raw.sigma_00


def _covariance(star_offset=0.0):
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=150, n_star=150)
    for k in ("HSM_G1_PSF", "HSM_G1_STAR"):
        cat_psf[k] = cat_psf[k] + star_offset
    theta = np.geomspace(0.05, 500.0, 50)
    return CovTauTh(
        cat_gal,
        cat_psf,
        1,
        TC_CFG,
        area=4.0,
        xi_plus=(theta, 1e-4 * theta**-0.8),
        xi_minus=(theta, 3e-5 * theta**-0.6),
    )


def test_tau_cosmic_variance_only_with_theta_and_quadratic_in_it():
    cov = _covariance()
    quad = {"nbin_ang": 33, "nbin_rad": 40}
    base = cov.build_cov(**quad)
    theta = np.array([0.02, 1.2, 0.8])
    assert np.allclose(cov.build_cov(theta=0 * theta, **quad), base, rtol=1e-12)
    extra = cov.build_cov(theta=theta, **quad) - base
    twice = cov.build_cov(theta=2 * theta, **quad) - base
    assert np.all(np.diag(extra) > 0)
    assert np.allclose(twice, 4 * extra, rtol=1e-8, atol=1e-8 * np.abs(extra).max())


def test_tau_cosmic_variance_ignores_the_mean_of_the_stars():
    """The galaxies are mean-subtracted, so a constant PSF ellipticity does not leak."""
    quad = {"nbin_ang": 33, "nbin_rad": 40, "theta": (0.05, 0.0, 0.0)}
    a, b = (_covariance(star_offset=x).compute_cv_tau("00", **quad) for x in (0, 0.03))
    assert np.allclose(a, b, rtol=1e-8)


def test_cv_minus_matches_hankel_space():
    """With f(r) = int l dl / 2 pi F(l) J_4(l r), the minus term over all directions is
    int l dl F1 F2 J_0(l b_i) J_0(l b_j) / (4 pi A). F = 2 pi l^4 exp(-l^2 s^2 / 2)
    gives f = r^4 / s^10 exp(-r^2 / 2 s^2)."""
    cov = object.__new__(CovTauTh)
    cov.bins, cov.A = np.array([1.0, 10.0, 60.0]), 1.0
    s1, s2 = 30.0, 45.0
    got = cov._compute_cv_minus(
        *(lambda r, s=s: r**4 / s**10 * np.exp(-(r**2) / (2 * s**2)) for s in (s1, s2))
    )
    ell = np.linspace(0.0, 12.0 / s1, 20001)
    power = (2 * np.pi * ell**4) ** 2 * np.exp(-(ell**2) * (s1**2 + s2**2) / 2)
    j = j0(ell * cov.bins[:, None])
    want = simpson(ell * power * j[:, None] * j[None], x=ell) / (4 * np.pi)
    assert np.allclose(got, want, rtol=1e-6)


def test_mean_over_disc():
    """The mean separation of two points in a disc of radius R is 128 R / 45 pi."""
    radius = 7.0
    area = np.pi * radius**2
    assert np.isclose(CovTauTh._mean_over_disc(np.ones_like, area), 1.0, rtol=1e-6)
    assert np.isclose(
        CovTauTh._mean_over_disc(lambda r: r, area), 128 * radius / 45 / np.pi, rtol=1e-6
    )


def _constant_star_covariance(**kwargs):
    """Stars of one ellipticity, without cosmic shear unless ``xi`` is given."""
    cat_gal, cat_psf = _synthetic_catalogues(n_gal=3000, n_star=3000)
    cat_psf["HSM_G1_PSF"][:], cat_psf["HSM_G2_PSF"][:] = 0.03, -0.01
    cat_psf["HSM_G1_STAR"][:], cat_psf["HSM_G2_STAR"][:] = 0.03, -0.01
    xi = kwargs.pop("xi", 0.0)
    config = {**TC_CFG, "max_sep": 20.0}
    return CovTauTh(
        cat_gal,
        cat_psf,
        1,
        config,
        area=4.0,
        xi_plus=lambda r: np.full_like(r, xi, dtype=float),
        xi_minus=np.zeros_like,
        **kwargs,
    )


def test_constant_stars_do_not_correlate_with_mean_subtracted_galaxies():
    """tau_0 of a constant star field is the galaxies' mean ellipticity times it: its
    covariance between scales is var(mean) |p|^2, and nothing once the mean is out."""
    cov = _constant_star_covariance()
    off = ~np.eye(TC_CFG["nbins"], dtype=bool)
    p2 = 0.03**2 + 0.01**2
    kept = cov.compute_00_comp(subtract_galaxy_mean=False)
    assert np.allclose(kept[off], cov.sigma_e * p2 / (cov.n_e * cov.A), rtol=1e-3)
    assert np.all(np.abs(cov.compute_00_comp()[off]) < 1e-3 * kept[off])


def test_galaxy_mean_takes_out_the_mean_shear():
    """A shear that is the same all over the survey is all in the galaxies' mean."""
    xi = 1e-5
    quiet, shear = _constant_star_covariance(), _constant_star_covariance(xi=xi)
    extra = shear.compute_galaxy_mean("00") - quiet.compute_galaxy_mean("00")
    assert np.allclose(extra, 0.5 * xi * (0.03**2 + 0.01**2), rtol=1e-3)


def test_galaxy_mean_does_not_change_a_fit_with_free_constants():
    cov = _covariance(star_offset=0.02)
    quad = {"nbin_ang": 33, "nbin_rad": 40}
    constants = np.hstack([cov._constant_shape[f] for f in "025"]).T
    rng = np.random.default_rng(0)
    design = np.column_stack([rng.normal(size=(len(constants), 3)), constants])
    tau = rng.normal(size=len(constants))
    covs = [cov.build_cov(subtract_galaxy_mean=x, **quad) for x in (True, False)]
    jitter = 1e-3 * np.diag(np.diag(covs[1]))
    scale = np.sqrt(np.diag(covs[1]))
    x, y = design / scale[:, None], tau / scale
    (theta_a, error_a), (theta_b, error_b) = (
        (error @ x.T @ inverse @ y, np.diag(error))
        for inverse in (np.linalg.inv((c + jitter) / np.outer(scale, scale)) for c in covs)
        for error in (np.linalg.inv(x.T @ inverse @ x),)
    )
    assert not np.allclose(covs[0], covs[1], rtol=0.01, atol=0)
    assert np.allclose(theta_a[:3], theta_b[:3], rtol=1e-6)
    assert np.allclose(error_a[:3], error_b[:3], rtol=1e-6)
