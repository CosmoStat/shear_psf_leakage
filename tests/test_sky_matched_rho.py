"""Known-answer tests of sky-matched rho statistics and CovTauTh(match_rho_sky=True)."""

from unittest.mock import patch

import healpy as hp
import numpy as np
import pytest
import treecorr

from shear_psf_leakage.rho_tau_cov import (
    CovTauTh,
    chip_weights,
    exposures_at_stars,
    residual_cov,
    star_sky_weights,
)
from shear_psf_leakage.rho_tau_stat import (
    RhoStat,
    SameChipPairs,
    TauStat,
    same_chip_factor,
)

CONFIG = {
    "nbins": 5,
    "min_sep": 1.0,
    "max_sep": 60.0,
    "sep_units": "arcmin",
    "num_threads": 2,
}
THETA = np.array([0.03, 1.4, -0.8])
SIDE = 40.0


def _points(rng, n, contrast=0.0):
    ra = rng.uniform(0.0, 0.5 * SIDE, n) + 0.5 * SIDE * (
        rng.uniform(size=n) < 0.5 * (1 + contrast)
    )
    top = np.sin(np.radians(0.5 * SIDE))
    return ra, np.degrees(np.arcsin(rng.uniform(-top, top, n)))


def _catalogues(n_gal=10_000, n_star=10_000, contrast=0.5, seed=42):
    rng = np.random.default_rng(seed)
    ra, dec = _points(rng, n_gal, contrast=0.0)
    e1, e2 = rng.normal(0.0, 0.28, (2, n_gal))
    gal = {
        "RA": ra,
        "Dec": dec,
        "e1": e1,
        "e2": e2,
        "w": rng.uniform(0.5, 1.5, n_gal),
    }
    ra, dec = _points(rng, n_star, contrast=contrast)
    p = rng.normal(0.0, 0.02, (2, n_star)) + np.array([[0.015], [-0.01]])
    de = (
        0.25 * p
        + rng.normal(0.0, 0.005, (2, n_star))
        + np.array([[0.002], [-0.002]])
    )
    star = {"RA": ra, "Dec": dec, "HSM_T_PSF": np.full(n_star, 0.4)}
    star["HSM_T_STAR"] = 0.4 * (1.0 + rng.normal(0.005, 0.02, n_star))
    for i in (0, 1):
        star[f"HSM_G{i + 1}_PSF"], star[f"HSM_G{i + 1}_STAR"] = (
            p[i],
            p[i] + de[i],
        )
    return gal, star


def _cov(star_xi=None, cats=None, **kwargs):
    r = np.geomspace(0.05, 1500.0, 50)
    kwargs = {
        "xi_plus": (r, 1e-4 * r**-0.8),
        "xi_minus": (r, 3e-5 * r**-0.6),
        "nside": 32,
        **kwargs,
    }

    def given(self, a, b=None):
        if star_xi is np.zeros_like:
            return np.zeros_like, np.zeros_like
        sigma = self._zero_lag(a, b or a, weights=self.star_weights)
        return (lambda rr: sigma * star_xi(rr)), np.zeros_like

    with patch.object(
        CovTauTh, "_measure", given if star_xi else CovTauTh._measure
    ):
        return CovTauTh(*(cats or _catalogues()), 1, CONFIG, **kwargs)


def test_star_sky_weights_matches_galaxy_density():
    gal, star = _catalogues(n_gal=40_000, n_star=30_000, contrast=0.5, seed=7)
    w_deg = star_sky_weights(
        gal["RA"],
        gal["Dec"],
        gal["w"],
        star["RA"],
        star["Dec"],
        nside=32,
        units="deg",
    )
    w_rad = star_sky_weights(
        np.deg2rad(gal["RA"]),
        np.deg2rad(gal["Dec"]),
        gal["w"],
        np.deg2rad(star["RA"]),
        np.deg2rad(star["Dec"]),
        nside=32,
        units="rad",
    )
    assert np.allclose(w_deg, w_rad, rtol=1e-12, atol=0)
    assert np.mean(w_deg) == pytest.approx(1.0, rel=1e-12)

    # Weighted star sum per occupied pixel matches galaxy weight up to global scale.
    pg = hp.ang2pix(32, gal["RA"], gal["Dec"], lonlat=True)
    ps = hp.ang2pix(32, star["RA"], star["Dec"], lonlat=True)
    npix = hp.nside2npix(32)
    ng = np.bincount(pg, weights=gal["w"], minlength=npix)
    ns_w = np.bincount(ps, weights=w_deg, minlength=npix)
    ns = np.bincount(ps, minlength=npix)
    both = (ng > 0) & (ns > 0)
    ratios = ns_w[both] / ng[both]
    assert np.allclose(ratios, ratios[0], rtol=1e-12)

    # Stars in empty-galaxy pixels receive zero weight.
    empty_gal = (ng == 0) & (ns > 0)
    assert np.all(ns_w[empty_gal] == 0.0)

    # Uniform w_gal=None matches ones.
    w_none = star_sky_weights(
        gal["RA"],
        gal["Dec"],
        None,
        star["RA"],
        star["Dec"],
        nside=32,
        units="deg",
    )
    w_ones = star_sky_weights(
        gal["RA"],
        gal["Dec"],
        np.ones_like(gal["RA"]),
        star["RA"],
        star["Dec"],
        nside=32,
        units="deg",
    )
    assert np.allclose(w_none, w_ones, rtol=1e-12)

    with pytest.raises(ValueError, match="units"):
        star_sky_weights(
            gal["RA"],
            gal["Dec"],
            gal["w"],
            star["RA"],
            star["Dec"],
            units="arcmin",
        )


def test_match_rho_sky_cancels_psf_cosmic_variance_and_preserves_contractions():
    """With 3:1 star density contrast, match_rho_sky=True cancels PSF cosmic variance."""
    cats = _catalogues(n_gal=400_000, n_star=300_000, contrast=0.5, seed=3)
    cov_plain = _cov(
        lambda r: np.exp(-(r**2) / (2 * 300.0**2)),
        cats=cats,
        match_rho_sky=False,
    )
    cov_match = _cov(
        lambda r: np.exp(-(r**2) / (2 * 300.0**2)),
        cats=cats,
        match_rho_sky=True,
    )

    rho_0 = ("star", "0", "0")
    var_plain = cov_plain.elementary_cov[
        cov_plain.estimators.index(rho_0), cov_plain.estimators.index(rho_0)
    ]
    var_match = cov_match.elementary_cov[
        cov_match.estimators.index(rho_0), cov_match.estimators.index(rho_0)
    ]
    _, w_plain = cov_plain.residual_cov_terms()
    _, w_match = cov_match.residual_cov_terms()
    assert w_plain[0, 0, 2, 3] / var_plain[2, 3] == pytest.approx(
        0.055, abs=0.01
    )
    assert abs(w_match[0, 0, 2, 3] / var_match[2, 3]) < 0.002

    # Contraction consistency: residual @ joint @ residual.T == V(theta), positive definite.
    n, nf = len(cov_match.bins), len(cov_match.fields)
    joint = cov_match.build_joint_cov(THETA)
    assert np.allclose(joint, joint.T, rtol=1e-12, atol=0)
    residual = np.zeros((nf * n, 9 * n))
    for i, c in enumerate(cov_match.fields):
        residual[i * n : (i + 1) * n, (6 + i) * n : (7 + i) * n] = np.eye(n)
        for t, b in zip(THETA, cov_match.fields):
            k = cov_match.rho_stats_order.index(tuple(sorted((b, c))))
            residual[i * n : (i + 1) * n, k * n : (k + 1) * n] = -t * np.eye(n)
    v = residual_cov(THETA, *cov_match.residual_cov_terms())
    scale = np.sqrt(np.outer(np.diag(v), np.diag(v)))
    assert np.max(np.abs(residual @ joint @ residual.T - v) / scale) < 1e-10
    assert np.linalg.eigvalsh(v / scale).min() > 0


def test_match_rho_sky_shot_noise_matches_monte_carlo():
    """Two-orientation weighted shot noise matches exact pair sums and Monte Carlo."""
    rng = np.random.default_rng(19)
    n_gal, n_star, width = 2_000, 400, 4.0
    ra_g = rng.uniform(0.0, width, n_gal)
    dec_g = rng.uniform(-0.5 * width, 0.5 * width, n_gal)
    # 3:1 star density contrast across the patch halves.
    ra_s = rng.uniform(0.0, 0.5 * width, n_star) + 0.5 * width * (
        rng.uniform(size=n_star) < 0.75
    )
    dec_s = rng.uniform(-0.5 * width, 0.5 * width, n_star)
    # Place a few stars outside the galaxy patch so some receive zero sky weight.
    ra_s[:10] = width + 3.0
    gal = {
        "RA": ra_g,
        "Dec": dec_g,
        "e1": rng.normal(0.0, 0.28, n_gal),
        "e2": rng.normal(0.0, 0.28, n_gal),
        "w": np.ones(n_gal),
    }
    p = rng.normal(0.0, 0.02, (2, n_star))
    de = rng.normal(0.0, 0.01, (2, n_star))
    star = {
        "RA": ra_s,
        "Dec": dec_s,
        "HSM_G1_PSF": p[0],
        "HSM_G2_PSF": p[1],
        "HSM_G1_STAR": p[0] + de[0],
        "HSM_G2_STAR": p[1] + de[1],
        "HSM_T_PSF": np.ones(n_star),
        "HSM_T_STAR": np.ones(n_star),
    }
    cfg = {
        "nbins": 4,
        "min_sep": 5.0,
        "max_sep": 60.0,
        "sep_units": "arcmin",
        "num_threads": 2,
    }
    with patch.object(
        CovTauTh, "_measure", lambda self, *a: (np.zeros_like, np.zeros_like)
    ):
        cov = CovTauTh(
            gal,
            star,
            1,
            cfg,
            xi_plus=np.zeros_like,
            xi_minus=np.zeros_like,
            center_stars=True,
            nside=32,
            match_rho_sky=True,
        )
    assert np.any(cov.star_weights == 0.0)
    rho_0 = ("star", "0", "0")
    rho_2 = ("star", "0", "2")
    pred_auto = np.diag(
        cov.elementary_cov[
            cov.estimators.index(rho_0), cov.estimators.index(rho_0)
        ]
    )
    pred_cross = np.diag(
        cov.elementary_cov[
            cov.estimators.index(rho_2), cov.estimators.index(rho_2)
        ]
    )
    s0, s2 = cov._sigma["0", "0"], cov._sigma["2", "2"]
    w_s = cov.star_weights

    # Exact pairwise spherical separations (arcmin) and 4000-realisation white-noise MC.
    ra_r, dec_r = np.deg2rad(ra_s), np.deg2rad(dec_s)
    xyz = np.column_stack(
        [
            np.cos(dec_r) * np.cos(ra_r),
            np.cos(dec_r) * np.sin(ra_r),
            np.sin(dec_r),
        ]
    )
    sep_am = np.rad2deg(np.arccos(np.clip(xyz @ xyz.T, -1.0, 1.0))) * 60.0
    edges = np.geomspace(5.0, 60.0, 5)

    rng_mc = np.random.default_rng(101)
    n_mc = 4_000
    a1 = rng_mc.normal(0.0, np.sqrt(s0), (n_mc, n_star))
    a2 = rng_mc.normal(0.0, np.sqrt(s0), (n_mc, n_star))
    b1 = rng_mc.normal(0.0, np.sqrt(s2), (n_mc, n_star))
    b2 = rng_mc.normal(0.0, np.sqrt(s2), (n_mc, n_star))

    exact_auto, exact_cross, mc_auto, mc_cross = [], [], [], []
    for b in range(4):
        i, j = np.where((sep_am >= edges[b]) & (sep_am < edges[b + 1]))
        wi = w_s[i]
        z_norm = np.sum(wi)
        w_same = 2.0 * np.sum(wi**2) / z_norm**2
        w_swap = 2.0 * np.sum(wi * w_s[j]) / z_norm**2
        exact_auto.append((w_same + w_swap) * s0**2)
        exact_cross.append(w_same * s0 * s2)
        mc_auto.append(
            np.var(
                np.sum(wi * (a1[:, i] * a1[:, j] + a2[:, i] * a2[:, j]), axis=1)
                / z_norm,
                ddof=1,
            )
        )
        mc_cross.append(
            np.var(
                np.sum(wi * (a1[:, i] * b1[:, j] + a2[:, i] * b2[:, j]), axis=1)
                / z_norm,
                ddof=1,
            )
        )
    assert np.allclose(np.array(exact_auto) / pred_auto, 1.0, atol=0.03)
    assert np.allclose(np.array(exact_cross) / pred_cross, 1.0, atol=0.03)
    assert np.allclose(np.array(mc_auto) / pred_auto, 1.0, atol=0.10)
    assert np.allclose(np.array(mc_cross) / pred_cross, 1.0, atol=0.10)


def test_rho_stat_sky_matched_removes_star_density_beta_bias(tmp_path):
    """When PSF residuals are larger in sparse sky, sky-matched RhoStat recovers true beta."""
    rng = np.random.default_rng(123)
    n_gal, n_star = 30_000, 15_000
    ra_g, dec_g = _points(rng, n_gal, contrast=0.0)
    ra_s, dec_s = _points(
        rng, n_star, contrast=0.6
    )  # 4:1 star density contrast

    # Smooth coherent PSF residual field whose amplitude is 2x larger in the sparse half (RA < SIDE/2).
    nside_field = 128
    cl = np.zeros(3 * nside_field)
    ell = np.arange(3 * nside_field)
    cl[2:] = 1e-4 * np.exp(-((ell[2:] / 80.0) ** 2))
    np.random.seed(77)
    _, q_map, u_map = hp.synfast(
        [np.zeros_like(cl), cl, cl, np.zeros_like(cl)],
        nside_field,
        pol=True,
        new=True,
    )

    pg = hp.ang2pix(nside_field, ra_g, dec_g, lonlat=True)
    ps = hp.ang2pix(nside_field, ra_s, dec_s, lonlat=True)
    amp_g = np.where(ra_g < 0.5 * SIDE, 2.0, 1.0)
    amp_s = np.where(ra_s < 0.5 * SIDE, 2.0, 1.0)
    de1_g, de2_g = amp_g * q_map[pg], amp_g * u_map[pg]
    de1_s, de2_s = amp_s * q_map[ps], amp_s * u_map[ps]

    beta_true = 1.0
    gal = {
        "RA": ra_g,
        "Dec": dec_g,
        "w": np.ones(n_gal),
        "e1": beta_true * de1_g,
        "e2": beta_true * de2_g,
    }
    star = {
        "RA": ra_s,
        "Dec": dec_s,
        "HSM_G1_PSF": np.zeros(n_star),
        "HSM_G2_PSF": np.zeros(n_star),
        "HSM_G1_STAR": de1_s,
        "HSM_G2_STAR": de2_s,
        "HSM_T_PSF": np.ones(n_star),
        "HSM_T_STAR": np.ones(n_star),
    }

    params = {
        **CovTauTh.PARAMS,
        "patch_number": 1,
        "ra_units": "deg",
        "dec_units": "deg",
    }
    tc_cfg = {
        "nbins": 6,
        "min_sep": 2.0,
        "max_sep": 60.0,
        "sep_units": "arcmin",
        "var_method": "shot",
        "num_threads": 2,
    }

    rho_h = RhoStat(
        params=params,
        output=str(tmp_path),
        use_eta=False,
        treecorr_config=tc_cfg,
    )
    rho_h.build_cat_to_compute_rho(star, catalog_id="raw")
    rho_h.compute_rho_stats("raw", "rho_plain.fits", var_method="shot")
    rho_plain = rho_h.rho_stats["rho_1_p"].copy()

    w_s = star_sky_weights(
        ra_g, dec_g, gal["w"], ra_s, dec_s, nside=32, units="deg"
    )
    rho_h.build_cat_to_compute_rho(star, catalog_id="matched", star_weights=w_s)
    rho_h.compute_rho_stats(
        "matched",
        "rho_matched.fits",
        var_method="shot",
        second_catalog_id="raw",
    )
    rho_matched = rho_h.rho_stats["rho_1_p"].copy()

    tau_h = TauStat(
        catalogs=rho_h.catalogs,
        params=params,
        output=str(tmp_path),
        use_eta=False,
        treecorr_config=tc_cfg,
    )
    tau_h.build_cat_to_compute_tau(gal, cat_type="gal", catalog_id="raw")
    tau_h.compute_tau_stats("raw", "tau.fits", var_method="shot")
    tau_2 = tau_h.tau_stats["tau_2_p"]

    beta_plain = float(np.sum(tau_2 * rho_plain) / np.sum(rho_plain**2))
    beta_matched = float(np.sum(tau_2 * rho_matched) / np.sum(rho_matched**2))
    assert (
        beta_plain > 1.25
    )  # plain rho under-weights sparse half and biases beta high
    assert abs(beta_matched - beta_true) < 0.05


def _star_catalogue(rng, n, **kwargs):
    ra, dec = rng.uniform(0, 1.0, n), rng.uniform(30, 30.8, n)
    g1, g2 = rng.normal(0, 0.02, (2, n))
    return treecorr.Catalog(ra=ra, dec=dec, g1=g1, g2=g2, ra_units="deg", dec_units="deg", **kwargs)


def test_same_chip_pairs_equal_a_sum_over_chips():
    """The extra pairs, patch by patch, are those TreeCorr finds on each chip, times 1 / (k - 1)."""
    rng = np.random.default_rng(3)
    n = 400
    chip, patch = rng.integers(0, 20, n), rng.integers(0, 6, n)
    held_out = np.bincount(chip)[chip] + 2
    plain = _star_catalogue(rng, n, patch=patch)
    columns = dict(ra=plain.ra, dec=plain.dec, g1=plain.g1, g2=plain.g2, ra_units="rad", dec_units="rad")
    first = treecorr.Catalog(**columns, w=rng.uniform(0.5, 2, n), patch=patch)
    config = dict(nbins=5, min_sep=1.0, max_sep=60.0, sep_units="arcmin", bin_slop=0.0, var_method="jackknife")

    def process(corr, a, b, **kwargs):
        corr.process(a, b, **kwargs)
        return corr

    whole = process(treecorr.GGCorrelation(config), first, plain)
    got = process(SameChipPairs(config, chip, held_out), first, plain)
    expected = {k: getattr(whole, k) * whole.weight for k in ("xip", "xim", "meanr")} | {"weight": whole.weight.copy()}
    for c in range(20):
        m = chip == c
        one, other = (
            treecorr.Catalog(**{k: v[m] if k[1:] != "a_units" and k != "dec_units" else v for k, v in columns.items()}, w=w)
            for w in (first.w[m] / (held_out[m] - 1), np.ones(m.sum()))
        )
        gg = process(treecorr.GGCorrelation(config), one, other)
        for k in ("xip", "xim", "meanr"):
            expected[k] += getattr(gg, k) * gg.weight
        expected["weight"] += gg.weight
    assert np.allclose(got.weight, expected["weight"], rtol=1e-6)
    for k in ("xip", "xim", "meanr"):
        assert np.allclose(getattr(got, k) * got.weight, expected[k], rtol=1e-3, atol=1e-5 * np.abs(expected[k]).max())

    # The jackknife rebuilds the correlation from its patches.
    assert np.allclose(sum(r.weight for r in got.results.values()), got.weight, atol=0)
    assert np.all(got.varxip > 0) and not np.allclose(got.varxip, whole.varxip, atol=0)


def test_overlaps_and_same_chip_pairs_remove_beta_bias():
    """PSF errors private to a chip, few held-out stars on each, and one to four exposures: only both weights give beta."""
    rng = np.random.default_rng(11)
    size, n_exposure, k = 0.2, 4, 4  # chips of 12 arcmin, stacked up to four deep
    side = 60
    galaxies, stars, errors = [], [], []
    depth = rng.integers(1, n_exposure + 1, (side, side))
    x, y = rng.uniform(0, side, (2, 120 * side**2))
    field = rng.normal(0, 0.01, (n_exposure, side, side, 2))
    cell = lambda x, y: (x.astype(int), y.astype(int))
    n_gal = depth[cell(x, y)]
    seen = np.arange(n_exposure)[:, None] < n_gal
    e = (field[:, *cell(x, y)] * seen[..., None]).sum(0) / n_gal[:, None]
    exposure, cx, cy = np.nonzero(np.arange(n_exposure)[:, None, None] < depth)
    exposure, cx, cy = (np.repeat(v, k) for v in (exposure, cx, cy))
    sx, sy = cx + rng.uniform(size=len(cx)), cy + rng.uniform(size=len(cx))
    d = field[exposure, cx, cy]
    sky = lambda x, y: (x * size, y * size - 0.5 * side * size)
    (ra, dec), (ra_s, dec_s) = sky(x, y), sky(sx, sy)
    n_star = exposures_at_stars(ra, dec, n_gal, ra_s, dec_s)
    # Away from the borders of a chip the nearest galaxies have exactly its star's exposures.
    inside = (np.abs(sx % 1 - 0.5) < 0.3) & (np.abs(sy % 1 - 0.5) < 0.3)
    assert np.mean(np.isclose(n_star, depth[cx, cy])[inside]) > 0.95

    chip = exposure * side**2 + cx * side + cy
    config = dict(nbins=1, min_sep=1.0, max_sep=6.0, sep_units="arcmin", num_threads=2)
    catalogue = lambda ra, dec, g, w=None: treecorr.Catalog(ra=ra, dec=dec, g1=g[:, 0], g2=g[:, 1], w=w, ra_units="deg", dec_units="deg")

    def xi(corr, a, b):
        corr.process(a, b)
        return corr.xip[0]

    star = catalogue(ra_s, dec_s, d)
    tau = xi(treecorr.GGCorrelation(config), catalogue(ra, dec, e), star)
    weights = lambda n: catalogue(ra_s, dec_s, d, star_sky_weights(ra, dec, None, ra_s, dec_s, nside=16, exposures=n))
    sky_only = tau / xi(treecorr.GGCorrelation(config), weights(None), star)
    overlaps = tau / xi(treecorr.GGCorrelation(config), weights(n_star), star)
    chips = tau / xi(SameChipPairs(config, chip), weights(None), star)
    both = tau / xi(SameChipPairs(config, chip), weights(n_star), star)
    assert sky_only > 1.3 and overlaps > 1.1 and chips > 1.05
    assert both == pytest.approx(1.0, abs=0.03)


def test_same_chip_factor_counts_stars_or_weights():
    chip = np.repeat([4, 9, 2], [5, 2, 1])
    w = np.random.default_rng(0).uniform(0.2, 3, len(chip))
    k = np.repeat([5.0, 2.0, 1.0], [5, 2, 1])
    expected = np.where(k > 1, k / np.maximum(k - 1, 1), 1)
    for legs in ((w, np.ones(len(w))), (np.ones(len(w)), w)):
        assert np.allclose(same_chip_factor(chip, *legs), expected)
    assert np.allclose(same_chip_factor(chip, w, w, held_out=k), expected)
    with pytest.raises(ValueError, match="same stars"):
        same_chip_factor(chip, w, w, held_out=k[1:])
    v = w[:5]
    pairs = np.outer(v, v)[~np.eye(5, dtype=bool)].sum()
    assert np.allclose(same_chip_factor(chip, w, w)[:5], v.sum() ** 2 / pairs)


def test_chip_weights_on_both_stars_give_rho_at_the_galaxies():
    """Few stars of very unequal weight on chips with unequal galaxies: rho as the galaxies have it."""
    rng = np.random.default_rng(5)
    size, side = 0.2, 70  # chips of 12 arcmin in one exposure
    richness = rng.integers(1, 4, (side, side))
    error = rng.normal(0, 0.01, (side, side, 2)) / np.sqrt(richness)[..., None]

    def catalogue(cx, cy, w=None):
        x, y = cx + rng.uniform(size=len(cx)), cy + rng.uniform(size=len(cx))
        g = error[cx, cy]
        return treecorr.Catalog(
            ra=x * size,
            dec=(y - 0.5 * side) * size,
            g1=g[:, 0],
            g2=g[:, 1],
            w=w,
            ra_units="deg",
            dec_units="deg",
        )

    def spread(number):
        cx, cy = np.indices((side, side)).reshape(2, -1)
        return np.repeat(cx, number.ravel()), np.repeat(cy, number.ravel())

    config = dict(
        nbins=1, min_sep=1.0, max_sep=6.0, sep_units="arcmin", num_threads=2
    )

    def xi(corr, a, b):
        corr.process(a, b)
        return corr.xip[0]

    # A fixed number of galaxies on each chip would lack pairs as the stars do.
    galaxies = catalogue(*spread(rng.poisson(30 * richness)))
    truth = xi(treecorr.GGCorrelation(config), galaxies, galaxies)
    cx, cy = spread(rng.integers(4, 16, (side, side)))
    chip = cx * side + cy
    each = rng.lognormal(0, 1.2, len(chip))
    stars = catalogue(cx, cy, chip_weights(chip, richness[cx, cy], each))
    alone = xi(treecorr.GGCorrelation(config), stars, stars)
    made_up = xi(SameChipPairs(config, chip), stars, stars)
    assert alone / truth < 0.92
    assert made_up / truth == pytest.approx(1.0, abs=0.05)
