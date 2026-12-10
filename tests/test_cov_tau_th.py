"""Known-answer tests of the semi-analytic rho/tau covariance."""

from unittest.mock import patch

import numpy as np
import pytest
import treecorr

from shear_psf_leakage.rho_tau_cov import CovTauTh, residual_cov

CONFIG = {
    "nbins": 5,
    "min_sep": 1.0,
    "max_sep": 60.0,
    "sep_units": "arcmin",
    "num_threads": 2,
}
THETA = np.array([0.03, 1.4, -0.8])
SIDE = 40.0  # deg
AREA = SIDE * np.degrees(2 * np.sin(np.radians(0.5 * SIDE))) * 3600  # arcmin^2


def _points(rng, n, contrast=0.0):
    """Points of a 40 x 40 deg^2 field whose density differs by ``contrast`` between its halves."""
    ra = rng.uniform(0.0, 0.5 * SIDE, n) + 0.5 * SIDE * (
        rng.uniform(size=n) < 0.5 * (1 + contrast)
    )
    top = np.sin(np.radians(0.5 * SIDE))
    return ra, np.degrees(np.arcsin(rng.uniform(-top, top, n)))


def _catalogues(n_gal=10_000, n_star=10_000, star_mean=1.0, contrast=0.0, seed=42):
    rng = np.random.default_rng(seed)
    ra, dec = _points(rng, n_gal)
    e1, e2 = rng.normal(0.0, 0.28, (2, n_gal))
    gal = {"RA": ra, "Dec": dec, "e1": e1, "e2": e2, "w": rng.uniform(0.5, 1.5, n_gal)}
    ra, dec = _points(rng, n_star, contrast)
    p = rng.normal(0.0, 0.02, (2, n_star)) + star_mean * np.array([[0.015], [-0.01]])
    # de and p are correlated.
    de = (
        0.25 * p
        + rng.normal(0.0, 0.005, (2, n_star))
        + star_mean * np.array([[0.002], [-0.002]])
    )
    star = {"RA": ra, "Dec": dec, "HSM_T_PSF": np.full(n_star, 0.4)}
    star["HSM_T_STAR"] = 0.4 * (1.0 + rng.normal(0.005, 0.02, n_star))
    for i in (0, 1):
        star[f"HSM_G{i + 1}_PSF"], star[f"HSM_G{i + 1}_STAR"] = p[i], p[i] + de[i]
    return gal, star


def _cov(star_xi=None, cats=None, **kwargs):
    """CovTauTh with a power-law shear correlation.

    ``star_xi(r)`` replaces the measured correlation of every pair of star fields by
    ``xi_plus = sigma_ab star_xi(r)``, with ``sigma_ab`` their covariance, and ``xi_minus = 0``.
    """
    r = np.geomspace(0.05, 1500.0, 50)
    kwargs = {
        "xi_plus": (r, 1e-4 * r**-0.8),
        "xi_minus": (r, 3e-5 * r**-0.6),
        "nside": 32,
        **kwargs,
    }

    def given(self, a, b=None):
        sigma = self._zero_lag(a, b or a)
        return (lambda r: sigma * star_xi(r)), np.zeros_like

    with patch.object(CovTauTh, "_measure", given if star_xi else CovTauTh._measure):
        return CovTauTh(*(cats or _catalogues()), 1, CONFIG, **kwargs)


def _element(cov, est1, est2):
    return cov.elementary_cov[cov.estimators.index(est1), cov.estimators.index(est2)]


def test_blind_safe_default():
    """Galaxies are correlated with galaxies only on request."""
    cats = _catalogues(2000, 2000)
    with pytest.raises(ValueError, match="blinded catalogues"):
        CovTauTh(*cats, 1, CONFIG)
    measured = []

    def spy(self, *args):
        measured.append(args)
        return (np.ones(2), np.zeros(2)), (np.ones(2), np.zeros(2))

    with patch.object(CovTauTh, "_measure", spy):
        cov = _cov(cats=cats)
        assert not any(cov.cats["g"] in args for args in measured)
        cov = CovTauTh(*cats, 1, CONFIG, use_data_xi_pm=True, nside=32)
        assert any(args == (cov.cats["g"],) for args in measured)


def test_shot_noise():
    """On the diagonal: TreeCorr's shot noise for tau, and sigma_ac sigma_bd + sigma_ad sigma_bc per pair for rho."""
    cov = _cov(
        np.zeros_like, xi_plus=np.zeros_like, xi_minus=np.zeros_like, center_stars=True
    )
    gs, ss = treecorr.GGCorrelation(CONFIG), treecorr.GGCorrelation(CONFIG)
    gs.process(cov.cats["g"], cov.cats["2"])
    ss.process(cov.cats["0"])
    assert np.allclose(
        _element(cov, ("gal", "g", "2"), ("gal", "g", "2")),
        np.diag(gs.varxip),
        rtol=1e-3,
        atol=0,
    )
    assert np.allclose(
        _element(cov, ("star", "0", "0"), ("star", "0", "0")),
        np.diag(ss.varxip),
        rtol=1e-3,
        atol=0,
    )
    s = cov._sigma
    expected = (s["0", "2"] * s["2", "5"] + s["0", "5"] * s["2", "2"]) / ss.weight
    assert np.allclose(
        _element(cov, ("star", "0", "2"), ("star", "2", "5")),
        np.diag(expected),
        atol=0,
    )


def test_cosmic_variance_of_a_gaussian_correlation_function():
    """For xi_+ = s exp(-r^2 / 2 c^2) and xi_- = 0, Var(rho_0) at theta << c is pi c^2 s^2 / A."""
    c = 100.0
    cov = _cov(lambda r: np.exp(-(r**2) / (2 * c**2)), center_stars=True)
    cov._overlap = {k: ([0.0], [1 / AREA]) for k in cov._overlap}
    rho_0, sigma = ("star", "0", "0"), cov._sigma["0", "0"]
    mixed = 4 * sigma**2 * cov._shared["star", "star", "star"]
    cosmic = _element(cov, rho_0, rho_0)[0, 1] - mixed
    assert cosmic == pytest.approx(np.pi * c**2 * sigma**2 / AREA, rel=0.01)


def test_mixed_term_averages_over_the_bins():
    """Mean correlation of two stars drawn in the annuli of two bins, against random draws."""
    c = 4.0
    cov = _cov(lambda r: np.exp(-(r**2) / (2 * c**2)))
    cov._clustering = ([0.0], [1.0])
    mixed = cov._angular[1]["0", "0"] / cov._sigma["0", "0"]
    rng = np.random.default_rng(1)

    def annulus(i, n=4000):
        r2 = rng.uniform(cov._edges[i] ** 2, cov._edges[i + 1] ** 2, n)
        return np.sqrt(r2) * np.exp(2j * np.pi * rng.uniform(size=n))

    for i, j, tolerance in ((4, 4, 0.03), (3, 3, 0.03), (4, 3, 0.1)):
        d = np.abs(annulus(i)[:, None] - annulus(j))
        assert mixed[i, j] == pytest.approx(
            np.mean(np.exp(-(d**2) / (2 * c**2))), rel=tolerance
        )


def test_repeated_stars_add_no_information():
    """Every star seen in two exposures with the same shape: the covariance of the stars seen once."""
    gal, star = _catalogues()
    once = _cov(cats=(gal, star))
    twice = _cov(cats=(gal, {k: np.tile(v, 2) for k, v in star.items()}))
    for theta in (None, THETA):
        v, v2 = once.build_cov(theta), twice.build_cov(theta)
        assert np.allclose(np.diag(v2) / np.diag(v), 1, atol=0.02)
    v, v2 = once.build_joint_cov(THETA), twice.build_joint_cov(THETA)
    assert np.allclose(np.diag(v2) / np.diag(v), 1, atol=0.02)


def test_shape_noise_of_clustered_stars():
    """Cov(tau) of galaxies without shear, against the sum over the stars around every galaxy."""
    gal, star = _catalogues(n_gal=3000, n_star=30_000, star_mean=0.0)
    rng = np.random.default_rng(5)
    shift = rng.normal(0.0, 2.0 / 60, (2, 2, 30_000))  # pairs of stars a few arcmin apart
    star = {k: np.tile(v, 2) for k, v in star.items()}
    star["RA"] += shift[:, 0].ravel()
    star["Dec"] += shift[:, 1].ravel()
    cov = _cov(cats=(gal, star), xi_plus=np.zeros_like, xi_minus=np.zeros_like)
    g, p = cov.cats["g"], cov.cats["0"]
    sums = np.zeros((3000, 5), complex)
    for i in range(3000):
        # Flat sky: the field is small enough around the equator.
        dx = (p.ra - g.ra[i]) * np.cos(g.dec[i])
        b = np.digitize(np.rad2deg(np.hypot(dx, p.dec - g.dec[i])) * 60, cov._edges) - 1
        ok = (b >= 0) & (b < 5)
        for part, unit in ((p.g1, 1), (p.g2, 1j)):
            sums[i] += unit * np.bincount(b[ok], part[ok], 5)
        sums[i] += np.bincount(b[ok], minlength=5) * (cov._mean["0"] @ [1, 1j])
    pairs = treecorr.NNCorrelation(CONFIG)
    pairs.process(g, p)
    exact = np.einsum("g,gi,gj->ij", g.w**2, sums, sums.conj()).real
    exact *= cov._sigma["g", "g"] / np.outer(pairs.weight, pairs.weight)
    ratio = np.diag(cov.build_cov())[:5] / np.diag(exact)
    assert np.allclose(ratio, 1, atol=0.1), ratio


def test_pair_densities():
    """Windows of a field whose star density differs by a factor 3 between its halves."""
    cov = _cov(np.zeros_like, cats=_catalogues(400_000, 300_000, contrast=0.5))
    n, f = (
        np.array([0.5, 1.5]),
        np.mean,
    )  # relative star density; the galaxies are uniform
    at_zero = {k: v[1][0] * AREA for k, v in cov._overlap.items()}
    assert at_zero["gal", "gal"] == pytest.approx(f(n**2), rel=0.05)
    assert at_zero["star", "star"] == pytest.approx(f(n**4) / f(n**2) ** 2, rel=0.05)
    assert at_zero["gal", "star"] == pytest.approx(f(n**3) / f(n**2), rel=0.05)
    shared = {k: v * 300_000 for k, v in cov._shared.items() if k[0] == "star"}
    assert shared["star", "star", "star"] == pytest.approx(
        f(n**3) / f(n**2) ** 2, rel=0.05
    )
    assert shared["star", "gal", "gal"] == pytest.approx(1, rel=0.05)


@pytest.mark.parametrize("contrast, fraction", [(0.0, 0.0), (0.5, 0.055)])
def test_psf_cosmic_variance_cancels_only_for_equal_pair_densities(contrast, fraction):
    """Template covariance relative to Var(rho_0) for a PSF field coherent over a few degrees.

    With relative star densities n of the halves and uniform galaxies, the fraction is
    int (W_tau - W_rho)^2 / int W_rho^2, with W_tau = n / <n> and W_rho = n^2 / <n^2>.
    """
    cov = _cov(
        lambda r: np.exp(-(r**2) / (2 * 300.0**2)),
        cats=_catalogues(400_000, 300_000, contrast=contrast),
    )
    _, w = cov.residual_cov_terms()
    rho_0 = ("star", "0", "0")
    assert w[0, 0, 2, 3] / _element(cov, rho_0, rho_0)[2, 3] == pytest.approx(
        fraction, abs=0.01
    )


def test_contractions():
    """V(theta) is the covariance of tau - rho @ theta under the joint covariance."""
    cov = _cov()
    n, nf = len(cov.bins), len(cov.fields)
    joint = cov.build_joint_cov(THETA)
    assert np.allclose(joint, joint.T, rtol=1e-12, atol=0)
    assert np.allclose(
        joint[6 * n :, 6 * n :], cov.build_cov(THETA), rtol=1e-12, atol=0
    )
    residual = np.zeros((nf * n, 9 * n))
    for i, c in enumerate(cov.fields):
        residual[i * n : (i + 1) * n, (6 + i) * n : (7 + i) * n] = np.eye(n)
        for t, b in zip(THETA, cov.fields):
            k = cov.rho_stats_order.index(tuple(sorted((b, c))))
            residual[i * n : (i + 1) * n, k * n : (k + 1) * n] = -t * np.eye(n)
    v = residual_cov(THETA, *cov.residual_cov_terms())
    scale = np.sqrt(np.outer(np.diag(v), np.diag(v)))
    assert np.max(np.abs(residual @ joint @ residual.T - v) / scale) < 1e-10
    assert np.linalg.eigvalsh(v / scale).min() > 0


def test_templates_at_the_galaxies_add_no_covariance():
    _, w = _cov().residual_cov_terms(galaxy_templates=("0",))
    assert np.all(w[0] == 0) and np.all(w[:, 0] == 0)
    assert np.any(w[1, 1] != 0)


def test_constant_star_fields_do_not_fluctuate():
    """A mean adds to the covariance only through the fluctuations of the field it multiplies."""
    cov = _cov(np.zeros_like)
    cov._sigma = {pair: s * (pair == ("g", "g")) for pair, s in cov._sigma.items()}
    rho_0 = ("star", "0", "0")
    assert cov._floor["0", "0"] > 1e-4
    assert np.all(_element(cov, rho_0, rho_0) == 0)
    assert np.all(np.diag(_element(cov, ("gal", "g", "0"), ("gal", "g", "0"))) > 0)


def test_without_eta():
    cov = _cov(use_eta=False)
    n = len(cov.bins)
    assert cov.build_cov().shape == (2 * n, 2 * n)
    assert cov.build_joint_cov(THETA[:2]).shape == (5 * n, 5 * n)
