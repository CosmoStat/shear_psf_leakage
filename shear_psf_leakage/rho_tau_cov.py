"""
Semi-analytical Gaussian covariance of the rho and tau statistics used to
propagate PSF systematics into weak-lensing two-point correlations, and the
covariance of the residual ``tau - rho @ theta`` of the PSF-leakage fit.

Fields are labelled:
- ``"g"``: galaxy shape (shear and shape noise)
- ``"0"``: PSF model ellipticity ``p`` (``tau_0 = <e_gal, p>``)
- ``"2"``: PSF ellipticity residual ``de = e_star - p`` (``tau_2 = <e_gal, de>``)
- ``"5"``: PSF size-residual spin-2 field ``q = e_star * (T_star - T_PSF) / T_star``
  (``tau_5 = <e_gal, q>``)

The galaxies follow the leakage model ``e_gal = g + sum_b theta_b f_b``, with
``theta = (alpha, beta, eta)``. Every statistic is then a sum of *elementary
estimators* ``(where, a, b)``, the mean product of field ``a``, read at the
galaxies (``where = "gal"``) or at the stars (``"star"``), and star field ``b``:

    rho_ab  = ("star", a, b)
    tau_c   = ("gal", "g", c) + sum_b theta_b ("gal", b, c)
    tau_c - sum_b theta_b rho_bc
            = ("gal", "g", c) + sum_b theta_b [("gal", b, c) - ("star", b, c)]

``CovTauTh`` computes the covariance of the elementary estimators once and
contracts it into each of these. The two estimators of a template average the same
field products over the sky with different weights, the density of galaxy-star pairs
and of star-star pairs: the PSF's cosmic variance cancels in the residual only as far
as those densities agree.

Author: Sacha Guerrini
"""

import os
import warnings
from functools import cached_property

import healpy as hp
import numpy as np
import scipy.integrate as integrate
import scipy.optimize as optimize
import treecorr
from astropy.io import fits
from scipy.spatial import cKDTree

STAR_FIELDS = ("0", "2", "5")
RHO_STATS = (("0", "0"), ("2", "2"), ("0", "2"), ("5", "5"), ("2", "5"), ("0", "5"))

# Correlation functions are measured over [R_MIN, R_MAX + largest bin] and the cosmic
# variance integrated to R_MAX [arcmin]. Stars closer than R_MIN are measurements of the same
# star in several exposures.
R_MIN, R_MAX = 8e-2, 1e3


def exposures_at_stars(ra_gal, dec_gal, n_exposure, ra_star, dec_star, neighbours=5):
    """Number of exposures at each star, from ``n_exposure`` of the nearest galaxies.

    The harmonic mean over ``neighbours`` galaxies, since stars are divided by it.
    Coordinates in degrees."""
    xyz = lambda ra, dec: hp.ang2vec(np.asarray(ra), np.asarray(dec), lonlat=True)
    nearest = cKDTree(xyz(ra_gal, dec_gal)).query(xyz(ra_star, dec_star), neighbours)[1]
    return 1.0 / np.mean(1.0 / np.asarray(n_exposure)[nearest], axis=1)


def star_sky_weights(
    ra_gal, dec_gal, w_gal, ra_star, dec_star, nside=128, units="deg", exposures=None
):
    """Per-star weights ``n_gal / n_star`` on a HEALPix grid, matching galaxy sky density.

    Weighting one star of every rho pair by these weights aligns rho's sky pair density
    (``n_gal * n_star``) with tau's, removing the star-density bias on PSF-leakage
    parameters and cancelling PSF cosmic variance from the fit residual. Weighting both
    stars aligns ``M_cen`` with ``n_gal^2`` for cosmic-shear ``xi_sys``.

    Parameters
    ----------
    ra_gal, dec_gal : array-like
        Galaxy coordinates.
    w_gal : array-like or None
        Galaxy weights (uniform if ``None``).
    ra_star, dec_star : array-like
        Star coordinates.
    nside : int
        HEALPix resolution of the density ratio map.
    units : {"deg", "rad"}
        Coordinate units of ``ra_*`` and ``dec_*``.
    exposures : array-like or None
        Number of exposures at each star (`exposures_at_stars`). A star catalogue lists a
        star once for each exposure and a galaxy catalogue lists a galaxy once, so star
        pairs come too often from places with many exposures, where two stars are less
        likely to share one. With this, each star first counts ``1 / exposures``; the
        pattern of overlaps is finer than ``nside`` resolves.

    Returns
    -------
    numpy.ndarray
        Non-negative per-star weights normalised to unit mean (zero in pixels with no
        galaxies).
    """
    if units == "deg":
        to_pix = lambda ra, dec: hp.ang2pix(nside, ra, dec, lonlat=True)
    elif units == "rad":
        to_pix = lambda ra, dec: hp.ang2pix(nside, 0.5 * np.pi - np.asarray(dec), ra)
    else:
        raise ValueError(f"units must be 'deg' or 'rad', got {units!r}")
    npix = hp.nside2npix(nside)
    pg = to_pix(ra_gal, dec_gal)
    ps = to_pix(ra_star, dec_star)
    n_gal = np.bincount(
        pg,
        weights=None if w_gal is None else np.asarray(w_gal, dtype=float),
        minlength=npix,
    ).astype(float)
    each = np.ones(len(ps)) if exposures is None else 1.0 / np.asarray(exposures)
    n_star = np.bincount(ps, weights=each, minlength=npix)
    ratio = np.zeros(npix, dtype=float)
    ok = n_star > 0
    ratio[ok] = n_gal[ok] / n_star[ok]
    w_s = ratio[ps] * each
    mean_w = float(np.mean(w_s))
    return w_s / mean_w if mean_w > 0 else w_s


def chip_weights(chip, galaxies, each=None):
    """Per-star weights with which every chip counts by its galaxies.

    A star's weight is its share of its chip's stars, times the galaxy weight on the chip.
    It replaces `star_sky_weights` where that galaxy weight is known, follows star density
    and exposure overlaps down to single chips, and lets precise stars count more. Pass
    ``chip`` to ``RhoStat.compute_rho_stats`` too: the pairs a chip lacks matter more
    when few stars hold its weight.

    Parameters
    ----------
    chip : array-like of int
        Chip and exposure of each star, as one number.
    galaxies : array-like
        Galaxy weight on each star's chip, every galaxy's weight shared between its
        exposures.
    each : array-like, optional
        Weight of each star among those of its chip, such as its inverse variance.

    Returns
    -------
    numpy.ndarray
        Per-star weights normalised to unit mean.
    """
    chip = np.unique(chip, return_inverse=True)[1].ravel()
    each = np.ones(len(chip)) if each is None else np.asarray(each, dtype=float)
    whole = np.bincount(chip, each)[chip]
    share = np.divide(each, whole, out=np.zeros_like(each), where=whole > 0)
    w = share * np.asarray(galaxies)
    return w / w.mean()


class CovTauTh:
    """Semi-analytical Gaussian covariance of the rho and tau statistics.

    It describes tau of galaxies whose mean ellipticity is left in. Subtracting the mean
    takes a constant out of tau that fluctuates with the shear and the shape noise; a fit
    of mean-subtracted galaxies needs a free constant per component.

    Parameters
    ----------
    path_gal, path_psf : str, os.PathLike or table
        Galaxy and PSF star catalogues, as paths or already-loaded tables.
    hdu_psf : int
        HDU of the PSF catalogue; unused when ``path_psf`` is a table.
    treecorr_config : dict
        TreeCorr binning (``nbins``, ``min_sep``, ``max_sep``, with ``sep_units``
        "arcmin"), coordinate units and ``num_threads``.
    params : dict, optional
        Column-name mapping (default ``PARAMS``).
    use_eta : bool
        Include the size-residual field ``"5"``.
    mask_gal, mask_star : numpy.ndarray of bool, optional
        Rows of the catalogues to use.
    xi_plus, xi_minus : callable or (theta_arcmin, xi), optional
        Shear correlation functions, e.g. fiducial theory. Galaxies are never
        correlated with galaxies unless ``use_data_xi_pm=True``, so that a blinded
        catalogue stays blind.
    use_data_xi_pm : bool
        Measure ``xi_plus`` and ``xi_minus`` from the galaxy catalogue (unblinded or
        mock data only).
    center_stars : bool
        The statistics are measured with mean-subtracted star fields (``TauStat`` does
        not subtract the means).
    nside : int
        HEALPix resolution of the star and galaxy density maps. Pixels must be small
        compared with the survey and hold many stars and galaxies.
    match_rho_sky : bool
        One star of every rho pair is weighted by ``n_gal / n_star`` at ``nside`` so that
        rho samples the sky with the same ``n_gal * n_star`` pair density as tau.
    """

    PARAMS = {
        "e1_col": "e1",
        "e2_col": "e2",
        "w_col": "w",
        "ra_col": "RA",
        "dec_col": "Dec",
        "ra_PSF_col": "RA",
        "dec_PSF_col": "Dec",
        "e1_PSF_col": "HSM_G1_PSF",
        "e2_PSF_col": "HSM_G2_PSF",
        "e1_star_col": "HSM_G1_STAR",
        "e2_star_col": "HSM_G2_STAR",
        "PSF_size": "HSM_T_PSF",
        "star_size": "HSM_T_STAR",
        "R11": None,
        "R22": None,
    }

    def __init__(
        self,
        path_gal,
        path_psf,
        hdu_psf,
        treecorr_config,
        params=None,
        use_eta=True,
        *,
        mask_gal=None,
        mask_star=None,
        xi_plus=None,
        xi_minus=None,
        use_data_xi_pm=False,
        center_stars=False,
        nside=128,
        match_rho_sky=False,
    ):
        if (xi_plus is None or xi_minus is None) and not use_data_xi_pm:
            raise ValueError(
                "CovTauTh refuses to measure galaxy-galaxy xi_pm from the data by default "
                "to protect blinded catalogues. Supply precomputed/theory xi_plus and "
                "xi_minus, or pass use_data_xi_pm=True explicitly for unblinded/mock catalogues."
            )
        self.treecorr_config = treecorr_config
        self.center_stars = center_stars
        self.nside = nside
        self.match_rho_sky = match_rho_sky
        self._params = self.PARAMS if params is None else params
        self.fields = STAR_FIELDS if use_eta else STAR_FIELDS[:2]
        self.rho_stats_order = RHO_STATS if use_eta else RHO_STATS[:3]

        if isinstance(path_gal, (str, os.PathLike)):
            path_gal = fits.getdata(path_gal)
        if isinstance(path_psf, (str, os.PathLike)):
            path_psf = fits.getdata(path_psf, hdu_psf)
        self.cats = self.create_treecorr_catalogs(
            path_gal if mask_gal is None else path_gal[mask_gal],
            path_psf if mask_star is None else path_psf[mask_star],
        )
        gal, star = self.cats["g"], self.cats["0"]
        self._binning = {
            k: treecorr_config[k] for k in ("nbins", "min_sep", "max_sep", "sep_units")
        }
        self._threads = {"num_threads": treecorr_config.get("num_threads")}
        gg = treecorr.GGCorrelation(**self._binning)
        self.bins, self._edges = gg.rnom, np.append(gg.left_edges, gg.right_edges[-1])

        # Correlation functions and zero-lag covariance per component of the mean-subtracted
        # fields, and the product of the means, for every pair of fields that correlate.
        self._xi = {
            ("g", "g"): self._measure(gal) if xi_plus is None else (xi_plus, xi_minus)
        }
        self._sigma = {("g", "g"): self._zero_lag(gal, gal)}
        self._floor = {("g", "g"): 0.0}
        xyz = np.column_stack([star.x, star.y, star.z])
        repeats = cKDTree(xyz).query_pairs(
            np.deg2rad(R_MIN / 60), output_type="ndarray"
        )
        if match_rho_sky:
            w_s = star_sky_weights(
                gal.ra, gal.dec, gal.w, star.ra, star.dec, nside=nside, units="rad"
            )
            self.star_weights = w_s
            cats_w = {
                f: treecorr.Catalog(
                    ra=self.cats[f].ra,
                    dec=self.cats[f].dec,
                    g1=self.cats[f].g1,
                    g2=self.cats[f].g2,
                    w=w_s,
                    ra_units="rad",
                    dec_units="rad",
                )
                for f in self.fields
            }
            star_w = cats_w["0"]
            rep_w = (
                float(np.sum(w_s[repeats[:, 0]]) + np.sum(w_s[repeats[:, 1]]))
                if len(repeats)
                else 0.0
            )
            multiplicity = 1.0 + rep_w / float(np.sum(w_s))
        else:
            w_s = None
            self.star_weights = None
            cats_w = None
            star_w = None
            # Entries at the position of an entry, itself included, averaged over the entries.
            multiplicity = 1 + 2 * len(repeats) / star.ntot

        for a, b in self.rho_stats_order:
            if match_rho_sky:
                pair = (cats_w[a], self.cats[b])
            else:
                pair = (self.cats[a],) if a == b else (self.cats[a], self.cats[b])
            xi = self._measure(*pair)
            sigma = self._zero_lag(self.cats[a], self.cats[b], repeats, weights=w_s)
            for key in ((a, b), (b, a)):
                self._xi[key], self._sigma[key] = xi, sigma
                self._floor[key] = float(self._mean[a] @ self._mean[b])

        self._set_densities(gal, star, multiplicity, star_w=star_w, w_s=w_s)

        # Shot noise for unit variance per component of the fields, from the pair weights of
        # the estimators' own correlations.
        gs = treecorr.GGCorrelation(**self._binning, **self._threads)
        gs.process(gal, star)
        gal_shot = 2.0 * np.sum(gal.w**2) / np.sum(gal.w) / gs.weight * multiplicity
        if match_rho_sky:
            star_w2 = treecorr.Catalog(
                ra=star.ra,
                dec=star.dec,
                g1=star.g1,
                g2=star.g2,
                w=w_s**2,
                ra_units="rad",
                dec_units="rad",
            )
            ss = treecorr.GGCorrelation(**self._binning, **self._threads)
            ss.process(star_w, star)
            ss_w2 = treecorr.GGCorrelation(**self._binning, **self._threads)
            ss_w2.process(star_w2, star)
            ss_ww = treecorr.GGCorrelation(**self._binning, **self._threads)
            ss_ww.process(star_w)
            # Cross-correlations count ordered pairs (i, j) and (j, i), so ss.weight is
            # sum_{i!=j} w_i, ss_w2.weight is sum_{i!=j} w_i^2, and auto ss_ww.weight is
            # 0.5 * sum_{i!=j} w_i w_j.
            star_shot = (
                2.0 * multiplicity**2 * ss_w2.weight / ss.weight**2,
                4.0 * multiplicity**2 * ss_ww.weight / ss.weight**2,
            )
        else:
            ss = treecorr.GGCorrelation(**self._binning, **self._threads)
            ss.process(star)
            star_shot = (multiplicity**2 / ss.weight,) * 2
        self._shot = {"gal": (gal_shot, gal_shot), "star": star_shot}

    # ------------------------------------------------------------------
    # Catalogues and measured inputs
    # ------------------------------------------------------------------
    def create_treecorr_catalogs(self, cat_gal, cat_psf):
        """TreeCorr catalogues of the mean-subtracted galaxies and star fields."""
        col = self._params
        units = {
            k: self.treecorr_config.get(k, "deg") for k in ("ra_units", "dec_units")
        }
        w = cat_gal[col["w_col"]]

        def calibrated(e, response):
            shape = cat_gal[col[e]] - np.average(cat_gal[col[e]], weights=w)
            response = col.get(response)
            if isinstance(response, str):
                response = np.average(cat_gal[response], weights=w)
            return shape if response is None else shape / response

        cats = {
            "g": treecorr.Catalog(
                ra=cat_gal[col["ra_col"]],
                dec=cat_gal[col["dec_col"]],
                w=w,
                g1=calibrated("e1_col", "R11"),
                g2=calibrated("e2_col", "R22"),
                **units,
            )
        }
        read = lambda name: np.asarray(cat_psf[col[name]], dtype=float)
        model = np.array([read("e1_PSF_col"), read("e2_PSF_col")])
        star = np.array([read("e1_star_col"), read("e2_star_col")])
        values = {"0": model, "2": star - model}
        if "5" in self.fields:
            values["5"] = star * (1.0 - read("PSF_size") / read("star_size"))
        self._mean = {
            f: v.mean(axis=1) * (not self.center_stars) for f, v in values.items()
        }
        for f, v in values.items():
            g1, g2 = v - v.mean(axis=1, keepdims=True)
            cats[f] = treecorr.Catalog(
                ra=cat_psf[col["ra_PSF_col"]],
                dec=cat_psf[col["dec_PSF_col"]],
                g1=g1,
                g2=g2,
                **units,
            )
        return cats

    @staticmethod
    def _zero_lag(a, b, repeats=None, weights=None):
        """Covariance per component ``<a1 b1 + a2 b2> / 2`` of two fields on the same points.

        A point enters the covariance of a weighted mean with its squared weight (or with
        ``weights`` when averaging over galaxy-weighted sky density). ``repeats``, shape
        ``(npair, 2)``, are points at the same position (one star seen in several
        exposures): everything correlated with one is correlated with the other, so the
        average runs over their products too.
        """
        w = a.w**2 if weights is None else np.asarray(weights, dtype=float)
        total, norm = np.sum(w * (a.g1 * b.g1 + a.g2 * b.g2)), np.sum(w)
        if repeats is not None and len(repeats):
            for i, j in (repeats.T, repeats.T[::-1]):
                if weights is None:
                    total += np.sum(a.g1[i] * b.g1[j] + a.g2[i] * b.g2[j])
                else:
                    total += np.sum(w[i] * (a.g1[i] * b.g1[j] + a.g2[i] * b.g2[j]))
            norm += 2 * len(repeats) if weights is None else float(
                np.sum(w[repeats[:, 0]]) + np.sum(w[repeats[:, 1]])
            )
        return float(0.5 * total / norm)

    def _measure(self, *cats):
        """``((r, xi_plus), (r, xi_minus))`` over the range the covariance integrals need."""
        r_max = R_MAX + self.bins[-1]
        gg = treecorr.GGCorrelation(
            nbins=32, min_sep=R_MIN, max_sep=r_max, sep_units="arcmin", **self._threads
        )
        gg.process(*cats)
        return (gg.meanr, gg.xip), (gg.meanr, gg.xim)

    def _set_densities(self, gal, star, multiplicity, star_w=None, w_s=None):
        """Densities of galaxy-star and star-star pairs on the sky, and their moments.

        An estimator averages a field product over the sky with the weight
        ``W(x) = n_first(x) n_star(x)``, normalised to unit integral.

        ``_overlap[k, l]``: ``(r, int d^2x W_k(x) W_l(x + r))`` [arcmin^-2], the inverse
        of the area over which two estimators average a field product ``r`` apart. It is
        ``1 / A`` for uniform densities on a survey much larger than ``r``.

        ``_shared[where, k, l]``: the same integral for pairs that have a point in
        common, a galaxy or a star, which carries its own noise. It is one over the
        number of galaxies (or distinct stars) for uniform densities.

        ``_clustering``: ``(r, 1 + w)``, the excess of star pairs at separations below a
        pixel [arcmin], relative to that of galaxy-star pairs, which holes in the survey
        smaller than a pixel raise as much.
        """
        npix = hp.nside2npix(self.nside)
        pix = {
            k: hp.ang2pix(self.nside, 0.5 * np.pi - c.dec, c.ra)
            for k, c in (("g", gal), ("s", star))
        }

        def count(k, w=None):
            return np.bincount(pix[k], weights=w, minlength=npix).astype(float)

        n_star, first = count("s"), {"gal": count("g", gal.w)}
        first["star"] = n_star if w_s is None else count("s", w_s)
        weight = {k: n * n_star / np.sum(n * n_star) for k, n in first.items()}

        ra, dec = hp.pix2ang(self.nside, np.arange(npix), lonlat=True)
        pixels = {
            k: treecorr.Catalog(
                ra=ra[w > 0],
                dec=dec[w > 0],
                w=w[w > 0],
                ra_units="deg",
                dec_units="deg",
            )
            for k, w in weight.items()
        }
        pixel = hp.nside2resol(self.nside, arcmin=True)
        self._overlap, self._shared = {}, {}
        for k1, k2 in (("gal", "gal"), ("star", "star"), ("gal", "star")):
            nn = treecorr.NNCorrelation(
                nbins=16,
                min_sep=4 * pixel,
                max_sep=R_MAX,
                sep_units="arcmin",
                **self._threads,
            )
            nn.process(pixels[k1], pixels[k2])
            edges = np.deg2rad(np.append(nn.left_edges, nn.right_edges[-1]) / 60)
            solid_angle = 2 * np.pi * -np.diff(np.cos(edges)) * (180 * 60 / np.pi) ** 2
            # At zero separation, the sum over pixels; pairs of pixels from 4 pixels apart.
            zero_lag = np.sum(weight[k1] * weight[k2]) / pixel**2
            self._overlap[k1, k2] = (
                np.append(0, nn.rnom),
                np.append(zero_lag, nn.weight / solid_angle),
            )
            norm = np.sum(first[k1] * n_star) * np.sum(first[k2] * n_star)
            self._shared["star", k1, k2] = (
                multiplicity * np.sum(n_star * first[k1] * first[k2]) / norm
            )
        self._shared["gal", "gal", "gal"] = np.sum(count("g", gal.w**2) * n_star**2) / (
            np.sum(first["gal"] * n_star) ** 2
        )

        # Pairs over those of the density maps, whose pixels hide how stars cluster.
        excess = {}
        for k, cat in (("star", star if star_w is None else star_w), ("gal", gal)):
            nn = treecorr.NNCorrelation(
                nbins=16,
                min_sep=R_MIN,
                max_sep=pixel,
                sep_units="arcmin",
                **self._threads,
            )
            nn.process(cat, star)
            excess[k] = nn.weight / np.sum(first[k] * n_star)
        ratio = np.ones_like(nn.rnom)
        np.divide(excess["star"], excess["gal"], out=ratio, where=excess["gal"] > 0)
        self._clustering = (nn.rnom, ratio)

    # ------------------------------------------------------------------
    # Covariance of the elementary estimators
    # ------------------------------------------------------------------
    @cached_property
    def estimators(self):
        """Elementary estimators ``(where, a, b)``, in the order of ``elementary_cov``."""
        return (
            [("gal", "g", c) for c in self.fields]
            + [("gal", b, c) for b in self.fields for c in self.fields]
            + [("star", a, b) for a, b in self.rho_stats_order]
        )

    @cached_property
    def elementary_cov(self):
        """Gaussian covariance of the elementary estimators, shape ``(nest, nest, nbins, nbins)``."""
        n, est = len(self.bins), self.estimators
        cov = np.zeros((len(est), len(est), n, n))
        for i, e1 in enumerate(est):
            for j, e2 in enumerate(est[i:], start=i):
                cov[i, j] = self._block(e1, e2)
                cov[j, i] = cov[i, j].T
        return cov

    @cached_property
    def _angular(self):
        """Averages of the correlation functions over the annulus of every bin.

        With ``d = r - b``, ``b`` uniform over the annulus: ``cv[pair]`` holds the averages
        of ``xi_plus(|d|)`` and ``xi_minus(|d|) cos(4 arg d)`` at the radii ``r``, shape
        ``(2, nbins, nr)``, and ``mixed[pair]`` that of ``xi_plus`` with ``r`` averaged over
        the annulus of another bin, shape ``(2, nbins, nbins)``, for two points around a
        common one: as it is, and for two stars, weighted by their clustering. The same two
        averages of a constant come last.
        """
        # Nodes in b^2, for an average over area, and in the angle, clustered towards 0,
        # where |d| is smallest.
        x, wr = np.polynomial.legendre.leggauss(8)
        inner, outer = self._edges[:-1, None] ** 2, self._edges[1:, None] ** 2
        b = np.sqrt(inner + (outer - inner) * 0.5 * (1 + x))
        u = (np.arange(32) + 0.5) / 32
        points = (b[:, :, None] * np.exp(1j * np.pi * u**3)).reshape(len(b), -1)
        weights = np.outer(0.5 * wr, 3 * u**2 / 32).ravel()

        radii, bins = (r[:, None] - points[:, None] for r in (self._radii, b.ravel()))
        excess = np.interp(np.abs(bins), *self._clustering, right=1.0)
        over_bins = lambda x: (x @ weights).reshape(-1, *b.shape) @ (0.5 * wr)
        cv, mixed = {}, {}
        for pair, (plus, minus) in self._xi.items():
            plus, minus = _interpolator(plus), _interpolator(minus)
            cv[pair] = np.array(
                [
                    plus(np.abs(radii)) @ weights,
                    (minus(np.abs(radii)) * np.cos(4 * np.angle(radii))) @ weights,
                ]
            )
            far = plus(np.abs(bins))
            mixed[pair] = np.array([over_bins(far), over_bins(far * excess)])
        constant = np.ones_like(excess)
        return cv, mixed, np.array([over_bins(constant), over_bins(excess)])

    _radii = np.geomspace(1e-2, R_MAX, 300)

    def _block(self, est1, est2):
        """Covariance of two elementary estimators, shape ``(nbins, nbins)``.

        Wick's theorem pairs the fields of one estimator with those of the other in two
        ways. Each gives the product of two correlation functions over all separations of
        the two pairs (cosmic variance) and, where the pairs share a point, the zero-lag
        variance there times the correlation of the far points (mixed term), or times the
        variance there if both points are shared (shot noise).
        """
        (k1, a, b), (k2, c, d) = est1, est2
        cv, mixed, constant = self._angular
        block = np.zeros((len(self.bins),) * 2)
        measure = np.pi * self._radii * np.interp(self._radii, *self._overlap[k1, k2])
        # Each pairing: two field pairs, each with the points its fields are read at. The
        # second field of an estimator is always read at a star.
        for pairing, (side1, side2) in enumerate((
            (((a, c), (k1, k2)), ((b, d), ("star", "star"))),
            (((a, d), (k1, "star")), ((b, c), ("star", k2))),
        )):
            pair1, pair2 = side1[0], side2[0]
            if pair1 not in self._xi or pair2 not in self._xi:
                continue  # galaxy shapes are uncorrelated with the star fields
            # The means do not fluctuate; they multiply the fluctuations of the other pair.
            product = (
                np.einsum("sir,sjr->ijr", cv[pair1], cv[pair2])
                + self._floor[pair1] * cv[pair2][0][None]
                + self._floor[pair2] * cv[pair1][0][:, None]
            )
            product = 0.5 * (product + product.swapaxes(0, 1))
            block += integrate.trapezoid(product * measure, self._radii, axis=-1)
            shared = [
                # The variance of the leakage at the galaxies is part of that of their shapes.
                points[0] == points[1] and (points[0] == "star" or pair == ("g", "g"))
                for pair, points in (side1, side2)
            ]
            for (noisy, at), (far, points), share in zip(
                (side1, side2), (side2, side1), shared
            ):
                if share:
                    two_stars = int(points == ("star", "star"))
                    block += self._shared[at[0], k1, k2] * (
                        self._sigma[noisy]
                        * (mixed[far] + self._floor[far] * constant)[two_stars]
                        + 0.5 * self._floor[noisy] * mixed[far][two_stars]
                    )
            if all(shared):
                (s1, f1), (s2, f2) = (
                    (self._sigma[pair], 0.5 * self._floor[pair])
                    for pair in (pair1, pair2)
                )
                block += np.diag(self._shot[k1][pairing] * (s1 * s2 + s1 * f2 + f1 * s2))
        return block

    # ------------------------------------------------------------------
    # Covariances of the statistics
    # ------------------------------------------------------------------
    def _unit(self, *estimator):
        """Coefficient vector of one elementary estimator (star-star pairs are unordered)."""
        where, a, b = estimator
        names = (estimator, (where, b, a)) if where == "star" else (estimator,)
        return np.array([float(e in names) for e in self.estimators])

    def _contract(self, rows, cols=None):
        """Covariance of linear combinations of the elementary estimators, as one matrix."""
        rows = np.asarray(rows)
        cols = rows if cols is None else np.asarray(cols)
        cov = np.einsum(
            "ae,efij,bf->aibj", rows, self.elementary_cov, cols, optimize=True
        )
        n = len(self.bins)
        return cov.reshape(len(rows) * n, len(cols) * n)

    def _tau_rows(self, theta):
        return [
            self._unit("gal", "g", c)
            + sum(t * self._unit("gal", b, c) for t, b in zip(theta, self.fields))
            for c in self.fields
        ]

    def build_cov(self, theta=None):
        """Covariance of ``(tau_0, tau_2, tau_5)`` for leakage coefficients ``theta`` (default none)."""
        return self._contract(
            self._tau_rows(np.zeros(len(self.fields)) if theta is None else theta)
        )

    def build_joint_cov(self, theta):
        """Covariance of ``(rho_0 .. rho_5, tau_0, tau_2, tau_5)`` for leakage coefficients ``theta``.

        Without eta the statistics are ``(rho_0, rho_1, rho_2, tau_0, tau_2)``.
        """
        rho = [self._unit("star", a, b) for a, b in self.rho_stats_order]
        return self._contract(rho + self._tau_rows(theta))

    def residual_cov_terms(self):
        """
        Terms of the covariance of the leakage-fit residual ``tau - rho @ theta``.

            V(theta) = V0 + sum_bb' theta_b theta_b' W[b, b']

        ``V0`` is the covariance of tau without leakage. ``W`` is the covariance of the
        difference between the leakage ``<b, c>`` in tau, averaged over galaxy-star
        pairs, and its template, averaged over star-star pairs: the sampling noise of
        the stars, and the cosmic variance left by the different densities of the pairs.

        Returns
        -------
        v0 : numpy.ndarray, shape ``(nfield * nbins, nfield * nbins)``
        w : numpy.ndarray, shape ``(nfield, nfield, nfield * nbins, nfield * nbins)``
        """
        excess = [
            [
                self._unit("gal", b, c) - self._unit("star", b, c)
                for c in self.fields
            ]
            for b in self.fields
        ]
        w = np.array([[self._contract(x, y) for y in excess] for x in excess])
        return self.build_cov(), w


def _interpolator(xi):
    """Callable correlation function from a callable or ``(theta_arcmin, xi)``.

    Linear between the tabulated separations, constant below and zero above them.
    """
    if callable(xi):
        return xi
    r, values = (np.asarray(x, dtype=float) for x in xi)
    return lambda x: np.interp(x, r, values, right=0.0)


def residual_cov(theta, v0, w):
    """``V(theta) = v0 + sum_bb' theta_b theta_b' w[b, b']`` (``CovTauTh.residual_cov_terms``)."""
    theta = np.asarray(theta, dtype=float)
    return v0 + np.einsum("i,j,ijab->ab", theta, theta, w)


def _ensure_psd(cov):
    """Floor non-positive eigenvalues of ``cov`` in correlation space, leaving PSD matrices unchanged."""
    cov = np.asarray(cov, dtype=float)
    sym = 0.5 * (cov + cov.T)
    diag = np.diag(sym)
    if not np.all(diag > 0):
        raise ValueError("covariance diagonal must be strictly positive")
    scale = np.sqrt(diag)
    corr = sym / np.outer(scale, scale)
    eigvals, eigvecs = np.linalg.eigh(corr)
    if eigvals[0] > 0.0:
        return cov
    floor = eigvals[eigvals > 0.0][0]
    warnings.warn(
        f"Covariance is not positive definite (min correlation eigenvalue {eigvals[0]:.3g}); "
        f"flooring to {floor:.3g}.",
        RuntimeWarning,
        stacklevel=3,
    )
    fixed = (eigvecs * np.maximum(eigvals, floor)) @ eigvecs.T
    fixed *= np.outer(scale, scale)
    return 0.5 * (fixed + fixed.T)


def fit_leakage(design, tau, v0, w=None):
    """
    Least-squares fit of ``tau = design @ theta`` with the residual covariance ``V(theta)``.

    Minimises ``chi2(theta) = r^T V(theta)^-1 r`` with ``r = tau - design @ theta``
    and ``V(theta) = v0 + sum_bb' theta_b theta_b' w[b, b']`` re-evaluated at every
    step, so the noise of the rho templates is weighted and propagated like the
    noise of tau. With ``w=None`` (or zero) it is generalised least squares with the
    fixed covariance ``v0``, solved in closed form. The errors come from the curvature of
    chi2 and assume templates measured much better than their noise.

    Parameters
    ----------
    design : numpy.ndarray, shape ``(ndata, nparam)``
        The templates, one column per parameter: the rho templates of the noisy
        fields first, then any noise-free columns such as constants.
    tau : numpy.ndarray, shape ``(ndata,)``
        The tau data vector.
    v0, w : numpy.ndarray
        Output of ``CovTauTh.residual_cov_terms``. ``w`` covers the first
        ``w.shape[0]`` columns of ``design``; further columns (templates without
        noise, such as constants) add nothing to ``V``.

    Returns
    -------
    dict
        ``theta``, its covariance ``cov`` and ``sigma``, ``chi2`` and ``dof`` at the
        minimum, the residual covariance ``residual_cov`` there, and the fixed-``v0``
        generalised-least-squares solution ``theta_gls`` the minimisation starts from.
    """
    design = np.asarray(design, dtype=float)
    tau = np.asarray(tau, dtype=float)
    v0 = _ensure_psd(v0)
    nparam = design.shape[1]
    v0_inv_x = np.linalg.solve(v0, design)
    fisher = design.T @ v0_inv_x
    theta_gls = np.linalg.solve(fisher, v0_inv_x.T @ tau)

    def result(theta, cov, chi2, v):
        return {
            "theta": theta,
            "cov": cov,
            "sigma": np.sqrt(np.diag(cov)),
            "chi2": float(chi2),
            "dof": tau.size - nparam,
            "residual_cov": v,
            "theta_gls": theta_gls,
        }

    if w is None or not np.any(w):
        r = tau - design @ theta_gls
        return result(theta_gls, np.linalg.inv(fisher), r @ np.linalg.solve(v0, r), v0)

    w_full = np.zeros((nparam, nparam) + v0.shape)
    w_full[: w.shape[0], : w.shape[1]] = w
    scale = np.sqrt(np.diag(np.linalg.inv(fisher)))

    def objective(u):
        theta = u * scale
        r = tau - design @ theta
        v_inv_r = np.linalg.solve(residual_cov(theta, v0, w_full), r)
        dv = 2.0 * np.einsum("j,ijab->iab", theta, w_full)
        grad = -2.0 * design.T @ v_inv_r - np.einsum("a,iab,b->i", v_inv_r, dv, v_inv_r)
        return float(r @ v_inv_r), grad * scale

    best = optimize.minimize(
        objective, theta_gls / scale, jac=True, method="BFGS", options={"gtol": 1e-9}
    )
    step = 1e-4
    hessian = np.column_stack(
        [
            (objective(best.x + step * e)[1] - objective(best.x - step * e)[1])
            / (2 * step)
            for e in np.eye(nparam)
        ]
    )
    hessian = 0.5 * (hessian + hessian.T)
    theta = best.x * scale
    cov = 2.0 * np.linalg.inv(hessian) * np.outer(scale, scale)
    return result(theta, cov, best.fun, residual_cov(theta, v0, w_full))
