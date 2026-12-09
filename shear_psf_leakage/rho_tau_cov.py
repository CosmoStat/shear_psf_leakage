"""
Semi-analytical Gaussian covariance of the rho and tau statistics used to
propagate PSF systematics into weak-lensing two-point correlations, and the
covariance of the residual ``tau - rho @ theta`` of the PSF-leakage fit.

Fields are labelled ``"g"`` (galaxy ellipticity) and ``"0"``, ``"2"``, ``"5"``
(PSF ellipticity, PSF ellipticity residual and PSF size residual at the star
positions). A statistic is a pair of labels: ``tau_0 = ("g", "0")``,
``rho_0 = ("0", "0")``, ``rho_1 = ("2", "2")``, ``rho_2 = ("0", "2")``,
``rho_3 = ("5", "5")``, ``rho_4 = ("2", "5")``, ``rho_5 = ("0", "5")``.

Author: Sacha Guerrini
"""

import os

import healpy as hp
import numpy as np
import scipy.integrate as integrate
import scipy.interpolate as interpolate
import scipy.optimize as optimize
import treecorr
from astropy.io import fits

STAR_FIELDS = ("0", "2", "5")
RHO_STATS = (("0", "0"), ("2", "2"), ("0", "2"), ("5", "5"), ("2", "5"), ("0", "5"))


def _key(a, b):
    """Canonical key of the field pair ``(a, b)``: galaxy first, star labels sorted."""
    return (a, b) if (a == "g" or (b != "g" and a <= b)) else (b, a)


class _Corr:
    """xi_+ and xi_- of a field pair, with the constant floor of xi_+ from the field means.

    ``const`` is that floor as a function of separation: the constant, over the
    separations where the xi_+ interpolator is defined.
    """

    def __init__(self, plus, minus, floor=0.0, const=None):
        self.p, self.m, self.floor = plus, minus, floor
        if const is None:
            support = getattr(plus, "support", lambda x: np.ones_like(np.asarray(x, dtype=float)))
            const = lambda x: floor * support(x)  # noqa: E731
        self.const = const

    @staticmethod
    def combine(terms):
        """Linear combination ``sum_k c_k corr_k`` of ``(c_k, corr_k)`` terms."""
        return _Corr(
            lambda x: sum(c * f.p(x) for c, f in terms),
            lambda x: sum(c * f.m(x) for c, f in terms),
            sum(c * f.floor for c, f in terms),
            lambda x: sum(c * f.const(x) for c, f in terms),
        )


def _make_interp(bins, values, extrap_small=True):
    """Build a linear spline over ``bins`` with optional constant small-scale extrapolation."""
    bins = np.asarray(bins, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(bins)
    bins = bins[order]
    values = values[order]
    spl = interpolate.make_interp_spline(bins, values, k=1)
    b0, b1 = float(bins[0]), float(bins[-1])
    v0 = float(values[0])

    def func(x):
        x_arr = np.asarray(x, dtype=float)
        out = np.zeros_like(x_arr)
        in_range = (x_arr >= b0) & (x_arr <= b1)
        if np.any(in_range):
            out[in_range] = spl(x_arr[in_range])
        if extrap_small:
            out[x_arr < b0] = v0
        return out

    def support(x):
        x_arr = np.asarray(x, dtype=float)
        return ((x_arr <= b1) & ((x_arr >= b0) | extrap_small)).astype(float)

    func.support = support
    return func


def _coerce_interpolator(spec, extrap_small=True):
    """Turn a callable or ``(theta, values)`` tuple into an interpolator callable."""
    if callable(spec):
        return spec
    theta, values = spec
    return _make_interp(theta, values, extrap_small=extrap_small)


class CovTauTh:
    """
    CovTauTh

    Build and compute the semi-analytical covariance matrix of the tau statistics.
    """

    def __init__(
        self,
        path_gal,
        path_psf,
        hdu_psf,
        treecorr_config,
        params=None,
        use_eta=True,
        **kwargs,
    ):
        """
        Initialize CovTauTh from galaxy and PSF star catalogues.

        Parameters
        ----------
        path_gal : str, os.PathLike or table
            Path to the galaxy catalogue, or an already-loaded table.
        path_psf : str, os.PathLike or table
            Path to the PSF star catalogue, or an already-loaded table.
        hdu_psf : int
            HDU of the PSF catalogue; unused when ``path_psf`` is a table.
        treecorr_config : dict
            TreeCorr binning configuration (``nbins``, ``min_sep``, ``max_sep``, ``sep_units``).
        params : dict, optional
            Column-name mapping. Uses ``params_default()`` when ``None``.
        use_eta : bool, optional
            If ``True`` (default), include ``tau_5`` (size-error) blocks.
        **kwargs
            Optional keyword arguments:
            - ``mask_gal``, ``mask_star`` : boolean masks selecting rows of the catalogues.
            - ``area`` : float, survey footprint area in deg^2 (overrides mask/pixel estimate).
            - ``footprint_mask`` : str, os.PathLike, or 1D numpy array, HEALPix footprint mask
              used to compute footprint area instead of occupied galaxy pixels.
            - ``footprint_nest`` : bool, whether ``footprint_mask`` is in NESTED ordering
              (default ``False``).
            - ``nside`` : int, HEALPix nside for fallback ``get_area`` (default 4096).
            - ``center_stars`` : bool, mean-subtract star fields ``p``, ``de``, ``q`` before
              computing variances, shot noise, and ``rho``/``tau`` interpolators
              (default ``False``, matching ``TauStat``'s uncentred star fields).
            - ``xi_plus``, ``xi_minus`` : callable or ``(theta_arcmin, xi)`` tuple giving the
              galaxy shear correlation functions (e.g. fiducial theory). Required by default
              so blinded catalogues are never correlated galaxy-galaxy; pass
              ``allow_galaxy_gg=True`` to opt into measuring ``xi_pm`` directly on unblinded
              or mock catalogues.
            - ``allow_galaxy_gg`` : bool, opt into running galaxy-galaxy TreeCorr when
              ``xi_plus`` or ``xi_minus`` is omitted (default ``False``).
            - ``extrap_small`` : bool, hold ``rho``/``tau``/``xi`` constant below the smallest
              measured bin instead of zeroing (default ``True``).
            - ``num_threads`` : int, TreeCorr thread count (default from ``treecorr_config``).
        """
        self.treecorr_config = treecorr_config
        self.use_eta = use_eta
        self.center_stars = bool(kwargs.get("center_stars", False))
        self.extrap_small = kwargs.get("extrap_small", True)
        self._num_threads = kwargs.get(
            "num_threads", treecorr_config.get("num_threads", None)
        )

        if params is None:
            self.params_default()
        else:
            self.set_params(params)

        cat_gal = path_gal
        if isinstance(path_gal, (str, os.PathLike)):
            cat_gal = fits.getdata(path_gal)
        cat_psf = path_psf
        if isinstance(path_psf, (str, os.PathLike)):
            cat_psf = fits.open(path_psf)[hdu_psf].data

        mask_star = kwargs.get("mask_star", None)
        mask_gal = kwargs.get("mask_gal", None)

        if mask_star is not None:
            if mask_star.shape[0] != cat_psf.shape[0]:
                raise ValueError(
                    "The shape of the mask_star does not match the shape of the PSF catalog."
                )
            cat_psf = cat_psf[mask_star]
        if mask_gal is not None:
            if mask_gal.shape[0] != cat_gal.shape[0]:
                raise ValueError(
                    "The shape of the mask_gal does not match the shape of the galaxy catalog."
                )
            cat_gal = cat_gal[mask_gal]

        area_deg2 = kwargs.get("area", None)
        footprint_mask = kwargs.get("footprint_mask", None)
        if area_deg2 is not None:
            self.A = float(area_deg2) * 3600.0  # arcmin^2
        elif footprint_mask is not None:
            self.A = (
                self.get_area_from_mask(
                    footprint_mask, nest=kwargs.get("footprint_nest", False)
                )
                * 3600.0
            )
        else:
            nside = kwargs.get("nside", 2**12)
            self.A = self.get_area(cat_gal, nside) * 3600.0

        self.n_e = self.get_effective_number_density(cat_gal)
        self.n_star = len(cat_psf[self._params["ra_PSF_col"]]) / self.A

        # Create treecorr catalogs
        self.gal, self.psf, self.psf_error, self.size_error = (
            self.create_treecorr_catalog(cat_gal, cat_psf)
        )

        del cat_gal, cat_psf

        # Galaxy shape noise and star-field zero-lag covariances (per component)
        self.sigma_e = self.compute_shape_noise(self.gal, self.gal)
        self.sigma_00 = self.compute_shape_noise(self.psf, self.psf)
        self.sigma_22 = self.compute_shape_noise(self.psf_error, self.psf_error)
        self.sigma_02 = self.compute_shape_noise(self.psf, self.psf_error)
        if self.use_eta:
            self.sigma_55 = self.compute_shape_noise(self.size_error, self.size_error)
            self.sigma_05 = self.compute_shape_noise(self.psf, self.size_error)
            self.sigma_25 = self.compute_shape_noise(self.psf_error, self.size_error)
        else:
            self.sigma_55 = None
            self.sigma_05 = None
            self.sigma_25 = None

        # Interpolate rho stats (one TreeCorr pass per pair of catalogues)
        self._gg_cache = {}
        self.rho_0_p_itp = self.build_interpolator(self.psf, self.psf, type="plus")
        self.rho_0_m_itp = self.build_interpolator(self.psf, self.psf, type="minus")
        self.rho_1_p_itp = self.build_interpolator(
            self.psf_error, self.psf_error, type="plus"
        )
        self.rho_1_m_itp = self.build_interpolator(
            self.psf_error, self.psf_error, type="minus"
        )
        self.rho_2_p_itp = self.build_interpolator(
            self.psf, self.psf_error, type="plus"
        )
        self.rho_2_m_itp = self.build_interpolator(
            self.psf, self.psf_error, type="minus"
        )
        self.rho_3_p_itp = (
            self.build_interpolator(self.size_error, self.size_error, type="plus")
            if self.use_eta
            else None
        )
        self.rho_3_m_itp = (
            self.build_interpolator(self.size_error, self.size_error, type="minus")
            if self.use_eta
            else None
        )
        self.rho_4_p_itp = (
            self.build_interpolator(self.psf_error, self.size_error, type="plus")
            if self.use_eta
            else None
        )
        self.rho_4_m_itp = (
            self.build_interpolator(self.psf_error, self.size_error, type="minus")
            if self.use_eta
            else None
        )
        self.rho_5_p_itp = (
            self.build_interpolator(self.psf, self.size_error, type="plus")
            if self.use_eta
            else None
        )
        self.rho_5_m_itp = (
            self.build_interpolator(self.psf, self.size_error, type="minus")
            if self.use_eta
            else None
        )

        # Interpolate tau stats
        self.tau_0_p_itp = self.build_interpolator(self.gal, self.psf, type="plus")
        self.tau_0_m_itp = self.build_interpolator(self.gal, self.psf, type="minus")
        self.tau_2_p_itp = self.build_interpolator(
            self.gal, self.psf_error, type="plus"
        )
        self.tau_2_m_itp = self.build_interpolator(
            self.gal, self.psf_error, type="minus"
        )
        self.tau_5_p_itp = (
            self.build_interpolator(self.gal, self.size_error, type="plus")
            if self.use_eta
            else None
        )
        self.tau_5_m_itp = (
            self.build_interpolator(self.gal, self.size_error, type="minus")
            if self.use_eta
            else None
        )

        self.rho_stats = kwargs.get("rho_stats", None)
        self.tau_stats = kwargs.get("tau_stats", None)
        self.xi_plus = kwargs.get("xi_plus", None)
        self.xi_minus = kwargs.get("xi_minus", None)
        self.allow_galaxy_gg = bool(kwargs.get("allow_galaxy_gg", False))

        # Blind-safe by default: require precomputed/theory xi_plus and xi_minus unless
        # allow_galaxy_gg=True is explicitly requested on an unblinded or mock catalogue.
        if (self.xi_plus is None or self.xi_minus is None) and not self.allow_galaxy_gg:
            raise ValueError(
                "CovTauTh refuses to run galaxy-galaxy TreeCorr by default to protect "
                "blinded catalogues. Supply precomputed/theory xi_plus and xi_minus, "
                "or pass allow_galaxy_gg=True explicitly for unblinded/mock catalogues."
            )

        if self.xi_plus is not None:
            self.xi_plus_itp = _coerce_interpolator(
                self.xi_plus, extrap_small=self.extrap_small
            )
        else:
            self.xi_plus_itp = self.build_interpolator(self.gal, self.gal, type="plus")

        if self.xi_minus is not None:
            self.xi_minus_itp = _coerce_interpolator(
                self.xi_minus, extrap_small=self.extrap_small
            )
        else:
            self.xi_minus_itp = self.build_interpolator(
                self.gal, self.gal, type="minus"
            )

        dummy_cat = treecorr.Catalog(
            ra=[0], dec=[0], g1=[0], g2=[0], w=[1], ra_units="deg", dec_units="deg"
        )
        gg = treecorr.GGCorrelation(self.treecorr_config)
        gg.process(dummy_cat, dummy_cat)
        self.bins = gg.meanr

        self.fields = STAR_FIELDS if self.use_eta else STAR_FIELDS[:2]
        self.rho_stats_order = RHO_STATS if self.use_eta else RHO_STATS[:3]
        cats = {"0": self.psf, "2": self.psf_error, "5": self.size_error}
        rho_itp = {
            ("0", "0"): (self.rho_0_p_itp, self.rho_0_m_itp),
            ("2", "2"): (self.rho_1_p_itp, self.rho_1_m_itp),
            ("0", "2"): (self.rho_2_p_itp, self.rho_2_m_itp),
            ("5", "5"): (self.rho_3_p_itp, self.rho_3_m_itp),
            ("2", "5"): (self.rho_4_p_itp, self.rho_4_m_itp),
            ("0", "5"): (self.rho_5_p_itp, self.rho_5_m_itp),
        }
        tau_itp = {
            "0": (self.tau_0_p_itp, self.tau_0_m_itp),
            "2": (self.tau_2_p_itp, self.tau_2_m_itp),
            "5": (self.tau_5_p_itp, self.tau_5_m_itp),
        }
        sigma = {
            ("0", "0"): self.sigma_00,
            ("2", "2"): self.sigma_22,
            ("0", "2"): self.sigma_02,
            ("5", "5"): self.sigma_55,
            ("2", "5"): self.sigma_25,
            ("0", "5"): self.sigma_05,
        }
        mean = {f: np.array([np.mean(cats[f].g1), np.mean(cats[f].g2)]) for f in self.fields}
        self._corr = {("g", "g"): _Corr(self.xi_plus_itp, self.xi_minus_itp)}
        self._sigma = {("g", "g"): self.sigma_e}
        for f in self.fields:
            self._corr[("g", f)] = _Corr(*tau_itp[f])
        # Zero-lag covariance of the star fields about their means: the shot noise
        # of rho, as TreeCorr's own shot noise uses the variance about the mean.
        self._sigma_cen = {}
        for a, b in self.rho_stats_order:
            floor = float(mean[a] @ mean[b])
            self._corr[(a, b)] = _Corr(*rho_itp[(a, b)], floor=floor)
            self._sigma[(a, b)] = sigma[(a, b)]
            self._sigma_cen[(a, b)] = sigma[(a, b)] - 0.5 * floor
        self._varg = {f: cats[f].varg for f in self.fields}
        self._density = {"g": self.n_e, "s": self.n_star}
        self._sn_unit = {}

    def params_default(self):
        """
        Initialize the column-name parameters with SPV1 defaults.
        """
        self._params = {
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
            "PSF_flag": "HSM_FLAG_PSF",
            "star_flag": "HSM_FLAG_STAR",
            "R11": np.array([1]),
            "R22": np.array([1]),
            "ra_units": "deg",
            "dec_units": "deg",
        }

    def set_params(self, params):
        """Set the column-name parameter dictionary."""
        self._params = params

    @staticmethod
    def get_area_from_mask(footprint_mask, nest=False):
        """
        Compute the survey footprint area in deg^2 from a HEALPix mask.

        Parameters
        ----------
        footprint_mask : str, os.PathLike or 1D numpy.ndarray
            Path to a HEALPix mask FITS file or an already-loaded 1D mask array.
        nest : bool, optional
            Passed to ``healpy.read_map`` when ``footprint_mask`` is a path.

        Returns
        -------
        float
            Footprint area in deg^2.
        """
        if isinstance(footprint_mask, (str, os.PathLike)):
            m = hp.read_map(str(footprint_mask), nest=nest)
        else:
            m = np.asarray(footprint_mask)
        nside = hp.npix2nside(len(m))
        return float(np.sum(m > 0) * hp.nside2pixarea(nside, degrees=True))

    def get_area(self, cat_gal, nside):
        """
        Compute the occupied area of the galaxy catalogue in deg^2 using HEALPix.

        For sparse samples (e.g. tomographic bins), prefer passing ``footprint_mask``
        or ``area`` to ``__init__`` so empty pixels do not bias the area low.
        """
        ra = cat_gal[self._params["ra_col"]]
        dec = cat_gal[self._params["dec_col"]]

        theta = (90 - dec) * np.pi / 180
        phi = ra * np.pi / 180

        pix = hp.ang2pix(nside, theta, phi)

        n_map = np.zeros(hp.nside2npix(nside))

        unique_pix, _, idx_pix = np.unique(
            pix, return_index=True, return_inverse=True
        )

        n_map[unique_pix] += np.bincount(
            idx_pix, weights=cat_gal[self._params["w_col"]]
        )

        mask = n_map != 0

        return float(np.sum(mask) * hp.nside2pixarea(nside, degrees=True))

    def get_effective_number_density(self, cat_gal):
        """
        Compute the effective number density of the galaxy catalogue in arcmin^-2.
        """
        w = cat_gal[self._params["w_col"]]
        return float((np.sum(w) ** 2 / np.sum(w**2)) / self.A)

    def create_treecorr_catalog(self, cat_gal, cat_psf):
        """
        Create TreeCorr catalogues for galaxies, PSF model, PSF ellipticity
        residual, and PSF size residual.
        """
        ra_units = self.treecorr_config.get("ra_units", "deg")
        dec_units = self.treecorr_config.get("dec_units", "deg")
        w_gal = cat_gal[self._params["w_col"]]
        if isinstance(self._params["R11"], str):
            e1_gal = (
                cat_gal[self._params["e1_col"]]
                - np.average(cat_gal[self._params["e1_col"]], weights=w_gal)
            ) / np.average(cat_gal[self._params["R11"]])
            e2_gal = (
                cat_gal[self._params["e2_col"]]
                - np.average(cat_gal[self._params["e2_col"]], weights=w_gal)
            ) / np.average(cat_gal[self._params["R22"]])
        else:
            e1_gal = cat_gal[self._params["e1_col"]] - np.average(
                cat_gal[self._params["e1_col"]], weights=w_gal
            )
            e2_gal = cat_gal[self._params["e2_col"]] - np.average(
                cat_gal[self._params["e2_col"]], weights=w_gal
            )

        gal = treecorr.Catalog(
            ra=cat_gal[self._params["ra_col"]],
            dec=cat_gal[self._params["dec_col"]],
            w=w_gal,
            g1=e1_gal,
            g2=e2_gal,
            ra_units=ra_units,
            dec_units=dec_units,
        )

        ra_psf = cat_psf[self._params["ra_PSF_col"]]
        dec_psf = cat_psf[self._params["dec_PSF_col"]]

        p1 = np.asarray(cat_psf[self._params["e1_PSF_col"]], dtype=float)
        p2 = np.asarray(cat_psf[self._params["e2_PSF_col"]], dtype=float)
        de1 = np.asarray(cat_psf[self._params["e1_star_col"]], dtype=float) - p1
        de2 = np.asarray(cat_psf[self._params["e2_star_col"]], dtype=float) - p2

        if self.use_eta:
            size_resid = (
                np.asarray(cat_psf[self._params["star_size"]], dtype=float)
                - np.asarray(cat_psf[self._params["PSF_size"]], dtype=float)
            ) / np.asarray(cat_psf[self._params["star_size"]], dtype=float)
            q1 = np.asarray(cat_psf[self._params["e1_star_col"]], dtype=float) * size_resid
            q2 = np.asarray(cat_psf[self._params["e2_star_col"]], dtype=float) * size_resid

        if self.center_stars:
            p1 = p1 - np.mean(p1)
            p2 = p2 - np.mean(p2)
            de1 = de1 - np.mean(de1)
            de2 = de2 - np.mean(de2)
            if self.use_eta:
                q1 = q1 - np.mean(q1)
                q2 = q2 - np.mean(q2)

        psf = treecorr.Catalog(
            ra=ra_psf,
            dec=dec_psf,
            g1=p1,
            g2=p2,
            ra_units=ra_units,
            dec_units=dec_units,
        )

        psf_error = treecorr.Catalog(
            ra=ra_psf,
            dec=dec_psf,
            g1=de1,
            g2=de2,
            ra_units=ra_units,
            dec_units=dec_units,
        )

        if self.use_eta:
            size_error = treecorr.Catalog(
                ra=ra_psf,
                dec=dec_psf,
                g1=q1,
                g2=q2,
                ra_units=ra_units,
                dec_units=dec_units,
            )
        else:
            size_error = None
        return gal, psf, psf_error, size_error

    def compute_shape_noise(self, cat1, cat2):
        """
        Compute the per-component zero-lag covariance ``0.5 * <g1_1*g1_2 + g2_1*g2_2>``.
        """
        w1 = np.ones_like(cat1.g1) if cat1.w is None else cat1.w
        w2 = np.ones_like(cat2.g1) if cat2.w is None else cat2.w
        return float(
            0.5 * np.average((cat1.g1 * cat2.g1) + (cat1.g2 * cat2.g2), weights=w1 * w2)
        )

    def build_interpolator(self, cat_1, cat_2, type):
        """
        Build a linear-spline interpolator for the two-point correlation of
        ``cat_1`` and ``cat_2`` over ``[0.08', 1000']``.
        """
        assert type in ["plus", "minus"], "The type must be either 'plus' or 'minus'"

        key = (id(cat_1), id(cat_2))
        if key not in self._gg_cache:
            gg_kwargs = dict(nbins=30, min_sep=8e-2, max_sep=1e3, sep_units="arcmin")
            if self._num_threads is not None:
                gg_kwargs["num_threads"] = self._num_threads
            gg = treecorr.GGCorrelation(**gg_kwargs)
            gg.process(cat_1, cat_2)
            self._gg_cache[key] = (gg.meanr, gg.xip, gg.xim)
        meanr, xip, xim = self._gg_cache[key]
        return _make_interp(
            meanr, xip if type == "plus" else xim, extrap_small=self.extrap_small
        )

    # ------------------------------------------------------------------
    # Field-pair tables
    # ------------------------------------------------------------------
    def _corr_of(self, a, b, theta=None):
        """Correlation functions of the field pair ``(a, b)``.

        With ``theta`` (one leakage coefficient per star field), every correlation
        involving the galaxies is the one the leakage model ``e = shear +
        sum_b theta_b f_b`` implies: ``tau_c = sum_b theta_b rho_bc`` and
        ``xi_gg = xi_shear + sum_bb' theta_b theta_b' rho_bb'``.
        """
        key = _key(a, b)
        if theta is None or "g" not in key:
            return self._corr[key]
        th = dict(zip(self.fields, theta))
        if key == ("g", "g"):
            return _Corr.combine(
                [(1.0, self._corr[key])]
                + [
                    (th[x] * th[y], self._corr[_key(x, y)])
                    for x in self.fields
                    for y in self.fields
                ]
            )
        return _Corr.combine([(th[x], self._corr[_key(x, key[1])]) for x in self.fields])

    def _noise(self, a, b, include_star_mt=True):
        """Point-sampling noise ``sigma_ab / n`` of two fields on the same positions."""
        if (a == "g") != (b == "g"):
            return 0.0
        if a != "g" and not include_star_mt:
            return 0.0
        return self._sigma[_key(a, b)] / self._density["g" if a == "g" else "s"]

    def _fit_binning(self):
        gg_kwargs = dict(
            nbins=self.treecorr_config["nbins"],
            min_sep=self.treecorr_config["min_sep"],
            max_sep=self.treecorr_config["max_sep"],
            sep_units=self.treecorr_config["sep_units"],
        )
        if self._num_threads is not None:
            gg_kwargs["num_threads"] = self._num_threads
        return gg_kwargs

    def _shot_noise_unit(self, kind):
        """Shot noise per bin for unit star-field variance.

        ``"gs"``: TreeCorr's galaxy-star shot noise of ``tau_0`` divided by its
        variance of the PSF ellipticity, so that TreeCorr's shot noise of
        ``tau_b`` is ``unit * varg_b``. ``"ss"``: one over the number of star
        pairs, so that the shot noise of ``(rho_ab, rho_cd)`` is
        ``unit * (sigma_ac sigma_bd + sigma_ad sigma_bc)``.
        """
        if kind not in self._sn_unit:
            gg = treecorr.GGCorrelation(**self._fit_binning())
            if kind == "gs":
                gg.process(self.gal, self.psf)
                self._sn_unit[kind] = gg.varxip / self._varg["0"]
            else:
                gg.process(self.psf)
                self._sn_unit[kind] = 1.0 / gg.weight
        return self._sn_unit[kind]

    # ------------------------------------------------------------------
    # Covariance terms of two statistics (a, b) and (c, d)
    # ------------------------------------------------------------------
    def _sn(self, stat1, stat2, **kwargs):
        """Shot-noise term."""
        (a, b), (c, d) = stat1, stat2
        n = len(self.bins)
        is_tau1, is_tau2 = a == "g", c == "g"
        if is_tau1 != is_tau2:
            return np.zeros((n, n))
        if is_tau1:
            # TreeCorr's pair-weighted shot noise on the diagonal blocks; the cross
            # blocks, on shared star positions, scale it by the zero-lag star-field
            # correlation coefficient.
            if b != d and not kwargs.get("include_cross_sn", True):
                return np.zeros((n, n))
            s = self._sigma
            corr = 1.0 if b == d else s[_key(b, d)] / np.sqrt(s[(b, b)] * s[(d, d)])
            return np.diag(
                corr * self._shot_noise_unit("gs") * np.sqrt(self._varg[b] * self._varg[d])
            )
        s = self._sigma_cen
        return np.diag(
            self._shot_noise_unit("ss")
            * (s[_key(a, c)] * s[_key(b, d)] + s[_key(a, d)] * s[_key(b, c)])
        )

    def _mt(self, stat1, stat2, theta=None, **kwargs):
        """Mixed term: point-sampling noise of one field pair times xi_+ of the other."""
        (a, b), (c, d) = stat1, stat2
        include_star_mt = kwargs.get("include_star_mt", True)
        nbin_ang = kwargs.get("nbin_ang", 129)
        phi = np.linspace(0.0, np.pi, nbin_ang)
        bi = self.bins[:, None, None]
        bj = self.bins[None, :, None]
        y = np.sqrt(
            np.maximum(bi**2 + bj**2 - 2.0 * bi * bj * np.cos(phi[None, None, :]), 0.0)
        )
        mt = np.zeros((len(self.bins), len(self.bins)))
        for (x1, x2), (u1, u2) in (
            ((a, c), (b, d)),
            ((b, d), (a, c)),
            ((a, d), (b, c)),
            ((b, c), (a, d)),
        ):
            if (x1 == "g") != (x2 == "g") or (x1 != "g" and not include_star_mt):
                continue
            noise = self._noise(x1, x2, include_star_mt)
            corr_u = self._corr_of(u1, u2, theta)
            term = integrate.simpson(corr_u.p(y), x=phi, axis=-1) * noise
            # A constant star-field mean does not fluctuate: remove the mean-times-mean
            # part of the star-side mixed term.
            if x1 != "g":
                floor_x = self._corr[_key(x1, x2)].floor
                if floor_x != 0.0 and corr_u.floor != 0.0:
                    term = term - integrate.simpson(corr_u.const(y), x=phi, axis=-1) * (
                        0.5 * floor_x / self.n_star
                    )
            mt = mt + term / (np.pi * self.A)
        return mt

    def _cv_pairs(self, stat1, stat2, theta, measured_tau_squared):
        """The two products of correlation functions of the cosmic-variance term.

        A product of two measured galaxy-star correlations is kept only if
        ``measured_tau_squared`` is true: the square of a noisy ``tau`` adds
        spurious variance.
        """
        (a, b), (c, d) = stat1, stat2
        pairs = []
        for (x1, x2), (y1, y2) in (((a, c), (b, d)), ((b, c), (a, d))):
            tau_squared = ((x1 == "g") != (x2 == "g")) and ((y1 == "g") != (y2 == "g"))
            if tau_squared and theta is None and not measured_tau_squared:
                continue
            pairs.append((self._corr_of(x1, x2, theta), self._corr_of(y1, y2, theta)))
        return pairs

    def _cv(self, stat1, stat2, theta=None, **kwargs):
        """Cosmic-variance term, xi_+ and (unless ``compute_minus`` is false) xi_- parts."""
        n = len(self.bins)
        cv = np.zeros((n, n))
        for f1, f2 in self._cv_pairs(stat1, stat2, theta, kwargs.get("include_cv_tau_plus", False)):
            # The product is symmetric in the two angular bins; the quadrature is not.
            product = self._compute_cv_plus(f1.p, f2.p, **kwargs)
            cv = cv + 0.5 * (product + product.T)
            # A constant does not fluctuate: remove the floor-times-floor part of the
            # same quadrature.
            if f1.floor != 0.0 and f2.floor != 0.0:
                floors = self._compute_cv_plus(f1.const, f2.const, **kwargs)
                cv = cv - 0.5 * (floors + floors.T)
        if kwargs.get("compute_minus", True):
            for f1, f2 in self._cv_pairs(stat1, stat2, theta, kwargs.get("include_cv_tau_minus", True)):
                cv = cv + self._compute_cv_minus(f1.m, f2.m, **kwargs)
        return cv

    def cov_block(self, stat1, stat2, theta=None, **kwargs):
        """Gaussian covariance of xi_+ of two statistics, shape ``(nbins, nbins)``.

        Parameters
        ----------
        stat1, stat2 : tuple of str
            Field pairs, e.g. ``("g", "2")`` for ``tau_2`` or ``("2", "2")`` for
            ``rho_1``; a ``tau`` has the galaxy first.
        theta : array_like, optional
            Leakage coefficients, one per star field. When given, the galaxy
            correlations are those of the leakage model (see ``_corr_of``) and all
            cosmic-variance products are kept.
        **kwargs
            The keyword arguments of ``build_cov``.
        """
        return (
            self._sn(stat1, stat2, **kwargs)
            + self._mt(stat1, stat2, theta, **kwargs)
            + self._cv(stat1, stat2, theta, **kwargs)
        )

    # ------------------------------------------------------------------
    # Assembled covariances
    # ------------------------------------------------------------------
    def _assemble(self, stats, theta=None, **kwargs):
        n = len(self.bins)
        cov = np.zeros((len(stats) * n, len(stats) * n))
        for i, s1 in enumerate(stats):
            for j, s2 in enumerate(stats[i:], start=i):
                block = self.cov_block(s1, s2, theta, **kwargs)
                cov[i * n : (i + 1) * n, j * n : (j + 1) * n] = block
                cov[j * n : (j + 1) * n, i * n : (i + 1) * n] = block.T
        return cov

    def build_cov(self, **kwargs):
        """
        Compute the semi-analytical covariance matrix of the tau statistics.

        Keyword Arguments
        -----------------
        compute_minus : bool, optional
            Include the ``xi_-`` / ``rho_-`` / ``tau_-`` cosmic-variance term (default ``True``).
        include_cv_tau_plus : bool, optional
            Include the ``tau_+ * tau_+`` cosmic-variance term (default ``False``, since
            integrating noisy empirical ``tau_hat^2`` injects spurious variance).
        include_cv_tau_minus : bool, optional
            Include the ``tau_- * tau_-`` cosmic-variance term (default ``True``).
        include_star_mt : bool, optional
            Include the star-side mixed term ``sigma_bc / (pi A n_star) * int xi_+``
            (default ``True``).
        include_cross_sn : bool, optional
            Include cross-component shot noise on the off-diagonal blocks ``02``, ``05``, ``25``
            (default ``True``).
        nbin_ang : int, optional
            Angular quadrature points on ``[0, pi]`` (default 129).
        nbin_rad : int, optional
            Log-spaced radial quadrature points on ``[0.01', 1000']`` (default 300).

        Returns
        -------
        numpy.ndarray
            Covariance matrix of shape ``(3*nbins, 3*nbins)`` when ``use_eta`` is ``True``
            or ``(2*nbins, 2*nbins)`` otherwise.
        """
        return self._assemble([("g", f) for f in self.fields], **kwargs)

    def build_joint_cov(self, theta=None, **kwargs):
        """
        Compute the semi-analytical joint covariance of the rho and tau statistics.

        The data vector is ordered ``[rho_0 .. rho_5, tau_0, tau_2, tau_5]``
        (``[rho_0, rho_1, rho_2, tau_0, tau_2]`` without eta), each with ``nbins``
        angular bins. The three kinds of block are ``Cov(rho, rho)``,
        ``Cov(rho, tau)`` and ``Cov(tau, tau)``.

        The cosmic-variance terms of the ``rho`` blocks integrate the measured star
        correlations out to 1000 arcmin. For a star field whose correlation has not
        decayed by then (the PSF ellipticity), those terms depend on the large-scale
        cutoff. The leakage fit does not depend on them: in ``tau - rho @ theta``
        the terms the statistics share cancel, and ``residual_cov_terms`` contains
        none of them.

        Parameters
        ----------
        theta : array_like, optional
            Leakage coefficients ``(alpha, beta[, eta])``. When given, the covariance
            is that of the leakage model at ``theta``, and the covariance of
            ``tau - rho @ theta`` contracted from it equals
            ``build_residual_cov(theta)``. When ``None``, the measured ``tau`` and the
            supplied galaxy ``xi_pm`` are used.
        **kwargs
            The keyword arguments of ``build_cov``.
        """
        stats = list(self.rho_stats_order) + [("g", f) for f in self.fields]
        return self._assemble(stats, theta, **kwargs)

    def rho_design(self):
        """Linear map from the rho block of ``build_joint_cov``'s vector, times theta, to tau.

        Returns ``D`` of shape ``(nfield, nfield * nbins, nrho * nbins)`` with
        ``(rho @ theta)_tau = sum_b theta_b D[b] @ rho``.
        """
        n, nf = len(self.bins), len(self.fields)
        out = np.zeros((nf, nf * n, len(self.rho_stats_order) * n))
        for ib, b in enumerate(self.fields):
            for ic, c in enumerate(self.fields):
                k = self.rho_stats_order.index(_key(b, c))
                out[ib, ic * n : (ic + 1) * n, k * n : (k + 1) * n] = np.eye(n)
        return out

    def residual_cov_terms(self, noisy_templates=None, **kwargs):
        """
        Terms of the covariance of the leakage-fit residual ``tau - rho @ theta``.

        The fit models ``tau_c = sum_b theta_b rho_bc``. The template ``rho_bc``
        is the star-star estimate of the correlation between the PSF field ``b``
        at the galaxies and the star field ``c``. Everything the two share (the
        realisation of the PSF fields) cancels in the residual, which leaves

            V(theta) = V0 + sum_bb' theta_b theta_b' W[b, b'],

        with ``V0`` the tau covariance for galaxies uncorrelated with the star
        fields (shear and shape noise only), and ``W`` the noise of the templates:
        their first field is sampled at the star positions, with the stars' noise,

            W[b, b'][(c, c')] = sigma_bb' / (pi A n_star) int rho_cc'
                                + (sigma_bb' sigma_cc' + sigma_bc' sigma_b'c) / N_pairs.

        Parameters
        ----------
        noisy_templates : sequence of str, optional
            Star fields whose template is a star-star rho (default: all). A field
            whose template is measured at the galaxy positions (for example the
            PSF ellipticity ``"0"`` correlated from the galaxy positions) carries no
            template noise and is left out.
        **kwargs
            The keyword arguments of ``build_cov``.

        Returns
        -------
        v0 : numpy.ndarray, shape ``(nfield * nbins, nfield * nbins)``
        w : numpy.ndarray, shape ``(nfield, nfield, nfield * nbins, nfield * nbins)``
        """
        noisy = self.fields if noisy_templates is None else noisy_templates
        v0 = self.build_cov(
            **{**kwargs, "include_cv_tau_plus": False, "include_cv_tau_minus": False}
        )
        n, nf = len(self.bins), len(self.fields)
        nbin_ang = kwargs.get("nbin_ang", 129)
        phi = np.linspace(0.0, np.pi, nbin_ang)
        bi = self.bins[:, None, None]
        bj = self.bins[None, :, None]
        y = np.sqrt(
            np.maximum(bi**2 + bj**2 - 2.0 * bi * bj * np.cos(phi[None, None, :]), 0.0)
        )
        include_star_mt = kwargs.get("include_star_mt", True)
        unit = self._shot_noise_unit("ss")
        s = lambda a, b: self._sigma_cen[_key(a, b)]  # noqa: E731
        w = np.zeros((nf, nf, nf * n, nf * n))
        for ic, c in enumerate(self.fields):
            for jc, cp in enumerate(self.fields):
                corr_c = self._corr[_key(c, cp)]
                rho_int = integrate.simpson(corr_c.p(y), x=phi, axis=-1)
                const_int = (
                    integrate.simpson(corr_c.const(y), x=phi, axis=-1)
                    if corr_c.floor != 0.0
                    else 0.0
                )
                for ib, b in enumerate(self.fields):
                    for jb, bp in enumerate(self.fields):
                        if b not in noisy or bp not in noisy:
                            continue
                        if include_star_mt:
                            mt_w = rho_int * self._noise(b, bp, include_star_mt)
                            floor_b = self._corr[_key(b, bp)].floor
                            if floor_b != 0.0 and corr_c.floor != 0.0:
                                mt_w = mt_w - const_int * (0.5 * floor_b / self.n_star)
                            mt_w = mt_w / (np.pi * self.A)
                        else:
                            mt_w = 0.0
                        w[ib, jb, ic * n : (ic + 1) * n, jc * n : (jc + 1) * n] = mt_w + np.diag(
                            unit
                            * (
                                s(b, bp) * s(c, cp)
                                + 0.5 * (s(b, cp) * s(bp, c) + s(bp, cp) * s(b, c))
                            )
                        )
        return v0, w

    def build_residual_cov(self, theta, noisy_templates=None, **kwargs):
        """Covariance of ``tau - rho @ theta`` at ``theta``; see ``residual_cov_terms``."""
        v0, w = self.residual_cov_terms(noisy_templates, **kwargs)
        return residual_cov(theta, v0, w)

    # ------------------------------------------------------------------
    # Per-component interface of the tau covariance
    # ------------------------------------------------------------------
    @staticmethod
    def _tau_stats(component):
        return ("g", component[0]), ("g", component[1])

    def _compute_comp(self, component, **kwargs):
        return self.cov_block(*self._tau_stats(component), **kwargs)

    def compute_00_comp(self, **kwargs):
        """Compute the auto-covariance block for ``tau_0``."""
        return self._compute_comp("00", **kwargs)

    def compute_02_comp(self, **kwargs):
        """Compute the cross-covariance block for ``(tau_0, tau_2)``."""
        return self._compute_comp("02", **kwargs)

    def compute_05_comp(self, **kwargs):
        """Compute the cross-covariance block for ``(tau_0, tau_5)``."""
        return self._compute_comp("05", **kwargs)

    def compute_25_comp(self, **kwargs):
        """Compute the cross-covariance block for ``(tau_2, tau_5)``."""
        return self._compute_comp("25", **kwargs)

    def compute_22_comp(self, **kwargs):
        """Compute the auto-covariance block for ``tau_2``."""
        return self._compute_comp("22", **kwargs)

    def compute_55_comp(self, **kwargs):
        """Compute the auto-covariance block for ``tau_5``."""
        return self._compute_comp("55", **kwargs)

    def compute_sn(self, component, **kwargs):
        """
        Compute the shot-noise covariance block of the tau pair ``component``.

        TreeCorr's pair-weighted shot noise of ``tau_0``, scaled by the zero-lag
        covariance of the two star fields on their shared positions.
        """
        return self._sn(*self._tau_stats(component), **kwargs)

    def compute_mt(self, component, **kwargs):
        """
        Compute the mixed-term (galaxy shape noise x rho + star noise x xi_+)
        covariance block of the tau pair ``component``.
        """
        return self._mt(*self._tau_stats(component), **kwargs)

    def compute_cv_rho_plus(self, component, **kwargs):
        """Compute the ``xi_+ * rho_+`` cosmic-variance block of the tau pair ``component``."""
        rho = self._corr[_key(component[0], component[1])]
        return self._compute_cv_plus(self.xi_plus_itp, rho.p, **kwargs)

    def compute_cv_tau_plus(self, component, **kwargs):
        """Compute the ``tau_+ * tau_+`` cosmic-variance block of the tau pair ``component``."""
        return self._compute_cv_plus(
            self._corr[("g", component[0])].p, self._corr[("g", component[1])].p, **kwargs
        )

    def compute_cv_minus(self, component, **kwargs):
        """
        Compute the ``xi_- * rho_- + tau_- * tau_-`` cosmic-variance block of the
        tau pair ``component``.
        """
        rho = self._corr[_key(component[0], component[1])]
        return self._compute_cv_minus(
            self._corr[("g", component[0])].m, self._corr[("g", component[1])].m, **kwargs
        ) + self._compute_cv_minus(self.xi_minus_itp, rho.m, **kwargs)

    # ------------------------------------------------------------------
    # Quadratures
    # ------------------------------------------------------------------
    def _radial_grid(self, kwargs):
        nbin_rad = kwargs.get("nbin_rad", 300)
        return np.geomspace(1e-2, 1000.0, nbin_rad)

    def _compute_cv_plus(self, f1_itp, f2_itp, **kwargs):
        nbin_ang = kwargs.get("nbin_ang", 129)
        phi_angle = np.linspace(0.0, np.pi, nbin_ang)
        phi_radius = self._radial_grid(kwargs)

        r = phi_radius[None, :, None]
        b = self.bins[:, None, None]
        c = np.cos(phi_angle)[None, None, :]

        ym = np.sqrt(np.maximum(r**2 + b**2 - 2.0 * r * b * c, 0.0))
        yp = np.sqrt(np.maximum(r**2 + b**2 + 2.0 * r * b * c, 0.0))

        I1_m = integrate.simpson(f1_itp(ym), x=phi_angle, axis=-1)
        I1_p = integrate.simpson(f1_itp(yp), x=phi_angle, axis=-1)
        I2_m = integrate.simpson(f2_itp(ym), x=phi_angle, axis=-1)
        I2_p = integrate.simpson(f2_itp(yp), x=phi_angle, axis=-1)

        integrand = (
            0.5
            * (I1_m[:, None, :] * I2_p[None, :, :] + I1_p[:, None, :] * I2_m[None, :, :])
            * phi_radius[None, None, :]
        )
        return integrate.simpson(integrand, x=phi_radius, axis=-1) / (np.pi * self.A)

    def _compute_cv_minus(self, f1_itp, f2_itp, **kwargs):
        """
        The xi_- cosmic-variance integral of two correlation functions.

        Uses rotational invariance of the outer ``varphi`` integral (exact factor
        ``2*pi`` at ``varphi = 0``).
        """
        nbin_ang = kwargs.get("nbin_ang", 129)
        phi_angle = np.linspace(0.0, 2.0 * np.pi, nbin_ang)
        phi_radius = self._radial_grid(kwargs)

        r = phi_radius[None, :, None]
        b = self.bins[:, None, None]
        c = np.cos(phi_angle)[None, None, :]
        s = np.sin(phi_angle)[None, None, :]

        ax, ay = r - b * c, -b * s
        bx, by = r + b * c, +b * s
        na = np.sqrt(ax**2 + ay**2)
        pa = np.arctan2(ay, ax)
        nb = np.sqrt(bx**2 + by**2)
        pb = np.arctan2(by, bx)

        f1_c = integrate.simpson(f1_itp(na) * np.cos(4.0 * pa), x=phi_angle, axis=-1)
        f1_s = integrate.simpson(f1_itp(na) * np.sin(4.0 * pa), x=phi_angle, axis=-1)
        f2_c = integrate.simpson(f2_itp(nb) * np.cos(4.0 * pb), x=phi_angle, axis=-1)
        f2_s = integrate.simpson(f2_itp(nb) * np.sin(4.0 * pb), x=phi_angle, axis=-1)

        ang = 0.5 * (
            f1_c[:, None, :] * f2_c[None, :, :]
            + f2_c[:, None, :] * f1_c[None, :, :]
            + f1_s[:, None, :] * f2_s[None, :, :]
            + f2_s[:, None, :] * f1_s[None, :, :]
        )
        return integrate.simpson(
            ang * phi_radius[None, None, :], x=phi_radius, axis=-1
        ) / (4.0 * np.pi * self.A)


def residual_cov(theta, v0, w):
    """``V(theta) = v0 + sum_bb' theta_b theta_b' w[b, b']`` (``CovTauTh.residual_cov_terms``)."""
    theta = np.asarray(theta, dtype=float)
    return v0 + np.einsum("i,j,ijab->ab", theta, theta, w)


def fit_leakage(design, tau, v0, w=None):
    """
    Least-squares fit of ``tau = design @ theta`` with the residual covariance ``V(theta)``.

    Minimises ``chi2(theta) = r^T V(theta)^-1 r`` with ``r = tau - design @ theta``
    and ``V(theta) = v0 + sum_bb' theta_b theta_b' w[b, b']`` re-evaluated at every
    step, so the noise of the rho templates is weighted and propagated like the
    noise of tau. With ``w=None`` this is generalised least squares with the fixed
    covariance ``v0``.

    Parameters
    ----------
    design : numpy.ndarray, shape ``(ndata, nparam)``
        The rho templates (``PSFErrorFit.build_rho_matrix``).
    tau : numpy.ndarray, shape ``(ndata,)``
        The tau data vector (``PSFErrorFit.build_tau_vec``).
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
    nparam = design.shape[1]
    w_full = np.zeros((nparam, nparam) + v0.shape)
    if w is not None:
        w_full[: w.shape[0], : w.shape[1]] = w
    w = w_full

    v0_inv_x = np.linalg.solve(v0, design)
    fisher = design.T @ v0_inv_x
    theta_gls = np.linalg.solve(fisher, v0_inv_x.T @ tau)
    scale = np.sqrt(np.diag(np.linalg.inv(fisher)))

    def objective(u):
        theta = u * scale
        r = tau - design @ theta
        v_inv_r = np.linalg.solve(residual_cov(theta, v0, w), r)
        dv = 2.0 * np.einsum("j,ijab->iab", theta, w)
        grad = -2.0 * design.T @ v_inv_r - np.einsum("a,iab,b->i", v_inv_r, dv, v_inv_r)
        return float(r @ v_inv_r), grad * scale

    best = optimize.minimize(
        objective, theta_gls / scale, jac=True, method="BFGS", options={"gtol": 1e-9}
    )
    step = 1e-4
    hessian = np.column_stack(
        [
            (objective(best.x + step * e)[1] - objective(best.x - step * e)[1]) / (2 * step)
            for e in np.eye(nparam)
        ]
    )
    hessian = 0.5 * (hessian + hessian.T)
    theta = best.x * scale
    cov = 2.0 * np.linalg.inv(hessian) * scale[:, None] * scale[None, :]
    return {
        "theta": theta,
        "cov": cov,
        "sigma": np.sqrt(np.diag(cov)),
        "chi2": float(best.fun),
        "dof": tau.size - nparam,
        "residual_cov": residual_cov(theta, v0, w),
        "theta_gls": theta_gls,
    }
