"""
Semi-analytical Gaussian covariance of the tau statistics used to propagate
PSF systematics into weak-lensing two-point correlations.

The three PSF star fields are:
- ``"0"``: PSF model ellipticity ``p``, paired with galaxies in ``tau_0 = <e_gal, p>``
- ``"2"``: PSF ellipticity residual ``de = e_star - p``, in ``tau_2 = <e_gal, de>``
- ``"5"``: PSF size-residual spin-2 field ``q = e_star * (T_star - T_PSF) / T_star``,
  in ``tau_5 = <e_gal, q>``

Covariance blocks are indexed by pairs of these labels: ``"00"``, ``"22"``, ``"55"``
for the auto-covariances of ``tau_0``, ``tau_2``, ``tau_5``, and ``"02"``, ``"05"``,
``"25"`` for the cross-covariances ``Cov(tau_0, tau_2)``, ``Cov(tau_0, tau_5)``,
and ``Cov(tau_2, tau_5)``.

Author: Sacha Guerrini
"""

import os
from functools import cached_property

import healpy as hp
import numpy as np
import scipy.integrate as integrate
import treecorr
from astropy.io import fits


def _make_interp(bins, values, extrap_small=True):
    """Build a piecewise-linear interpolator over ``bins``.

    Holds ``values[0]`` below ``min(bins)`` when ``extrap_small=True`` (else
    ``0``), and returns ``0`` above ``max(bins)``.
    """
    bins = np.asarray(bins, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(bins)
    bins, values = bins[order], values[order]
    left = float(values[0]) if extrap_small else 0.0
    return lambda x: np.interp(x, bins, values, left=left, right=0.0)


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
            - ``footprint_nest`` : bool or None, ordering passed to ``healpy.read_map`` when
              ``footprint_mask`` is a FITS path (default ``None``: read native ordering, since
              total area is invariant to RING vs NESTED).
            - ``nside`` : int, HEALPix nside for fallback ``get_area`` (default 4096).
            - ``center_stars`` : bool, mean-subtract star fields ``p``, ``de``, ``q`` before
              computing variances, shot noise, and ``rho`` interpolators
              (default ``False``, matching ``TauStat``'s uncentred star fields).
            - ``xi_plus``, ``xi_minus`` : callable or ``(theta_arcmin, xi)`` tuple giving the
              galaxy shear correlation functions (e.g. fiducial theory). Required by default
              so blinded catalogues are never correlated galaxy-galaxy; pass
              ``use_data_xi_pm=True`` to measure ``xi_pm`` directly from the galaxy catalogue
              on unblinded or mock data.
            - ``use_data_xi_pm`` : bool, measure ``xi_plus``/``xi_minus`` directly from the
              galaxy catalogue when omitted (default ``False``, blind-safe).
            - ``extrap_small`` : bool, hold ``rho``/``xi`` constant below the smallest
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
                    footprint_mask, nest=kwargs.get("footprint_nest", None)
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

        # Interpolate the rho statistics (one TreeCorr pass per pair of catalogues)
        self._gg_cache = {}
        corr_specs = [
            ("rho_0", self.psf, self.psf, False),
            ("rho_1", self.psf_error, self.psf_error, False),
            ("rho_2", self.psf, self.psf_error, False),
            ("rho_3", self.size_error, self.size_error, True),
            ("rho_4", self.psf_error, self.size_error, True),
            ("rho_5", self.psf, self.size_error, True),
        ]
        for name, c1, c2, needs_eta in corr_specs:
            if needs_eta and not self.use_eta:
                setattr(self, f"{name}_p_itp", None)
                setattr(self, f"{name}_m_itp", None)
            else:
                setattr(self, f"{name}_p_itp", self.build_interpolator(c1, c2, type="plus"))
                setattr(self, f"{name}_m_itp", self.build_interpolator(c1, c2, type="minus"))

        self.rho_stats = kwargs.get("rho_stats", None)
        self.tau_stats = kwargs.get("tau_stats", None)
        self.xi_plus = kwargs.get("xi_plus", None)
        self.xi_minus = kwargs.get("xi_minus", None)
        self.use_data_xi_pm = bool(kwargs.get("use_data_xi_pm", False))

        # Blind-safe by default: require precomputed/theory xi_plus and xi_minus unless
        # use_data_xi_pm=True is explicitly passed for an unblinded or mock catalogue.
        if (self.xi_plus is None or self.xi_minus is None) and not self.use_data_xi_pm:
            raise ValueError(
                "CovTauTh refuses to measure galaxy-galaxy xi_pm from the data by default "
                "to protect blinded catalogues. Supply precomputed/theory xi_plus and "
                "xi_minus, or pass use_data_xi_pm=True explicitly for unblinded/mock catalogues."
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

        rho_itps = {
            "00": ({"p": self.rho_0_p_itp, "m": self.rho_0_m_itp}, self.sigma_00),
            "22": ({"p": self.rho_1_p_itp, "m": self.rho_1_m_itp}, self.sigma_22),
            "55": ({"p": self.rho_3_p_itp, "m": self.rho_3_m_itp}, self.sigma_55),
            "02": ({"p": self.rho_2_p_itp, "m": self.rho_2_m_itp}, self.sigma_02),
            "05": ({"p": self.rho_5_p_itp, "m": self.rho_5_m_itp}, self.sigma_05),
            "25": ({"p": self.rho_4_p_itp, "m": self.rho_4_m_itp}, self.sigma_25),
        }
        self._sn_cache = {}
        self.component_dict = {
            key: {
                "bc": rho_itp,
                "sigma_bc": sigma_bc,
                "diag_pair": (key[0] * 2, key[1] * 2),
            }
            for key, (rho_itp, sigma_bc) in rho_itps.items()
        }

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
    def get_area_from_mask(footprint_mask, nest=None):
        """
        Compute the survey footprint area in deg^2 from a HEALPix mask.

        Reads FITS files in their native ordering and dtype by default (total
        area is invariant to RING vs NESTED, and keeping uint8 nside=4096 masks
        native avoids a 1.6 GB float64 allocation). Binary/integer masks count
        pixels with ``m > 0``; floating-point masks in ``[0, 1]`` sum their
        pixel weights, ignoring non-finite and ``hp.UNSEEN`` (negative) values.

        Parameters
        ----------
        footprint_mask : str, os.PathLike or 1D numpy.ndarray
            Path to a HEALPix mask FITS file or an already-loaded 1D mask array.
        nest : bool or None, optional
            Passed to ``healpy.read_map`` when ``footprint_mask`` is a path
            (default ``None``: preserve the file's native ordering).

        Returns
        -------
        float
            Footprint area in deg^2.
        """
        if isinstance(footprint_mask, (str, os.PathLike)):
            m = hp.read_map(str(footprint_mask), nest=nest, dtype=None)
        else:
            m = np.asarray(footprint_mask)
        nside = hp.npix2nside(len(m))
        valid = m[np.isfinite(m) & (m > 0)]
        if valid.dtype.kind == "f" and valid.size and float(valid.max()) <= 1.0:
            eff_pixels = float(valid.sum())
        else:
            eff_pixels = float(valid.size)
        return eff_pixels * hp.nside2pixarea(nside, degrees=True)

    def get_area(self, cat_gal, nside):
        """
        Compute the occupied area of the galaxy catalogue in deg^2 using HEALPix.

        For sparse samples (e.g. tomographic bins), prefer passing ``footprint_mask``
        or ``area`` to ``__init__`` so empty pixels do not bias the area low.
        """
        keep = np.asarray(cat_gal[self._params["w_col"]]) != 0
        ra = np.asarray(cat_gal[self._params["ra_col"]])[keep]
        dec = np.asarray(cat_gal[self._params["dec_col"]])[keep]
        pix = hp.ang2pix(nside, ra, dec, lonlat=True)
        return float(np.unique(pix).size * hp.nside2pixarea(nside, degrees=True))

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
        Build a piecewise-linear interpolator for the two-point correlation of
        ``cat_1`` and ``cat_2`` over ``[0.08', 1000']`` (cached per catalogue pair
        so ``plus`` and ``minus`` share a single TreeCorr pass).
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

    def build_cov(self, **kwargs):
        """
        Compute the full semi-analytical covariance matrix of the tau statistics.

        Keyword Arguments
        -----------------
        theta : sequence of float, optional
            Leakage coefficients ``(alpha, beta, eta)``, or ``(alpha, beta)`` when
            ``use_eta`` is ``False``. With them, the covariance includes the
            ``tau * tau`` cosmic-variance term of Wick's theorem, evaluated at the
            noise-free ``tau = rho @ theta``. That is the scatter of tau itself between
            skies with different PSF fields. The default ``None`` leaves the term out,
            as the leakage fit requires: tau and rho share one PSF field, and the term
            cancels in the residual ``tau - rho @ theta``.
        subtract_galaxy_mean : bool, optional
            Covariance of tau measured with galaxies whose mean ellipticity is
            subtracted, as ``TauStat`` measures it (default ``True``). ``False`` gives
            that of galaxies as they are. A leakage fit with a free constant per
            ellipticity component gives the same result with either.
        compute_minus : bool, optional
            Include the ``minus`` part of the cosmic variance (default ``True``).
        include_star_mt : bool, optional
            Include the star-side mixed term ``sigma_bc / (pi A n_star) * int xi_+``
            (default ``True``).
        include_cross_sn : bool, optional
            Include cross-statistic shot noise on the off-diagonal blocks
            ``Cov(tau_0, tau_2)`` (``"02"``), ``Cov(tau_0, tau_5)`` (``"05"``),
            and ``Cov(tau_2, tau_5)`` (``"25"``) (default ``True``).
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
        cov_00 = self.compute_00_comp(**kwargs)
        cov_02 = self.compute_02_comp(**kwargs)
        cov_22 = self.compute_22_comp(**kwargs)
        if self.use_eta:
            cov_05 = self.compute_05_comp(**kwargs)
            cov_25 = self.compute_25_comp(**kwargs)
            cov_55 = self.compute_55_comp(**kwargs)
            return np.block(
                [
                    [cov_00, cov_02, cov_05],
                    [cov_02.T, cov_22, cov_25],
                    [cov_05.T, cov_25.T, cov_55],
                ]
            )
        return np.block([[cov_00, cov_02], [cov_02.T, cov_22]])

    def _compute_comp(self, component, **kwargs):
        cov = (
            self.compute_sn(component, **kwargs)
            + self.compute_mt(component, **kwargs)
            + self.compute_cv_rho_plus(component, **kwargs)
        )
        if kwargs.get("theta") is not None:
            cov = cov + self.compute_cv_tau(component, **kwargs)
        if kwargs.get("compute_minus", True):
            cov = cov + self.compute_cv_minus(component, **kwargs)
        if kwargs.get("subtract_galaxy_mean", True):
            cov = cov - self.compute_galaxy_mean(component)
        if component in ("00", "22", "55"):
            cov = 0.5 * (cov + cov.T)
        return cov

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

    def _compute_diag_sn(self, component):
        if component in self._sn_cache:
            return self._sn_cache[component]
        gg_kwargs = dict(
            nbins=self.treecorr_config["nbins"],
            min_sep=self.treecorr_config["min_sep"],
            max_sep=self.treecorr_config["max_sep"],
            sep_units=self.treecorr_config["sep_units"],
        )
        if self._num_threads is not None:
            gg_kwargs["num_threads"] = self._num_threads
        tau = treecorr.GGCorrelation(**gg_kwargs)
        star_cat = {"00": self.psf, "22": self.psf_error, "55": self.size_error}[
            component
        ]
        tau.process(self.gal, star_cat)
        n = len(self.bins)
        sn = tau.cov[:n, :n].copy()
        self._sn_cache[component] = sn
        return sn

    def compute_sn(self, component, **kwargs):
        """
        Compute the shot-noise covariance block for ``component``.

        For auto-covariance blocks (``"00"`` for ``tau_0``, ``"22"`` for ``tau_2``,
        ``"55"`` for ``tau_5``), this is TreeCorr's pair-weighted shot noise.
        For cross-covariance blocks (``"02"`` for ``(tau_0, tau_2)``, ``"05"`` for
        ``(tau_0, tau_5)``, ``"25"`` for ``(tau_2, tau_5)``) on shared star
        positions, it scales the geometric mean of the diagonal shot noises by
        the zero-lag correlation coefficient of the two PSF star fields.
        """
        assert component in self.component_dict.keys(), (
            "The component must be in the following list: %s"
            % self.component_dict.keys()
        )

        if component in ("00", "22", "55"):
            return self._compute_diag_sn(component)

        if not kwargs.get("include_cross_sn", True):
            return np.zeros((len(self.bins), len(self.bins)))

        ka, kb = self.component_dict[component]["diag_pair"]
        sn_a = self._compute_diag_sn(ka)
        sn_b = self._compute_diag_sn(kb)
        sig_ab = self.component_dict[component]["sigma_bc"]
        sig_aa = self.component_dict[ka]["sigma_bc"]
        sig_bb = self.component_dict[kb]["sigma_bc"]
        denom = np.sqrt(max(sig_aa * sig_bb, 0.0))
        if denom == 0.0:
            return np.zeros((len(self.bins), len(self.bins)))
        corr = sig_ab / denom
        return corr * np.diag(np.sqrt(np.diag(sn_a) * np.diag(sn_b)))

    def compute_mt(self, component, **kwargs):
        """
        Compute the mixed-term (galaxy shape noise x rho + star noise x xi_+)
        covariance block for ``component``.
        """
        assert component in self.component_dict.keys(), (
            "The component must be in the following list: %s"
            % self.component_dict.keys()
        )
        correlator_bc = self.component_dict[component]["bc"]
        sigma_bc = self.component_dict[component].get("sigma_bc", None)
        include_star_mt = kwargs.get("include_star_mt", True)
        nbin_ang = kwargs.get("nbin_ang", 129)

        interpolator_rho = correlator_bc["p"]
        phi = np.linspace(0.0, np.pi, nbin_ang)
        bi = self.bins[:, None, None]
        bj = self.bins[None, :, None]
        y = np.sqrt(
            np.maximum(bi**2 + bj**2 - 2.0 * bi * bj * np.cos(phi[None, None, :]), 0.0)
        )

        mt = (
            integrate.simpson(interpolator_rho(y), x=phi, axis=-1)
            * self.sigma_e
            / (np.pi * self.A * self.n_e)
        )
        if include_star_mt and sigma_bc is not None and sigma_bc != 0.0:
            mt = mt + (
                integrate.simpson(self.xi_plus_itp(y), x=phi, axis=-1)
                * sigma_bc
                / (np.pi * self.A * self.n_star)
            )
        return mt

    @cached_property
    def _constant_shape(self):
        """``xi_+`` with each star field of galaxies of ellipticity (1, 0) and (0, 1), by
        field label: what tau gains per unit of the galaxies' mean ellipticity."""
        gal = treecorr.Catalog(
            ra=self.gal.ra,
            dec=self.gal.dec,
            w=self.gal.w,
            g1=np.ones_like(self.gal.g1),
            g2=np.zeros_like(self.gal.g1),
            ra_units="rad",
            dec_units="rad",
        )
        stars = {"0": self.psf, "2": self.psf_error}
        if self.use_eta:
            stars["5"] = self.size_error
        config = {
            k: self.treecorr_config[k]
            for k in ("nbins", "min_sep", "max_sep", "sep_units")
        }
        if self._num_threads is not None:
            config["num_threads"] = self._num_threads
        out = {}
        for label, star in stars.items():
            gg = treecorr.GGCorrelation(config)
            gg.process(gal, star)
            out[label] = np.array([gg.xip, -gg.xip_im])
        return out

    @staticmethod
    def _mean_over_disc(xi, area):
        """Mean of ``xi`` over all pairs of points in a disc of ``area`` (arcmin^2)."""
        x = np.linspace(0.0, 1.0, 20001)
        pairs = 16.0 / np.pi * x * (np.arccos(x) - x * np.sqrt(1.0 - x**2))
        return integrate.simpson(pairs * xi(2.0 * np.sqrt(area / np.pi) * x), x=x)

    def compute_galaxy_mean(self, component):
        """
        Compute what subtracting the galaxies' mean ellipticity takes out of ``component``.

        Subtracting the mean ``m`` changes ``tau_b`` by ``-m . U_b``, with ``U_b`` the
        correlation of a constant ellipticity with the star field ``b``. The part of
        ``tau_b`` that varies with ``m`` is ``m . U_b`` itself, so the covariance loses
        ``var(m) U_b . U_c``. ``var(m)``, per component, is the galaxies' shape noise
        ``sigma_e / (n_e A)`` plus half the mean of ``xi_+`` over the pairs of the
        survey, taken as a disc of area ``A``.
        """
        variance = self.sigma_e / (self.n_e * self.A) + 0.5 * self._mean_over_disc(
            self.xi_plus_itp, self.A
        )
        b, c = (self._constant_shape[label] for label in component)
        return variance * b.T @ c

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

    def compute_cv_rho_plus(self, component, **kwargs):
        """
        Compute the ``xi_+ * rho_+`` cosmic-variance block for ``component``.
        """
        assert component in self.component_dict.keys(), (
            "The component must be in the following list: %s"
            % self.component_dict.keys()
        )
        rho = self.component_dict[component]["bc"]
        return self._compute_cv_plus(self.xi_plus_itp, rho["p"], **kwargs)

    @cached_property
    def _centered_stars(self):
        """The star catalogues with their mean ellipticities subtracted, by field label."""
        cats = {"0": self.psf, "2": self.psf_error}
        if self.use_eta:
            cats["5"] = self.size_error
        return {
            label: treecorr.Catalog(
                ra=cat.ra,
                dec=cat.dec,
                g1=cat.g1 - np.mean(cat.g1),
                g2=cat.g2 - np.mean(cat.g2),
                ra_units="rad",
                dec_units="rad",
            )
            for label, cat in cats.items()
        }

    def _leakage_tau(self, field, theta, type):
        """
        Noise-free ``tau_+`` or ``tau_-`` of mean-subtracted galaxies that carry the
        leakage ``theta``, against the star field ``field`` (``"0"``, ``"2"`` or ``"5"``).

        Subtracting the galaxies' mean removes the leakage of the stars' mean, so tau is
        ``rho @ theta`` of the mean-subtracted star fields.
        """
        stars = self._centered_stars
        assert len(theta) == len(stars), "theta needs one coefficient per star field"
        rho = [
            self.build_interpolator(*(stars[f] for f in sorted((field, b))), type=type)
            for b in stars
        ]
        return lambda x: sum(t * r(x) for t, r in zip(theta, rho))

    def compute_cv_tau(self, component, **kwargs):
        """
        Compute the ``tau * tau`` cosmic-variance block for ``component`` at the
        noise-free ``tau`` of the leakage coefficients ``theta``.
        """
        assert component in self.component_dict.keys(), (
            "The component must be in the following list: %s"
            % self.component_dict.keys()
        )
        plus, minus = (
            [self._leakage_tau(field, kwargs["theta"], sign) for field in component]
            for sign in ("plus", "minus")
        )
        cov = self._compute_cv_plus(*plus, **kwargs)
        if kwargs.get("compute_minus", True):
            cov = cov + self._compute_cv_minus(*minus, **kwargs)
        return cov

    def _compute_cv_minus(self, f1_itp, f2_itp, **kwargs):
        """
        Compute the ``minus`` cosmic-variance integral of two correlation functions.

        The integrand is ``f1(|psi_a|) f2(|psi_b|) cos 4(phi_a - phi_b)``, with
        ``psi_a = r - b_i``, ``psi_b = r + b_j`` and ``phi_a``, ``phi_b`` their polar
        angles, over the vector ``r`` and the directions of ``b_i`` and ``b_j``. Turning
        ``r``, ``b_i`` and ``b_j`` together turns ``phi_a`` and ``phi_b`` by the same
        angle and leaves the integrand unchanged, so the direction of ``r`` integrates
        to ``2*pi`` and is set to zero. The products ``cos * cos`` and ``sin * sin``
        into which the cosine expands do depend on that direction; only their sum does
        not (Schneider et al. 2002, Eq. 34).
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

    def compute_cv_minus(self, component, **kwargs):
        """
        Compute the ``xi_- * rho_-`` cosmic-variance block for ``component``.
        """
        assert component in self.component_dict.keys(), (
            "The component must be in the following list: %s"
            % self.component_dict.keys()
        )
        rho = self.component_dict[component]["bc"]
        return self._compute_cv_minus(self.xi_minus_itp, rho["m"], **kwargs)
