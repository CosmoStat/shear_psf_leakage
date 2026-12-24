"""Rho statistics with pairs left out of the fits, against refits without the two stars."""

import numpy as np
import pytest
import treecorr

from shear_psf_leakage.left_out import ExposureFit
from shear_psf_leakage.rho_tau_stat import RhoStat, same_chip_factor

CONFIG = {
    "nbins": 4,
    "min_sep": 0.5,
    "max_sep": 9.0,
    "sep_units": "arcmin",
    "bin_slop": 0,
    "angle_slop": 0,
    "num_threads": 1,
    "var_method": "jackknife",
}
SCALE = {"sigma": 4e-3, "length": 3.0, "noise": 6e-3}


def _kernel(a, b):
    r = np.linalg.norm(a[:, None] - b[None], axis=-1)
    return SCALE["sigma"] ** 2 * np.exp(-r / SCALE["length"])


def _survey(n=14, seed=3):
    """Three exposures of one crowded field; half the objects are in all three."""
    rng = np.random.default_rng(seed)
    dec0, objects = 55.0, rng.uniform(-3, 3, (n, 2))
    fits, cat = {}, {
        k: [] for k in ("RA", "Dec", "exp", "y", "one", "star", "T")
    }
    n_row = 0
    for e in range(3):
        xy = objects.copy()
        xy[n // 2 :] = rng.uniform(-3, 3, (n - n // 2, 2))
        order = rng.permutation(n)
        xy = xy[order]
        y = np.linalg.cholesky(
            _kernel(xy, xy) + 1e-12 * np.eye(n)
        ) @ rng.normal(size=(n, 3)) + rng.normal(0, SCALE["noise"], (n, 3))
        P = np.linalg.inv(_kernel(xy, xy) + SCALE["noise"] ** 2 * np.eye(n))
        u = (P @ y).T
        dec = dec0 + xy[:, 1] / 60
        ra = 150 + xy[:, 0] / 60 / np.cos(np.radians(dec))
        # one fitted star of each exposure has no measured moments
        row = np.arange(n_row, n_row + n)
        fits[e] = ExposureFit(
            ra, dec, np.where(row % n == 7, -1, row), P[None], u
        )
        n_row += n
        values = dict(RA=ra, Dec=dec, exp=np.full(n, e), y=y, T=0.4 + y[:, 2])
        values["one"] = u.T / np.diag(P)[:, None]
        values["star"] = y[:, :2] + 0.01
        for k in values:
            cat[k].append(values[k])
    cat = {k: np.concatenate(v) for k, v in cat.items()}
    table = {"RA": cat["RA"], "Dec": cat["Dec"], "HSM_T_STAR": cat["T"]}
    table["HSM_T_PSF"] = cat["T"] - cat["one"][:, 2]
    for c in (0, 1):
        table[f"HSM_G{c + 1}_STAR"] = cat["star"][:, c]
        table[f"HSM_G{c + 1}_PSF"] = cat["star"][:, c] - cat["one"][:, c]
    return table, cat, fits, np.arange(n_row) % n != 7


def _refit(fits, cat, e, star, others):
    """Residual of ``star`` against a fit of exposure e without ``others``."""
    rows = np.flatnonzero(cat["exp"] == e)
    f = fits[e]
    xy = np.column_stack(
        [(f.ra - 150) * 60 * np.cos(np.radians(f.dec)), (f.dec - 55) * 60]
    )
    keep = ~np.isin(rows, others)
    K = _kernel(xy, xy)
    s = np.flatnonzero(rows == star)[0]
    C = K[np.ix_(keep, keep)] + SCALE["noise"] ** 2 * np.eye(keep.sum())
    return cat["y"][star] - K[s, keep] @ np.linalg.solve(
        C, cat["y"][rows[keep]]
    )


def _by_refits(table, cat, fits, use, w1, w2, chip=None, factor=None):
    """rho_0 to rho_5 pair by pair, TreeCorr correlating the two stars of each."""
    ra, dec, exp = table["RA"], table["Dec"], cat["exp"]
    # starting threads for catalogues of one star would dominate the time
    treecorr.set_max_omp_threads(1)
    sums = np.zeros((6, 2, CONFIG["nbins"]))
    norm = np.zeros(CONFIG["nbins"])

    def objects(i):
        d = np.hypot((ra - ra[i]) * np.cos(np.radians(dec[i])), dec - dec[i])
        return np.flatnonzero(d * 3600 < 1.5)

    star = cat["star"]
    for i in np.flatnonzero(use):
        for j in np.flatnonzero(use):
            d = np.hypot(
                (ra[j] - ra[i]) * np.cos(np.radians(dec[i])), dec[j] - dec[i]
            )
            if d * 60 > 9.1 or j in objects(i):
                continue
            same = chip is not None and chip[i] == chip[j]
            times = factor[i] if same else 1.0
            out = np.concatenate([objects(i), objects(j)])
            fields = []
            for s in (i, j):
                r = _refit(fits, cat, exp[s], s, out)
                fields.append(
                    dict(
                        p=star[s] - r[:2],
                        e=r[:2],
                        w=star[s] * r[2] / cat["T"][s],
                    )
                )
            for q, (x, y) in enumerate(("pp", "ee", "ep", "ww", "ew", "pw")):
                g = treecorr.GGCorrelation(CONFIG, var_method="shot")
                a, b = (
                    treecorr.Catalog(
                        ra=[ra[s]],
                        dec=[dec[s]],
                        g1=[v[0]],
                        g2=[v[1]],
                        w=[wt[s]],
                        ra_units="deg",
                        dec_units="deg",
                    )
                    for s, v, wt in (
                        (i, fields[0][x], w1),
                        (j, fields[1][y], w2),
                    )
                )
                g.process_cross(a, b)
                sums[q] += times * np.array([g.xip, g.xim])
                if q == 0:
                    norm += times * g.weight
    treecorr.set_max_omp_threads(None)
    return sums / norm


@pytest.fixture(scope="module")
def refits():
    table, cat, fits, use = _survey()
    w1, w2 = np.random.default_rng(1).uniform(0.5, 1.5, (2, len(use)))
    return (
        table,
        cat,
        fits,
        use,
        w1,
        w2,
        _by_refits(table, cat, fits, use, w1, w2),
    )


@pytest.mark.parametrize("processes", [1, 2])
def test_pairs_out_equal_refits(tmp_path, refits, processes):
    table, cat, fits, use, w1, w2, truth = refits

    rho = RhoStat(output=str(tmp_path), treecorr_config=CONFIG)
    rho.catalogs._params["patch_number"] = 4
    kwargs = dict(mask=use, exposure=cat["exp"])
    rho.build_cat_to_compute_rho(table, "a", star_weights=w1, **kwargs)
    centers = rho.catalogs.get_cat("psf_a").patch_centers
    rho.build_cat_to_compute_rho(
        table, "b", star_weights=w2, patch_centers=centers, **kwargs
    )
    rho.compute_rho_stats("a", "one.fits", second_catalog_id="b")
    one = np.array(
        [[rho.rho_stats[f"rho_{q}_{s}"] for s in "pm"] for q in range(6)]
    )
    rho.compute_rho_stats(
        "a",
        "pair.fits",
        second_catalog_id="b",
        load_fit=fits.__getitem__,
        processes=processes,
    )
    pair = np.array(
        [[rho.rho_stats[f"rho_{q}_{s}"] for s in "pm"] for q in range(6)]
    )
    np.testing.assert_allclose(pair, truth, rtol=1e-3, atol=1e-10)

    # the errors are those of a jackknife of the refits
    patch = np.full(len(use), -1)
    patch[use] = rho.catalogs.get_cat("psf_a").patch
    drop = np.array(
        [
            _by_refits(table, cat, fits, use & (patch != k), w1, w2)
            for k in range(4)
        ]
    )
    var = 3 / 4 * ((drop - drop.mean(0)) ** 2).sum(0)
    got = np.array(
        [[rho.rho_stats[f"varrho_{q}_{s}"] for s in "pm"] for q in range(6)]
    )
    np.testing.assert_allclose(got, var, rtol=1e-2)
    assert (
        np.abs(one - truth)[1, 0].max() > 100 * np.abs(pair - truth)[1, 0].max()
    )


def test_pairs_out_with_same_chip_pairs_made_up_for(tmp_path, refits):
    """Pairs on one chip count more often in the correlation and in its correction alike."""
    table, cat, fits, use, w1, w2, _ = refits
    chip = 2 * cat["exp"] + (table["RA"] > 150)
    factor = np.ones(len(use))
    factor[use] = same_chip_factor(chip[use], w1[use], w2[use])
    assert factor.max() > 1.1
    truth = _by_refits(table, cat, fits, use, w1, w2, chip, factor)
    rho = RhoStat(output=str(tmp_path), treecorr_config=CONFIG)
    rho.catalogs._params["patch_number"] = 4
    kwargs = dict(mask=use, exposure=cat["exp"])
    rho.build_cat_to_compute_rho(table, "a", star_weights=w1, **kwargs)
    centers = rho.catalogs.get_cat("psf_a").patch_centers
    rho.build_cat_to_compute_rho(
        table, "b", star_weights=w2, patch_centers=centers, **kwargs
    )
    rho.compute_rho_stats(
        "a",
        "chips.fits",
        second_catalog_id="b",
        load_fit=fits.__getitem__,
        chip=chip[use],
    )
    got = np.array(
        [[rho.rho_stats[f"rho_{q}_{s}"] for s in "pm"] for q in range(6)]
    )
    np.testing.assert_allclose(got, truth, rtol=2e-3, atol=1e-10)
