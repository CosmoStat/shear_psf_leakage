"""Rho statistics with both stars of every pair left out of the PSF fits.

A PSF model fitted to every star is best for the galaxies, but it follows the
noise of the stars it is judged on. Judging each star against the model without
that star is not enough for a two-point function: the noise of star j still
moves the model at star i, with the sign that turns rho_1 negative. Both sky
objects of a pair have to be out of both fits, in one exposure and in different
exposures.

For a fit that is linear in the stars this needs no refit. With C the covariance
the fit assumes for the stars' values y (model plus noise), P = C^-1 and u = P y,
the residual of star i with star i out is u_i / P_ii, and leaving star m out too
changes it by

    P_im (P_im u_i - P_ii u_m) / (P_ii (P_ii P_mm - P_im^2)).

A model fitted in two stages is covered from the stage P belongs to: what the
stars pass on through an earlier stage has to be measured with refits.

The star catalogue holds the model without each star, so ``RhoStat`` already
sums the one-star-out products over all pairs. ``add_pair_corrections`` adds, for
the pairs close enough to matter, the difference to the products with both
objects out. It adds to TreeCorr's sums per pair of jackknife patches, so
variances and covariances follow.

Author: Claude Opus 5.6 on behalf of Cail Daley
"""

import multiprocessing as mp
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

ARCMIN = np.pi / 180 / 60


@dataclass
class ExposureFit:
    """What the PSF fit of one exposure says about its own stars.

    Attributes
    ----------
    ra, dec : numpy.ndarray
        Sky positions of all n fitted stars [deg].
    row : numpy.ndarray
        Row of each fitted star in the star catalogue, -1 if it has none.
    P : numpy.ndarray
        Inverse of the covariance the fit assumes between the stars' values,
        noise included, per fitted component: shape (2 or 3, n, n), for e1, e2
        and the PSF size T, in the frame and units of the catalogue. A first
        axis of length 1 is shared by all components.
    u : numpy.ndarray
        P times the stars' values, shape (2 or 3, n). Without the size
        component the size terms are left as they are.
    """

    ra: np.ndarray
    dec: np.ndarray
    row: np.ndarray
    P: np.ndarray
    u: np.ndarray


def left_out_shift(P, u, i, m):
    """Change of star i's left-out residual when star m is left out as well.

    Parameters
    ----------
    P, u : numpy.ndarray
        As in ``ExposureFit``.
    i, m : numpy.ndarray
        Pairs of fitted stars; zero is returned where m < 0 or m == i.

    Returns
    -------
    numpy.ndarray
        Shape (number of components, number of pairs).
    """
    shift = np.zeros((len(u), len(i)))
    k = np.flatnonzero((m >= 0) & (m != i))
    a, b = i[k], m[k]
    P_aa, P_bb, P_ab = P[:, a, a], P[:, b, b], P[:, a, b]
    shift[:, k] = (
        P_ab
        * (P_ab * u[:, a] - P_aa * u[:, b])
        / (P_aa * (P_aa * P_bb - P_ab**2))
    )
    return shift


def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )


def _towards(ra, dec, step):
    """exp(-2i phi), phi the direction of ``step`` at (ra, dec), from west to north."""
    ra, dec = np.radians(ra), np.radians(dec)
    west = np.column_stack([np.sin(ra), -np.cos(ra), np.zeros_like(ra)])
    north = np.column_stack(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]
    )
    z = (step * west).sum(1) + 1j * (step * north).sum(1)
    return (z.conj() / np.abs(z)) ** 2


class _Pairs:
    """Correction sums of one pair of exposures; shared with the worker processes."""

    def __init__(self, cat, load, legs, edges, reach, match):
        self.cat, self.load, self.legs, self.edges = cat, load, legs, edges
        self.reach, self.match, self.cache = reach, match, OrderedDict()

    def fit(self, key):
        """The fit, its catalogued stars and trees; the last few are kept."""
        if key not in self.cache:
            f = self.load(key)
            x = _unit(f.ra, f.dec)
            s = np.flatnonzero(f.row >= 0)
            s = s[self.cat["use"][f.row[s]]]
            self.cache[key] = f, x, s, cKDTree(x), cKDTree(x[s])
            if len(self.cache) > 16:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def fields(self, f, s, i, m):
        """Products' ingredients for stars s[i]: with one star out, and the change when m leaves."""
        row = f.row[s[i]]
        d = left_out_shift(f.P, f.u, s[i], m)
        d_e = d[0] + 1j * d[1]
        cat = self.cat
        size = cat["star"][row] / cat["T_star"][row]
        d_w = size * d[2] if len(d) > 2 else np.zeros_like(d_e)
        one = dict(p=cat["p"][row], e=cat["e"][row], w=cat["w"][row])
        return row, one, dict(p=-d_e, e=d_e, w=d_w)

    def __call__(self, keys):
        """Sums for the ordered star pairs (exposure a on leg 1, exposure b on leg 2) and the reverse."""
        a, b = keys
        fa, xa, sa, tree_a, near_a = self.fit(a)
        fb, xb, sb, tree_b, near_b = self.fit(b)
        t = near_a.sparse_distance_matrix(
            near_b, self.reach * ARCMIN, output_type="ndarray"
        )
        bins = np.digitize(t["v"] / ARCMIN, self.edges) - 1
        ok = (bins >= 0) & (bins < len(self.edges) - 1)
        i, j, bins = t["i"][ok], t["j"][ok], bins[ok]
        if a == b:
            ma, mb = sb[j], sa[i]
        else:
            # the fitted star of one exposure that is the other's sky object
            r = self.match / 60 * ARCMIN
            da, ma = tree_a.query(xb[sb], distance_upper_bound=r)
            db, mb = tree_b.query(xa[sa], distance_upper_bound=r)
            ma, mb = np.where(np.isfinite(da), ma, -1), np.where(
                np.isfinite(db), mb, -1
            )
            ma, mb = ma[j], mb[i]
            k = (ma >= 0) | (mb >= 0)
            i, j, bins, ma, mb = i[k], j[k], bins[k], ma[k], mb[k]
        if not len(i):
            return None
        row_a, one_a, d_a = self.fields(fa, sa, i, ma)
        row_b, one_b, d_b = self.fields(fb, sb, j, mb)
        step = xb[sb[j]] - xa[sa[i]]
        turn_a = _towards(fa.ra[sa[i]], fa.dec[sa[i]], step)
        turn_b = _towards(fb.ra[sb[j]], fb.dec[sb[j]], step)
        for d in (one_a, d_a):
            for name in d:
                d[name] = d[name] * turn_a
        for d in (one_b, d_b):
            for name in d:
                d[name] = d[name] * turn_b
        cat, n_bin = self.cat, len(self.edges) - 1
        legs = [(row_a, one_a, d_a, row_b, one_b, d_b)]
        if a != b:
            legs.append((row_b, one_b, d_b, row_a, one_a, d_a))
        out = []
        for r1, o1, d1, r2, o2, d2 in legs:
            patches, k = np.unique(
                cat["patch"][r1] * cat["n_patch"] + cat["patch"][r2],
                return_inverse=True,
            )
            k = k * n_bin + bins
            weight = cat["w1"][r1] * cat["w2"][r2]
            if "chip" in cat:
                same = cat["chip"][r1] == cat["chip"][r2]
                weight = weight * np.where(same, cat["same_chip"][r1], 1.0)
            sums = np.empty((len(self.legs), 2, len(patches), n_bin))
            for q, (x, y) in enumerate(self.legs):
                for s, conj in enumerate((np.conj, lambda v: v)):
                    change = d1[x] * conj(o2[y] + d2[y]) + o1[x] * conj(d2[y])
                    sums[q, s] = np.bincount(
                        k, weight * change.real, len(patches) * n_bin
                    ).reshape(-1, n_bin)
            out.append((patches, sums))
        return out


_WORK = None


def _work(keys):
    return _WORK(keys)


def add_pair_corrections(
    correlations,
    stars,
    weights,
    patch,
    exposure,
    load,
    reach=10.0,
    match=1.5,
    processes=1,
):
    """Turn one-star-out rho correlations into ones with both objects out of both fits.

    Parameters
    ----------
    correlations : dict
        Maps (first field, second field) to the processed
        ``treecorr.GGCorrelation`` of the one-star-out fields. The fields are
        "p" (model ellipticity), "e" (star minus model) and "w" (star
        ellipticity times relative size residual). Changed in place.
    stars : dict of numpy.ndarray
        Complex "p", "e", "w", "star" (measured ellipticity) and the measured
        size "T_star" of every catalogue row, for the model without that star;
        "use", the rows that were correlated. Optionally "chip" and "same_chip": pairs
        with one value of "chip" count "same_chip" times.
    weights : tuple of numpy.ndarray
        Weights of every catalogue row on the first and second leg.
    patch : numpy.ndarray
        Jackknife patch of every catalogue row.
    exposure : numpy.ndarray
        Exposure of every catalogue row.
    load : callable
        Returns the ``ExposureFit`` of an exposure.
    reach : float
        Separation up to which pairs are corrected [arcmin]. The change falls
        with the fit's covariance between the two stars.
    match : float
        Stars of different exposures closer than this are one object [arcsec].
        Must be below the smallest separation of the correlations.
    processes : int
        Number of worker processes.
    """
    global _WORK
    first = next(iter(correlations.values()))
    edges = np.append(first.left_edges, first.right_edges[-1])
    if match / 60 > edges[0]:
        raise ValueError(
            "pairs of one object fall inside the first separation bin: raise "
            "min_sep above the matching radius"
        )
    cat = dict(
        stars,
        w1=weights[0],
        w2=weights[1],
        patch=patch,
        n_patch=int(patch.max()) + 1,
    )
    use = np.flatnonzero(stars["use"])
    keys, which = np.unique(exposure[use], return_inverse=True)
    x = stars["xyz"][use]
    n = np.bincount(which)
    centre = np.column_stack([np.bincount(which, c) / n for c in x.T])
    radius = np.zeros(len(keys))
    np.maximum.at(radius, which, np.linalg.norm(x - centre[which], axis=1))
    near = cKDTree(centre).query_pairs(
        2 * radius.max() + reach * ARCMIN, output_type="ndarray"
    )
    gap = np.linalg.norm(centre[near[:, 0]] - centre[near[:, 1]], axis=1)
    near = near[gap < radius[near].sum(1) + reach * ARCMIN]
    # neighbours on the sky follow each other, so that few fits are read twice
    order = np.lexsort((centre[:, 0], np.round(centre[:, 2] / 0.02)))
    rank = np.argsort(order)
    near = np.concatenate(
        [near, np.repeat(np.arange(len(keys)), 2).reshape(-1, 2)]
    )
    near = near[np.lexsort(np.sort(rank[near], axis=1).T)]
    jobs = [(keys[a], keys[b]) for a, b in near]

    _WORK = _Pairs(cat, load, list(correlations), edges, reach, match)
    n_bin = len(edges) - 1
    total = {}

    def gather(results):
        for result in results:
            for patches, sums in result or ():
                for q, code in enumerate(patches):
                    if code not in total:
                        total[code] = np.zeros((len(correlations), 2, n_bin))
                    total[code] += sums[:, :, q]

    if processes > 1:
        with mp.get_context("fork").Pool(processes) as pool:
            gather(pool.imap_unordered(_work, jobs, chunksize=16))
    else:
        gather(map(_WORK, jobs))
    _WORK = None

    for q, corr in enumerate(correlations.values()):
        filled = corr.weight != 0
        for code, sums in total.items():
            pair = divmod(int(code), cat["n_patch"])
            if corr.results:
                corr.results[pair].xip[:] += sums[q, 0]
                corr.results[pair].xim[:] += sums[q, 1]
            corr.xip[filled] += sums[q, 0][filled] / corr.weight[filled]
            corr.xim[filled] += sums[q, 1][filled] / corr.weight[filled]
