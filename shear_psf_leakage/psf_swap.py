"""Response of galaxy shapes to an error of the PSF model, from two PSF models.

A star that is in the galaxies' PSF cannot show how galaxies respond to that
PSF's errors, so tau statistics lose beta once every star is fitted. Measuring
the same galaxies with two PSF models A and B gives it directly. The true PSF is
the same in both, so the model's error changes by minus the change of the model,
and in g = gamma + alpha p + beta (p_true - p)

    g_B - g_A = (alpha - beta) (p_B - p_A),

free of shape noise. Part of a galaxy's own p_B - p_A is private to it (its
position on the stamps, its exposures' noise) and would dilute the slope, so the
regression uses the change at a neighbouring galaxy as its instrument.

Author: Claude Opus 5.6 on behalf of Cail Daley
"""

import argparse
import json

import numpy as np
from scipy.spatial import cKDTree

#: Column names of a galaxy catalogue.
COLUMNS = {
    "ra": "RA",
    "dec": "Dec",
    "g1": "g1",
    "g2": "g2",
    "w": "w",
    "p1": "e1_PSF",
    "p2": "e2_PSF",
    "n_epoch": "N_EPOCH",
    "bin": "TOM_BIN_ID",
}
ARCSEC = np.pi / 180 / 3600


def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )


def match(a, b, radius=0.3):
    """Rows of the galaxies found in both catalogues, one to one, within radius [arcsec]."""
    d, j = cKDTree(_unit(b["ra"], b["dec"])).query(
        _unit(a["ra"], a["dec"]), distance_upper_bound=radius * ARCSEC
    )
    i = np.flatnonzero(np.isfinite(d))
    i = i[np.argsort(d[i], kind="stable")]
    _, first = np.unique(j[i], return_index=True)
    return i[first], j[i[first]]


def neighbour(ra, dec, n_epoch, near=2.0, far=30.0):
    """Nearest other galaxy with as many exposures, near to far arcsec away; -1 if none."""
    x = _unit(ra, dec)
    r, j = cKDTree(x).query(x, k=6, distance_upper_bound=far * ARCSEC)
    ok = np.isfinite(r) & (r > near * ARCSEC)
    j = np.where(ok, j, 0)
    ok &= n_epoch[j] == n_epoch[:, None]
    return np.where(ok.any(1), j[np.arange(len(j)), ok.argmax(1)], -1)


def psf_response(a, b, max_dp=0.03, max_dg=0.1, n_side=4):
    """beta - alpha of the galaxies two catalogues share, per tomographic bin.

    Parameters
    ----------
    a, b : dict of numpy.ndarray
        The catalogues made with the two PSF models, with the keys of
        ``COLUMNS``. Weights and bins are those of ``a``.
    max_dp, max_dg : float
        Largest change of a PSF and of a shape component.
    n_side : int
        The jackknife leaves out one of n_side**2 cells of equal counts.

    Returns
    -------
    dict
        For "all" binned galaxies and for every bin: "beta" (beta - alpha), its
        "err", the number of galaxies "n", and "own", the slope on each galaxy's
        own PSF change, which private noise dilutes.
    """
    i, j = match(a, b)
    dp = np.stack([b[k][j] - a[k][i] for k in ("p1", "p2")])
    dg = np.stack([b[k][j] - a[k][i] for k in ("g1", "g2")])
    keep = (a["n_epoch"][i] == b["n_epoch"][j]) & np.isfinite(dg).all(0)
    keep &= (np.abs(dp) < max_dp).all(0) & (np.abs(dg) < max_dg).all(0)
    i, dp, dg = i[keep], dp[:, keep], dg[:, keep]
    ra, dec, w, tom = (a[k][i] for k in ("ra", "dec", "w", "bin"))
    near = neighbour(ra, dec, a["n_epoch"][i])
    instrument = np.where(near >= 0, dp[:, near], np.nan)

    def ranks(x, n):
        return (
            np.argsort(np.argsort(x, kind="stable"), kind="stable")
            * n
            // len(x)
        )

    cell = ranks(dec, n_side) * n_side
    for row in range(n_side):
        m = cell == row * n_side
        cell[m] += ranks(ra[m], n_side)

    out = {}
    bins = [int(k) for k in np.unique(tom) if k > 0]
    for name in ["all", *bins]:
        m = (near >= 0) & ((tom > 0) if name == "all" else (tom == name))
        ww = w[m]
        x, y, z = (
            v[:, m] - np.average(v[:, m], axis=1, weights=ww)[:, None]
            for v in (dp, dg, instrument)
        )
        sums = np.array(
            [
                np.bincount(cell[m], (ww * u * v).sum(0), n_side**2)
                for u, v in ((y, z), (x, z), (y, x), (x, x))
            ]
        )
        total = sums.sum(1)
        slope = -(total[0] / total[1])
        drop = total[:, None] - sums
        drop = -(drop[0] / drop[1])
        n = n_side**2
        out[str(name)] = {
            "beta": float(slope),
            "err": float(
                np.sqrt((n - 1) / n * ((drop - drop.mean()) ** 2).sum())
            ),
            "own": float(-total[2] / total[3]),
            "n": int(m.sum()),
        }
    return out


def main(argv=None):
    """Command line: two galaxy catalogues (parquet) in, beta per bin out."""
    import pandas as pd

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("catalogue_a")
    parser.add_argument("catalogue_b")
    parser.add_argument("output", help="JSON file")
    args = parser.parse_args(argv)
    a, b = (
        {k: t[c].to_numpy() for k, c in COLUMNS.items()}
        for t in (
            pd.read_parquet(f, columns=list(COLUMNS.values()))
            for f in (args.catalogue_a, args.catalogue_b)
        )
    )
    result = psf_response(a, b)
    for name, r in result.items():
        print(
            f"bin {name:4s} beta - alpha = {r['beta']:.3f} +- {r['err']:.3f}  n = {r['n']}"
        )
    with open(args.output, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
