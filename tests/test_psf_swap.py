"""The response to a PSF error comes back from two PSF models of the same galaxies."""

import numpy as np

from shear_psf_leakage.psf_swap import psf_response


def test_known_response_per_bin():
    rng = np.random.default_rng(5)
    n, alpha, beta = 60_000, 0.02, np.array([np.nan, 0.8, 1.2])
    ra, dec = rng.uniform(0, 1.0, n) / np.cos(np.radians(50)), rng.uniform(
        50, 51, n
    )
    tom = rng.integers(0, 3, n)
    x, y = (ra - ra.min()) * 2 * np.pi / 0.3, (dec - 50) * 2 * np.pi / 0.2
    a = dict(ra=ra, dec=dec, bin=tom, w=rng.uniform(0.5, 1.5, n))
    a["n_epoch"] = rng.integers(2, 4, n)
    truth = 0.02 * np.stack([np.sin(x), np.cos(y)])
    response = np.where(tom > 0, beta[tom], 0.0)
    shape = rng.normal(0, 0.25, (2, n))
    b = {k: v.copy() for k, v in a.items()}
    for cat, wave in ((a, 0.0), (b, 0.002)):
        # the model's error: smooth over the sky, plus noise private to each galaxy
        smooth = wave * np.stack([np.cos(y + x), np.sin(x - y)])
        model = truth + smooth + rng.normal(0, 0.0007, (2, n))
        g = shape + alpha * model + response * (truth - model)
        cat["p1"], cat["p2"] = model
        cat["g1"], cat["g2"] = g + rng.normal(0, 0.003, (2, n))
    # shapes answer to the smooth part only in the PSF each galaxy is listed with
    for cat in (a, b):
        cat["p1"] = cat["p1"] + rng.normal(0, 0.001, n)
        cat["p2"] = cat["p2"] + rng.normal(0, 0.001, n)
    order = rng.permutation(n)
    b = {k: v[order] for k, v in b.items()}

    out = psf_response(a, b)
    for k in (1, 2):
        r = out[str(k)]
        assert abs(r["beta"] - (beta[k] - alpha)) < 4 * r["err"]
        assert r["err"] < 0.05
        # each galaxy's own PSF change dilutes the slope
        assert r["own"] < 0.8 * r["beta"]
