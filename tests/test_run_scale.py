"""Unit tests for array-in theory support in run_scale.LeakageScale."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units

from shear_psf_leakage import run_scale


def _fake_corr(theta, xip, xim, var=1e-12):
    return SimpleNamespace(
        meanr=np.asarray(theta, dtype=float),
        xip=np.asarray(xip, dtype=float),
        xim=np.asarray(xim, dtype=float),
        varxip=np.full(len(theta), var, dtype=float),
        varxim=np.full(len(theta), var, dtype=float),
    )


def _setup_runner(tmp_path, theta, xi_theo=None):
    obj = run_scale.LeakageScale(xi_theo=xi_theo)
    obj._params["input_path_shear"] = "gal.fits"
    obj._params["input_path_PSF"] = "star.fits"
    obj._params["output_dir"] = str(tmp_path)
    obj._params["verbose"] = False
    obj._stats_file = open(tmp_path / "stats.txt", "w")
    obj.r_corr_gp = _fake_corr(
        theta, np.full(len(theta), 1e-6), np.full(len(theta), 5e-7)
    )
    obj.r_corr_pp = _fake_corr(
        theta, np.full(len(theta), 1e-4), np.full(len(theta), 1e-4)
    )
    return obj


def test_importing_run_scale_does_not_import_cs_util_cosmo():
    code = (
        "import sys\n"
        "import shear_psf_leakage.run_scale\n"
        "assert 'cs_util.cosmo' not in sys.modules\n"
        "assert 'pyccl' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_check_params_allows_xi_theo_without_dndz():
    obj = run_scale.LeakageScale()
    obj._params["input_path_shear"] = "gal.fits"
    obj._params["input_path_PSF"] = "star.fits"
    with pytest.raises(ValueError, match="n\\(z\\) file or theory xi_pm"):
        obj.check_params()

    obj_with_theo = run_scale.LeakageScale(
        xi_theo=(np.array([1.0, 10.0]), np.array([1e-4, 1e-5]), np.array([5e-5, 5e-6]))
    )
    obj_with_theo._params["input_path_shear"] = "gal.fits"
    obj_with_theo._params["input_path_PSF"] = "star.fits"
    obj_with_theo.check_params()


def test_do_xi_sys_uses_caller_theory_arrays_exact_and_interpolated(
    tmp_path, monkeypatch
):
    def fail_fallback(*args, **kwargs):
        raise AssertionError("cs_util.cosmo fallback should not be called")

    monkeypatch.setattr(run_scale, "get_theo_xi", fail_fallback)
    monkeypatch.setattr(run_scale.plots, "plot_data_1d", lambda *a, **k: None)

    theta = np.array([2.0, 10.0, 50.0, 200.0])
    xi_p = np.array([4e-5, 1e-5, 2.5e-6, 4e-7])
    xi_m = np.array([8e-6, 5e-6, 1.5e-6, 6e-7])

    # Exact grid match
    exact_dir = tmp_path / "exact"
    exact_dir.mkdir()
    obj = _setup_runner(exact_dir, theta, xi_theo=(theta, xi_p, xi_m))
    try:
        obj.do_xi_sys()
    finally:
        obj._stats_file.close()
    saved = np.loadtxt(exact_dir / "xi_sys.txt")
    np.testing.assert_allclose(saved[:, 5], xi_p, rtol=1e-12)
    np.testing.assert_allclose(saved[:, 6], xi_m, rtol=1e-12)

    # Log-theta interpolation from a denser grid via method override
    theta_fine = np.geomspace(1.0, 300.0, 200)
    xi_p_fine = 1e-5 * np.log(theta_fine) + 1e-4
    xi_m_fine = 5e-6 * np.log(theta_fine) + 5e-5
    (tmp_path / "interp").mkdir()
    obj2 = _setup_runner(tmp_path / "interp", theta)
    try:
        obj2.do_xi_sys(xi_theo=(theta_fine, xi_p_fine, xi_m_fine))
    finally:
        obj2._stats_file.close()
    saved2 = np.loadtxt(tmp_path / "interp" / "xi_sys.txt")
    np.testing.assert_allclose(
        saved2[:, 5], 1e-5 * np.log(theta) + 1e-4, rtol=1e-12
    )
    np.testing.assert_allclose(
        saved2[:, 6], 5e-6 * np.log(theta) + 5e-5, rtol=1e-12
    )


def test_do_xi_sys_falls_back_to_get_theo_xi_when_no_arrays_passed(
    tmp_path, monkeypatch
):
    called = {}

    def fake_get_theo_xi(theta, dndz_path):
        called["theta"] = theta
        called["dndz_path"] = dndz_path
        return np.full(len(theta), 2e-5), np.full(len(theta), 1e-5)

    monkeypatch.setattr(run_scale, "get_theo_xi", fake_get_theo_xi)
    monkeypatch.setattr(run_scale.plots, "plot_data_1d", lambda *a, **k: None)

    theta = np.array([2.0, 10.0, 50.0])
    obj = _setup_runner(tmp_path, theta)
    obj._params["dndz_path"] = "nz.txt"
    try:
        obj.do_xi_sys()
    finally:
        obj._stats_file.close()
    assert called["dndz_path"] == "nz.txt"
    np.testing.assert_allclose(called["theta"].to_value(units.arcmin), theta)


def test_evaluate_xi_theo_validation():
    theta = np.array([5.0, 20.0])
    with pytest.raises(ValueError):
        run_scale._evaluate_xi_theo((theta, theta), theta)
    with pytest.raises(ValueError, match="matching length"):
        run_scale._evaluate_xi_theo((theta, theta, np.array([1.0])), theta)
    with pytest.raises(ValueError, match="strictly positive"):
        run_scale._evaluate_xi_theo((np.array([0.0, 10.0]), theta, theta), theta)
    with pytest.raises(ValueError, match="finite"):
        run_scale._evaluate_xi_theo((np.array([np.nan, 10.0]), theta, theta), theta)
    with pytest.raises(ValueError, match="finite"):
        run_scale._evaluate_xi_theo((np.array([5.0, np.inf]), theta, theta), theta)
    with pytest.raises(ValueError, match="finite"):
        run_scale._evaluate_xi_theo((theta, np.array([1.0, np.nan]), theta), theta)
    with pytest.raises(ValueError, match="finite"):
        run_scale._evaluate_xi_theo((theta, theta, theta), np.array([5.0, np.nan]))
    with pytest.raises(ValueError, match="falls outside theory grid"):
        run_scale._evaluate_xi_theo(
            (np.array([10.0, 30.0]), theta, theta), np.array([5.0, 20.0])
        )


def test_evaluate_xi_theo_converts_quantity_and_tolerates_endpoint_rounding():
    theta_amin = np.array([2.0, 10.0, 50.0])
    xi_p = np.array([4e-5, 1e-5, 2.5e-6])
    xi_m = np.array([8e-6, 5e-6, 1.5e-6])

    # Quantity in degrees is converted to arcmin rather than stripped
    got_p, got_m = run_scale._evaluate_xi_theo(
        (theta_amin * units.arcmin.to(units.deg) * units.deg, xi_p, xi_m),
        theta_amin,
    )
    np.testing.assert_allclose(got_p, xi_p, rtol=1e-12)
    np.testing.assert_allclose(got_m, xi_m, rtol=1e-12)

    # Dense grid with 1e-12 rounding past nominal endpoints still interpolates
    theta_fine = np.geomspace(2.0 * (1.0 + 1e-12), 50.0 * (1.0 - 1e-12), 50)
    xi_p_fine = 1e-5 * np.log(theta_fine) + 1e-4
    xi_m_fine = 5e-6 * np.log(theta_fine) + 5e-5
    got_p2, got_m2 = run_scale._evaluate_xi_theo(
        ((theta_fine / 60.0) * units.deg, xi_p_fine, xi_m_fine),
        theta_amin,
    )
    np.testing.assert_allclose(got_p2, 1e-5 * np.log(theta_amin) + 1e-4, rtol=1e-9)
    np.testing.assert_allclose(got_m2, 5e-6 * np.log(theta_amin) + 5e-5, rtol=1e-9)
