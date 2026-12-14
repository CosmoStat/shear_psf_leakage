"""UNIT TESTS FOR RUN_OBJECT SUBPACKAGE.

This module contains unit tests for the run_object subpackage.

"""

from pathlib import Path
import tempfile
from unittest import TestCase

from shear_psf_leakage import run_object as run


class RunObjectTestCases(TestCase):
    """Test case for the ```run_object``` module."""

    def test_test(self):
        """Test of the ```test``` 2D quadratic fit function."""
        with tempfile.TemporaryDirectory() as tmpdir:
            obj = run.LeakageObject()
            obj._params["test"] = True
            obj._params["verbose"] = False
            obj._params["output_dir"] = tmpdir
            obj.run()

            self.assertTrue(obj._stats_file.closed)
            out_dir = Path(tmpdir)
            self.assertTrue((out_dir / "stats_file_leakage.txt").is_file())
            for order in ("lin", "quad"):
                for mix in (False, True):
                    self.assertTrue((out_dir / f"test_{order}_{mix}.png").is_file())
                    self.assertTrue(
                        (out_dir / f"test_{order}_{mix}_spin.png").is_file()
                    )

