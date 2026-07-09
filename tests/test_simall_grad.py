import os
import numpy as np
import pytest

import clipy

_SIMALL_DIR = os.path.join(
    os.path.dirname(clipy.__file__), "..",
    "Planck_likelihoods", "baseline", "plc_3.0", "low_l", "simall",
)
EE_FILE = os.path.abspath(os.path.join(_SIMALL_DIR, "simall_100x143_offlike5_EE_Aplanck_B.clik"))


def _load(path):
    if not os.path.exists(path):
        pytest.skip(f"clik file not present: {path}")
    return clipy.clik(path)


def test_init_builds_spline_coeffs():
    lkl = _load(EE_FILE)
    internal = lkl._internal
    assert hasattr(internal, "coeffEE"), "EE spline coefficients not built at init"
    assert internal.coeffEE.shape == (internal.nell, internal.nstepsEE - 1, 4)
