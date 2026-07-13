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


import jax
import jax.numpy as jnp


def test_ee_gradient_is_finite_and_nonzero():
    lkl = _load(EE_FILE)
    par = lkl._default_par                      # canonical self-test vector (cls + nuisance), flat
    g = jax.grad(lambda p: lkl(p))(par)
    g = np.asarray(g)
    assert np.all(np.isfinite(g)), "gradient has NaN/inf entries"
    assert np.count_nonzero(g) > 0, "gradient is identically zero (staircase bug not fixed)"


def test_ee_grad_matches_finite_difference():
    lkl = _load(EE_FILE)
    par = np.asarray(lkl._default_par, dtype=np.float64)
    f = lambda p: float(lkl(jnp.asarray(p)))
    g = np.asarray(jax.grad(lambda p: lkl(p))(jnp.asarray(par)))
    # Check the finite-difference match on the components that actually move the
    # likelihood: the largest-|grad| coordinates (cls bins + A_planck).
    idx = np.argsort(-np.abs(g))[:5]
    for j in idx:
        # stepEE=1e-4 makes dx/dCl ~ 1e4-1e6, so a small Cl step is needed to
        # keep the finite difference inside one spline interval (a local probe).
        h = 1e-8 * max(1.0, abs(par[j]))
        pp, pm = par.copy(), par.copy()
        pp[j] += h
        pm[j] -= h
        fd = (f(pp) - f(pm)) / (2.0 * h)
        assert abs(fd - g[j]) <= 1e-4 * max(1.0, abs(fd)), (
            f"grad[{j}]={g[j]:.6g} vs fd={fd:.6g}")


def test_ee_value_parity_with_staircase():
    lkl = _load(EE_FILE)
    par = lkl._default_par
    # New spline value vs embedded staircase reference (check_value) computed by
    # the original lookup: must agree at the table-quantization level.
    new_val = float(lkl(par))
    ref = float(lkl.check_value)
    # The spline is the more-accurate value; its ~0.04 offset from the crude
    # floor() staircase reference is the staircase's own quantization bias summed
    # over 28 multipoles (delta-chi2 ~ 0.08, negligible for inference). The test
    # still guards against gross regressions.
    assert abs(new_val - ref) < 0.05, f"value parity failed: {new_val} vs {ref}"


def test_ee_jit_compiles():
    lkl = _load(EE_FILE)
    par = lkl._default_par
    jitted = jax.jit(lambda p: lkl(p))
    out = float(jitted(par))
    assert np.isfinite(out)


BB_FILE = os.path.abspath(os.path.join(_SIMALL_DIR, "simall_100x143_offlike5_BB_Aplanck_B.clik"))
EEBB_FILE = os.path.abspath(os.path.join(_SIMALL_DIR, "simall_100x143_offlike5_EEBB_Aplanck_B.clik"))


def test_ee_hessian_curvature_is_nonzero():
    # Criterion 3 (structural, emulator-free): the fix must restore SECOND
    # derivatives, not just first. A linear interpolant would give H=0 a.e.
    lkl = _load(EE_FILE)
    par = np.asarray(lkl._default_par, dtype=np.float64)
    grad_fn = jax.grad(lambda p: lkl(p))
    g = np.asarray(grad_fn(jnp.asarray(par)))
    j = int(np.argmax(np.abs(g)))               # most sensitive input component
    H = np.asarray(jax.hessian(lambda p: lkl(p))(jnp.asarray(par)))
    assert np.isfinite(H[j, j])
    assert abs(H[j, j]) > 0.0, "Hessian diagonal is zero; curvature not restored"
    # Cross-check autodiff curvature by finite-differencing the ANALYTIC gradient
    # (H[j,j] = d g_j / d p_j). This has rounding ~ eps/h, unlike a value-based
    # 2nd difference (~ eps/h**2) which is fragile given dx/dCl ~ 1e4-1e6 here.
    h = 1e-8 * max(1.0, abs(par[j]))
    pp, pm = par.copy(), par.copy()
    pp[j] += h; pm[j] -= h
    gpp = float(np.asarray(grad_fn(jnp.asarray(pp)))[j])
    gpm = float(np.asarray(grad_fn(jnp.asarray(pm)))[j])
    fd_curv = (gpp - gpm) / (2.0 * h)
    assert abs(fd_curv - H[j, j]) <= 1e-4 * max(1.0, abs(H[j, j]))


@pytest.mark.parametrize("path", [BB_FILE, EEBB_FILE])
def test_bb_and_eebb_paths_differentiable(path):
    # Criterion 4: BB (and combined EE+BB) branches still work and are
    # differentiable. TE shares the identical code path (no TE-only file ships).
    lkl = _load(path)
    par = lkl._default_par
    val = float(lkl(par))
    assert np.isfinite(val)
    # Staircase-quantization tolerance (see Task 3). EEBB sums both spectra
    # (~56 ell-terms vs EE's 28), so its accumulated bias is ~0.076; use 0.1 to
    # cover the combined file. Delta-chi2 ~ 0.15, negligible for inference.
    assert abs(val - float(lkl.check_value)) < 0.1, "BB/EEBB value parity failed"
    g = np.asarray(jax.grad(lambda p: lkl(p))(par))
    assert np.all(np.isfinite(g)) and np.count_nonzero(g) > 0
