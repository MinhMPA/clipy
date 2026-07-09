import numpy as np
import pytest

from clipy.spline import natural_cubic_coeffs


def _eval(coeffs, x):
    """Evaluate the piecewise cubic at array x using the coeff table for one row."""
    npts_minus_1 = coeffs.shape[0]
    i = np.clip(np.floor(x).astype(int), 0, npts_minus_1 - 1)
    t = x - i
    c = coeffs[i]
    return c[..., 0] + t * (c[..., 1] + t * (c[..., 2] + t * c[..., 3]))


def test_shape():
    y = np.random.default_rng(0).normal(size=(4, 10))
    coeffs = natural_cubic_coeffs(y)
    assert coeffs.shape == (4, 9, 4)


def test_interpolates_knots_exactly():
    y = np.array([[0.0, 1.0, 8.0, 27.0, 64.0]])
    coeffs = natural_cubic_coeffs(y)
    # S(x) at every integer knot must equal the tabulated value.
    xs = np.arange(5, dtype=float)
    got = _eval(coeffs[0], xs)
    np.testing.assert_allclose(got, y[0], atol=1e-9)


def test_linear_input_reproduced_exactly():
    # Natural cubic spline of a straight line is that line (all M=0).
    x = np.arange(6, dtype=float)
    y = (2.0 + 3.0 * x).reshape(1, -1)
    coeffs = natural_cubic_coeffs(y)
    np.testing.assert_allclose(coeffs[0, :, 0], y[0, :-1], atol=1e-9)   # c0 = y_i
    np.testing.assert_allclose(coeffs[0, :, 1], 3.0, atol=1e-9)         # c1 = slope
    np.testing.assert_allclose(coeffs[0, :, 2], 0.0, atol=1e-9)         # c2 = 0
    np.testing.assert_allclose(coeffs[0, :, 3], 0.0, atol=1e-9)         # c3 = 0


def test_first_derivative_continuous_at_interior_knots():
    y = np.array([[0.0, 2.0, -1.0, 3.0, 5.0, 1.0]])
    c = natural_cubic_coeffs(y)[0]
    # slope at t=1 of interval i (c1 + 2 c2 + 3 c3) == slope at t=0 of interval i+1 (c1)
    slope_end = c[:-1, 1] + 2.0 * c[:-1, 2] + 3.0 * c[:-1, 3]
    slope_start_next = c[1:, 1]
    np.testing.assert_allclose(slope_end, slope_start_next, atol=1e-9)


def test_natural_boundary_conditions():
    y = np.array([[0.0, 2.0, -1.0, 3.0, 5.0, 1.0]])
    c = natural_cubic_coeffs(y)[0]
    # second derivative = 2 c2 at t=0; at first knot it must be ~0
    assert abs(2.0 * c[0, 2]) < 1e-9
    # second derivative at t=1 of last interval = 2 c2 + 6 c3; must be ~0
    assert abs(2.0 * c[-1, 2] + 6.0 * c[-1, 3]) < 1e-9
