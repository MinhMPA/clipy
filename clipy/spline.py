"""Natural cubic spline coefficients over a uniform integer grid (numpy-only).

Used by simall.py to make the tabulated low-ell log-probabilities
differentiable under JAX: coefficients are built once at load time here, then
evaluated with pure jnp ops at call time.
"""
import numpy as np


def natural_cubic_coeffs(y):
    """Per-interval natural-cubic-spline coefficients for each row of ``y``.

    Parameters
    ----------
    y : array-like, shape (nrows, npts)
        Tabulated values. Each row is interpolated independently. Knots sit at
        integer x = 0, 1, ..., npts-1 (uniform spacing h = 1).

    Returns
    -------
    coeffs : np.ndarray, shape (nrows, npts-1, 4)
        For interval i and local coordinate t = x - i in [0, 1],
        S(x) = c0 + c1*t + c2*t**2 + c3*t**3 with coeffs[r, i] = [c0, c1, c2, c3].
        Natural boundary conditions (second derivative zero at both ends).
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("y must be 2-D (nrows, npts)")
    nrows, npts = y.shape
    if npts < 2:
        raise ValueError("need at least 2 knots per row")

    # Second derivatives M at every knot; natural BCs pin M[:,0] = M[:,-1] = 0.
    M = np.zeros((nrows, npts), dtype=np.float64)
    n_int = npts - 2  # number of interior unknowns
    if n_int > 0:
        # Interior system (uniform h=1, constant tridiagonal [1, 4, 1]):
        #   M[i-1] + 4 M[i] + M[i+1] = 6 (y[i+1] - 2 y[i] + y[i-1]),  i = 1..npts-2
        # RHS shape (n_int, nrows) so we solve all rows against the same LHS.
        rhs = 6.0 * (y[:, 2:] - 2.0 * y[:, 1:-1] + y[:, :-2]).T.copy()
        # Thomas algorithm with constant sub=1, diag=4, super=1.
        cp = np.zeros(n_int, dtype=np.float64)
        dp = np.zeros((n_int, nrows), dtype=np.float64)
        cp[0] = 1.0 / 4.0
        dp[0] = rhs[0] / 4.0
        for k in range(1, n_int):
            m = 4.0 - cp[k - 1]          # diag - sub * cp[k-1]
            cp[k] = 1.0 / m             # super / m
            dp[k] = (rhs[k] - dp[k - 1]) / m
        Mi = np.zeros((n_int, nrows), dtype=np.float64)
        Mi[-1] = dp[-1]
        for k in range(n_int - 2, -1, -1):
            Mi[k] = dp[k] - cp[k] * Mi[k + 1]
        M[:, 1:-1] = Mi.T

    y_i, y_ip1 = y[:, :-1], y[:, 1:]
    M_i, M_ip1 = M[:, :-1], M[:, 1:]
    c0 = y_i
    c1 = (y_ip1 - y_i) - (2.0 * M_i + M_ip1) / 6.0
    c2 = M_i / 2.0
    c3 = (M_ip1 - M_i) / 6.0
    return np.stack([c0, c1, c2, c3], axis=-1)
