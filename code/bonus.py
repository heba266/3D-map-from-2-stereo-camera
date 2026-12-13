"""The single optional Assignment 3 bonus: zero-mean normalized correlation."""
from __future__ import annotations
import numpy as np


def zncc_cost(sum_l, sum_r, sum_l2, sum_r2, sum_lr, n, variance_epsilon=1e-10):
    """Return a ZNCC cost and nondegenerate-patch mask from window sums.

    All five inputs are finite float64 arrays with the same (H, W) shape.
    At each pixel they contain sum(L), sum(R), sum(L**2), sum(R**2), and
    sum(L*R) for one candidate pair of n-pixel windows. The supplied matcher
    computes these arrays; this function performs no image alignment or I/O.

    Return cost (float64, H x W) and valid (bool, H x W). A lower cost wins:
    cost = 1 - zero-mean normalized correlation. Use the centered energies
    sum_l2 - sum_l**2/n and sum_r2 - sum_r**2/n, clamped below at zero for
    roundoff. A window is invalid if either energy is <= n*variance_epsilon.
    Invalid costs must be +inf. For valid windows, divide the centered cross
    sum by the geometric mean of the energies, clamp correlation to [-1, 1],
    and convert it to cost. Do not modify the inputs.

    Full image/window support, the disparity search, ascending tie behavior,
    and left-right consistency are supplied outside this function.
    """
    arrays = tuple(np.asarray(a, dtype=np.float64) for a in
                   (sum_l, sum_r, sum_l2, sum_r2, sum_lr))
    if arrays[0].ndim != 2 or not arrays[0].size:
        raise ValueError("window sums must be nonempty 2D arrays")
    if any(a.shape != arrays[0].shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("window sums must be finite and share the same shape")
    if not np.isscalar(n) or not np.isfinite(n) or n <= 0:
        raise ValueError("n must be a finite positive window area")
    if (not np.isscalar(variance_epsilon) or not np.isfinite(variance_epsilon)
            or variance_epsilon < 0):
        raise ValueError("variance_epsilon must be finite and nonnegative")
    sum_l, sum_r, sum_l2, sum_r2, sum_lr = arrays
    n = float(n)

    # STUDENT BEGIN BONUS
    vl = np.maximum(sum_l2 - sum_l * sum_l / n, 0.0)
    vr = np.maximum(sum_r2 - sum_r * sum_r / n, 0.0)
    thresh = n * variance_epsilon
    valid = (vl > thresh) & (vr > thresh)

    cost = np.full(sum_l.shape, np.inf, dtype=np.float64)
    cross = sum_lr - sum_l * sum_r / n
    denom = np.sqrt(vl[valid] * vr[valid])
    corr = np.clip(cross[valid] / denom, -1.0, 1.0)
    cost[valid] = 1.0 - corr
    # STUDENT END BONUS
    return cost, valid
