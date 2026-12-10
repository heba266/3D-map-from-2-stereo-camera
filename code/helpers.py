"""Provided numeric and image-support helpers for Assignment 3.

These helpers handle validation, safe indexing, and efficient window sums. They
do not estimate geometry, select disparities, or reconstruct scene points.
All image indexing is [v, u]. Camera coordinates are x right, y down, z forward.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter

EPS = 1e-9


def points_array(values, dimensions, name, *, finite=False):
    """Return a float64 (N, dimensions) array after a shape check."""
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != dimensions:
        raise ValueError(f"{name} must have shape (N, {dimensions}); got {a.shape}")
    if finite and not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite coordinates")
    return a


def finite_matrix(values, shape, name):
    """Return a finite float64 array with the declared exact shape."""
    a = np.asarray(values, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite array with shape {shape}")
    return a


def camera_intrinsics(values, name="K", *, zero_skew=False):
    """Validate a calibrated pinhole intrinsic matrix in pixel units."""
    K = finite_matrix(values, (3, 3), name)
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError(f"{name} needs positive focal lengths")
    if not np.allclose(K[2], [0, 0, 1], atol=EPS, rtol=0):
        raise ValueError(f"{name}'s last row must be [0, 0, 1]")
    if abs(K[1, 0]) > EPS:
        raise ValueError(f"{name} must be an upper-triangular intrinsic matrix")
    if zero_skew and abs(K[0, 1]) > EPS:
        raise ValueError(f"{name} must have zero skew for rectified backprojection")
    return K


def rotation_matrix(values, name="R"):
    """Validate a proper rotation, allowing small text-calibration rounding."""
    R = finite_matrix(values, (3, 3), name)
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4, rtol=0):
        raise ValueError(f"{name} must be orthonormal")
    if not np.isclose(np.linalg.det(R), 1.0, atol=1e-4, rtol=0):
        raise ValueError(f"{name} must be a proper rotation (determinant +1)")
    return R


def rigid_transform(values, name="T_world_from_rectified_left"):
    """Validate a 4 x 4 rigid transform without changing its direction."""
    T = finite_matrix(values, (4, 4), name)
    if not np.allclose(T[3], [0, 0, 0, 1], atol=EPS, rtol=0):
        raise ValueError(f"{name}'s last row must be [0, 0, 0, 1]")
    rotation_matrix(T[:3, :3], name + " rotation")
    return T


def positive_depth_in_both(point_world, P1, P2):
    """Check a finite Euclidean point against two canonical camera matrices.

    Both projection matrices must be K[R|-RC] with K[2] == [0,0,1]. Their
    third homogeneous projected coordinates then equal camera-frame depths.
    This provided predicate is used after a student triangulation result.
    """
    X = np.asarray(point_world, dtype=np.float64)
    if X.shape != (3,) or not np.isfinite(X).all():
        return False
    Xh = np.r_[X, 1.0]
    return bool(P1[2] @ Xh > EPS and P2[2] @ Xh > EPS)


def validate_window(window_size):
    """Return an odd positive integer window size."""
    if isinstance(window_size, (bool, np.bool_)) or int(window_size) != window_size:
        raise ValueError("window_size must be a positive odd integer")
    window_size = int(window_size)
    if window_size < 1 or window_size % 2 != 1:
        raise ValueError("window_size must be a positive odd integer")
    return window_size


def box_sum(values, window_size):
    """Sum an odd square window at every image location, using zero padding.

    Parameters
    ----------
    values : (H, W) real array
        Finite per-pixel values, normally squared intensity differences.
    window_size : int
        Positive odd window width and height.

    Returns
    -------
    sums : (H, W) float64
        Efficient square-window sums. Border values use zero padding. The
        caller must apply its separately supplied full-window support mask.

    Notes
    -----
    Float64 accumulation prevents avoidable cost rounding and tie instability.
    This helper performs no disparity selection.
    """
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("box_sum input must be a finite 2D array")
    w = validate_window(window_size)
    return uniform_filter(a, size=w, mode="constant", cval=0.0) * (w * w)


def full_window_support(mask, window_size):
    """Return centers whose entire square window lies in a valid image region."""
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError("window support needs a 2D mask")
    w = validate_window(window_size)
    return minimum_filter(m, size=w, mode="constant", cval=False).astype(bool)


def stereo_inputs(image_ref, image_other, reference_side, d_min, d_max,
                  window_size, ref_valid, other_valid):
    """Validate stereo inputs and prepare masks; no matching is performed."""
    a = np.asarray(image_ref, dtype=np.float32)
    b = np.asarray(image_other, dtype=np.float32)
    if a.ndim != 2 or a.shape != b.shape or min(a.shape) < 1:
        raise ValueError("stereo images must have the same nonempty (H, W) shape")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("matching images must contain finite values")
    if min(float(a.min()), float(b.min())) < 0 or max(float(a.max()), float(b.max())) > 1:
        raise ValueError("matching images must be grayscale floats in [0, 1]")
    if reference_side not in ("left", "right"):
        raise ValueError("reference_side must be 'left' or 'right'")
    for value, name in ((d_min, "d_min"), (d_max, "d_max")):
        if isinstance(value, (bool, np.bool_)) or int(value) != value:
            raise ValueError(f"{name} must be an integer")
    d_min, d_max = int(d_min), int(d_max)
    if not (0 <= d_min <= d_max < a.shape[1]):
        raise ValueError("require 0 <= d_min <= d_max < image width")
    w = validate_window(window_size)
    if w > min(a.shape):
        raise ValueError("window_size must fit both image dimensions")
    masks = []
    for supplied, name in ((ref_valid, "ref_valid"), (other_valid, "other_valid")):
        m = np.ones(a.shape, dtype=bool) if supplied is None else np.asarray(supplied, dtype=bool)
        if m.shape != a.shape:
            raise ValueError(f"{name} must match the image shape")
        masks.append(m)
    return a, b, d_min, d_max, w, masks[0], masks[1]


def disparity_candidates(image_other, *, reference_side, d_min, d_max,
                         window_size, ref_valid, other_valid):
    """Yield supplied aligned images and valid-window masks for each disparity.

    Left-reference matching samples other[u-d]. Right-reference matching
    samples other[u+d]. Both therefore use nonnegative disparity magnitudes.
    Invalid padding is zero; the accompanying support mask prevents it from
    entering any accepted full window. Masks are eroded once, not per candidate.
    The yielded arrays are fresh and may be used until the next iteration.
    """
    H, W = image_other.shape
    reference_support = full_window_support(ref_valid, window_size)
    other_support = full_window_support(other_valid, window_size)
    for d in range(d_min, d_max + 1):
        aligned = np.zeros((H, W), dtype=np.float32)
        shifted_support = np.zeros((H, W), dtype=bool)
        if d == 0:
            aligned[:] = image_other
            shifted_support[:] = other_support
        elif reference_side == "left":
            aligned[:, d:] = image_other[:, :W-d]
            shifted_support[:, d:] = other_support[:, :W-d]
        else:
            aligned[:, :W-d] = image_other[:, d:]
            shifted_support[:, :W-d] = other_support[:, d:]
        yield d, aligned, reference_support & shifted_support


def disparity_arrays(disparity, valid, name):
    """Validate a disparity array and its separate boolean validity mask."""
    d = np.asarray(disparity, dtype=np.float32)
    v = np.asarray(valid, dtype=bool)
    if d.ndim != 2 or d.shape != v.shape:
        raise ValueError(f"{name} disparity and validity must have the same (H, W) shape")
    return d, v


def sample_disparity_rows(disparity, valid, query_u):
    """Safely sample integer columns in the same rows as an (H, W) query grid.

    Returns a sampled float32 array and a boolean sample-valid array. Nonfinite,
    noninteger, or out-of-range columns never wrap, clip into valid results, or
    cause an invalid integer conversion. The sample-valid array is False where
    the column is unusable, where the sampled pixel's own valid mask is False,
    or where the sampled disparity is not finite. This helper does not
    construct the correspondence coordinates or decide disparity consistency.
    """
    d, v = disparity_arrays(disparity, valid, "sampled")
    q = np.asarray(query_u, dtype=np.float64)
    if q.shape != d.shape:
        raise ValueError("query_u must have the disparity image shape")
    H, W = d.shape
    finite = np.isfinite(q)
    rounded = np.zeros(q.shape, dtype=np.float64)
    rounded[finite] = np.rint(q[finite])
    eligible = finite & (np.abs(q - rounded) <= 1e-6) & (rounded >= 0) & (rounded < W)
    columns = np.zeros(q.shape, dtype=np.int64)
    columns[eligible] = rounded[eligible].astype(np.int64)
    rows = np.broadcast_to(np.arange(H)[:, None], q.shape)
    sampled = np.full(d.shape, np.nan, dtype=np.float32)
    sample_valid = np.zeros(d.shape, dtype=bool)
    sampled[eligible] = d[rows[eligible], columns[eligible]]
    sample_valid[eligible] = v[rows[eligible], columns[eligible]]
    sample_valid &= eligible & np.isfinite(sampled)
    sampled[~sample_valid] = np.nan
    return sampled, sample_valid
