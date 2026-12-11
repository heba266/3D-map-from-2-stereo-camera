"""Assignment 3 student starter SSD matcher and left-right consistency check."""
from __future__ import annotations

import numpy as np
from helpers import (box_sum, disparity_arrays, disparity_candidates,
                     sample_disparity_rows, stereo_inputs)


def block_match_ssd(image_ref, image_other, *, reference_side="left",
                    d_min=0, d_max=64, window_size=9,
                    ref_valid=None, other_valid=None):
    """Select integer disparities with streaming square-window SSD costs.

    Parameters
    ----------
    image_ref, image_other : (H, W) arrays
        Finite grayscale values in [0, 1]. The loader supplies float32 images.
    reference_side : {'left', 'right'}
        A supplied wrapper selects left-to-right or right-to-left search.
        Left uses other[u-d]; right uses other[u+d]. Both store d = uL-uR.
    d_min, d_max : int
        Inclusive nonnegative disparity bounds. Normally d_min is zero. A fixed
        d_max per processed sequence is supplied in its calibration/config.
    window_size : int
        Positive odd square-window size.
    ref_valid, other_valid : (H, W) bool arrays, optional
        Usable source-image regions. Omitted masks mean all source pixels exist.

    Returns
    -------
    disparity : (H, W) float32
        Nonnegative integer disparity stored as float; NaN for no full-support
        candidate. Zero is a possible result, not the invalid sentinel.
    match_valid : (H, W) bool
        True where a finite-cost candidate was selected. It is not a correctness
        or confidence guarantee.

    The provided loop aligns each candidate and gives its full-window support
    mask, and box_sum gives efficient window sums. Students compute SSD,
    aggregate it with box_sum, and update only where full_support is True and
    the cost is strictly smaller. Ascending candidates and strict '<' keep the
    smallest tied d.
    """
    image_ref, image_other, d_min, d_max, window_size, ref_valid, other_valid = stereo_inputs(
        image_ref, image_other, reference_side, d_min, d_max,
        window_size, ref_valid, other_valid)
    best_cost = np.full(image_ref.shape, np.inf, dtype=np.float64)
    disparity = np.full(image_ref.shape, np.nan, dtype=np.float32)
    for d, aligned_other, full_support in disparity_candidates(
        image_other, reference_side=reference_side, d_min=d_min, d_max=d_max,
        window_size=window_size, ref_valid=ref_valid, other_valid=other_valid):
        # STUDENT BEGIN 2.1
        diff = image_ref.astype(np.float64) - aligned_other.astype(np.float64)
        cost = box_sum(diff * diff, window_size)
        better = full_support & (cost < best_cost)
        best_cost[better] = cost[better]
        disparity[better] = d
        # STUDENT END 2.1
    return disparity, np.isfinite(best_cost)


def left_right_consistent(d_left, valid_left, d_right, valid_right, tolerance=1.0):
    """Return a left-image mask of mutually consistent disparity predictions.

    Parameters
    ----------
    d_left, d_right : (H, W) arrays
        Nonnegative integer disparity magnitudes, with NaN for no prediction.
    valid_left, valid_right : (H, W) bool arrays
        The corresponding matching-support/finite-candidate masks.
    tolerance : float
        Maximum permitted absolute disparity difference, in pixels.

    Returns
    -------
    keep_left : (H, W) bool
        True when the left pixel's corresponding right position exists, both
        predictions are finite/valid, and their magnitudes differ by at most
        tolerance. Inputs are not modified. Zero disparities can pass; the
        backprojection function subsequently rejects them.

    Students construct u_right = u_left - d_left, use the supplied safe sampler,
    and evaluate the consistency condition. No hole filling or interpolation.
    """
    d_left, valid_left = disparity_arrays(d_left, valid_left, "left")
    d_right, valid_right = disparity_arrays(d_right, valid_right, "right")
    if d_left.shape != d_right.shape:
        raise ValueError("left and right disparity images must share a shape")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    u_left = np.broadcast_to(np.arange(d_left.shape[1], dtype=np.float64), d_left.shape)

    # STUDENT BEGIN 2.2
    u_right = u_left - d_left                      # NaN if d_left NaN
    d_at_match, sample_ok = sample_disparity_rows(d_right, valid_right, u_right)
    keep_left = (valid_left & np.isfinite(d_left) & (d_left >= 0)
                & sample_ok & (np.abs(d_left - d_at_match) <= tolerance))
    # STUDENT END 2.2
    return keep_left
