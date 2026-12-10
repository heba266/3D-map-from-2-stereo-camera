"""Provided integer matcher around the optional student ZNCC cost function."""
from __future__ import annotations
import numpy as np
from helpers import box_sum, disparity_candidates, stereo_inputs


def _aligned(values, disparity, side):
    out = np.zeros_like(values)
    if disparity == 0:
        out[:] = values
    elif side == "left":
        out[:, disparity:] = values[:, :-disparity]
    else:
        out[:, :-disparity] = values[:, disparity:]
    return out


def block_match_zncc(image_ref, image_other, *, reference_side="left",
                     d_min=0, d_max=64, window_size=9,
                     ref_valid=None, other_valid=None):
    """Provided search loop; only bonus.zncc_cost is a student TODO.

    This API and its positive left/right disparity convention match SSD.
    Window statistics are computed efficiently and streamed one disparity at
    a time. No reference depth, subpixel step or additional filter is used.
    """
    from bonus import zncc_cost
    a, b, d_min, d_max, w, ref_valid, other_valid = stereo_inputs(
        image_ref, image_other, reference_side, d_min, d_max, window_size,
        ref_valid, other_valid)
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    sl, sr = box_sum(a64, w), box_sum(b64, w)
    sl2, sr2 = box_sum(a64 * a64, w), box_sum(b64 * b64, w)
    best = np.full(a.shape, np.inf, dtype=np.float64)
    disparity = np.full(a.shape, np.nan, dtype=np.float32)
    for d, aligned_b, full_support in disparity_candidates(
            b, reference_side=reference_side, d_min=d_min, d_max=d_max,
            window_size=w, ref_valid=ref_valid, other_valid=other_valid):
        cost, valid = zncc_cost(sl, _aligned(sr, d, reference_side), sl2,
                               _aligned(sr2, d, reference_side),
                               box_sum(a64 * aligned_b, w), w * w)
        if np.shape(cost) != a.shape or np.shape(valid) != a.shape:
            raise ValueError("zncc_cost must return two arrays with the image shape")
        if np.asarray(valid).dtype != np.bool_:
            raise ValueError("zncc_cost valid mask must have Boolean dtype")
        improve = full_support & valid & np.isfinite(cost) & (cost < best)
        best[improve] = cost[improve]
        disparity[improve] = d
    return disparity, np.isfinite(best)
