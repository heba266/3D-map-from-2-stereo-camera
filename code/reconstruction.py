"""Assignment 3 student starter metric backprojection and rigid world placement."""
from __future__ import annotations

import numpy as np
from helpers import camera_intrinsics, disparity_arrays, points_array, rigid_transform


def disparity_to_points(disparity, valid, K_rect, baseline_m):
    """Convert retained positive disparity pixels into local metric 3D points.

    Parameters
    ----------
    disparity : (H, W) array
        Horizontal disparity d = u_left-u_right, in processed-image pixels.
    valid : (H, W) bool array
        Incoming mask, normally the left-right consistency result.
    K_rect : (3, 3) array
        Common rectified intrinsics, zero skew and shared principal point.
    baseline_m : float
        Positive distance from left to right camera in meters.

    Returns
    -------
    points_camera : (N, 3) float64
        X right, Y down, Z forward, in the rectified left-camera frame, meters.
    pixels : (N, 2) int32
        Corresponding source (u, v) coordinates, in row-major image order.
        Empty outputs have shapes (0, 3) and (0, 2).

    Students select finite positive disparities, compute Z=fx*B/d, and recover
    X,Y from the pixel coordinates. Map depth limits, static masks, color lookup,
    and cloud export are supplied outside this function. Do not clip depths.
    """
    disparity, valid = disparity_arrays(disparity, valid, "input")
    K_rect = camera_intrinsics(K_rect, "K_rect", zero_skew=True)
    baseline_m = float(baseline_m)
    if not np.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError("baseline_m must be finite and positive")

    # STUDENT BEGIN 3.1
    #raise NotImplementedError("TODO 3.1: implement disparity_to_points; see its docstring and handout")
    fx, fy = K_rect[0, 0], K_rect[1, 1]
    cx, cy = K_rect[0, 2], K_rect[1, 2]

    mask = valid & np.isfinite(disparity) & (disparity > 0)
    v, u = np.nonzero(mask)      # row index = v, column index = u
    d = disparity[v, u].astype(np.float64)

    Z = fx * baseline_m / d
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

    points_camera = np.stack([X, Y, Z], axis=1)       # (N, 3) float64
    pixels = np.stack([u, v], axis=1).astype(np.int32)  # (N, 2) int32
    # STUDENT END 3.1
    return points_camera, pixels


def camera_to_world(points_camera, T_world_from_rectified_left):
    """Place camera-frame points using a supplied camera-to-world rigid pose.

    Parameters
    ----------
    points_camera : (N, 3) array
        Finite local points, meters, with one point per NumPy row.
    T_world_from_rectified_left : (4, 4) array
        Already directed camera-to-world transform. Its top-left block is R_wc;
        its translation is the left-camera center in world coordinates.

    Returns
    -------
    points_world : (N, 3) float64
        World points in meters, preserving input order. Empty input returns
        shape (0, 3). Negative world Z is retained; it is not camera depth.

    Students apply rotation and translation. Pose inversion, trajectory
    composition, calibration conversion, registration, and filtering are not
    part of this function.
    """
    points_camera = points_array(points_camera, 3, "points_camera", finite=True)
    T = rigid_transform(T_world_from_rectified_left)

    # STUDENT BEGIN 3.2
    #raise NotImplementedError("TODO 3.2: implement camera_to_world; see its docstring and handout")
    R_wc = T[:3, :3]
    C_w = T[:3, 3]

    points_world = (points_camera @ R_wc.T + C_w).astype(np.float64)
    # STUDENT END 3.2
    return points_world
