"""Assignment 3 student starter geometry, using the course camera conventions.

Point arrays store one point per row. Mathematical equations use column
vectors. Marked STUDENT regions are the only regions removed in the starter.
"""
from __future__ import annotations

import numpy as np
from helpers import (EPS, camera_intrinsics, finite_matrix, points_array,
                     positive_depth_in_both, rotation_matrix)


def project_points(points_world, K, R, C):
    """Project world points with X_camera = R (X_world - C).

    Parameters
    ----------
    points_world : (N, 3) array
        World coordinates in meters. Each NumPy row is one point.
    K : (3, 3) array
        Pinhole intrinsics in pixels, with last row [0, 0, 1].
    R : (3, 3) array
        Rotation mapping world directions into camera directions.
    C : (3,) array
        Camera center in world coordinates, in meters.

    Returns
    -------
    pixels : (N, 2) float64
        Floating-point (u, v) image coordinates; NaN for invalid projections.
    depth : (N,) float64
        Signed camera-frame Z, including negative depths behind the camera.
    valid : (N,) bool
        Finite projection and Z > EPS. Image bounds are not part of this mask.

    Students implement the world-to-camera transform, calibrated projection,
    perspective division, and positive-depth mask. Do not round or clip pixels.
    """
    points_world = points_array(points_world, 3, "points_world")
    K = camera_intrinsics(K)
    R = rotation_matrix(R)
    C = finite_matrix(C, (3,), "C")
    pixels = np.full((len(points_world), 2), np.nan, dtype=np.float64)
    depth = np.full(len(points_world), np.nan, dtype=np.float64)
    valid = np.zeros(len(points_world), dtype=bool)

    # STUDENT BEGIN 1.1
    # raise NotImplementedError("TODO 1.1: implement project_points; see its docstring and handout")

    X_cam = (points_world - C) @ R.T #instead of R(points-c) transpose, to make output : N*3, a point per row
    depth[:] = X_cam[:, 2]
    homog = X_cam @ K.T  
    uv = homog[:, :2] / homog[:, 2:3] # the range in z to make it 1 column instead of scalar to make numby broadcast it
    valid = np.isfinite(uv).all(axis=1) & np.isfinite(depth) & (depth > EPS)
    pixels[valid] = uv[valid]
    
    # STUDENT END 1.1
    return pixels, depth, valid


def fundamental_from_pose(K1, K2, R, t):
    """Construct a fundamental matrix from the known relative camera pose.

    Parameters
    ----------
    K1, K2 : (3, 3) arrays
        Camera intrinsics in pixels.
    R : (3, 3) array
        Camera-1 directions rotated into camera-2 directions.
    t : (3,) array
        Camera 2's center expressed in camera 1, in meters. The convention is
        X2 = R (X1 - t), so this is NOT the additive translation column.

    Returns
    -------
    F : (3, 3) float64
        Fundamental matrix with Frobenius norm 1. Pixel points obey
        x2.T @ F @ x1 = 0. A global change of sign is equivalent.

    Students build [t]_cross, compute E = R [t]_cross, convert with the two
    intrinsic matrices, and normalize. No image matching or pose fitting occurs.
    """
    K1 = camera_intrinsics(K1, "K1")
    K2 = camera_intrinsics(K2, "K2")
    R = rotation_matrix(R)
    t = finite_matrix(t, (3,), "t")
    if np.linalg.norm(t) <= EPS:
        raise ValueError("epipolar geometry needs a nonzero camera baseline")

    # STUDENT BEGIN 1.2
    # raise NotImplementedError("TODO 1.2: implement fundamental_from_pose; see its docstring and handout")
    
    t_cross = np.array([[0.0, -t[2], t[1]],     # [t]x
                        [t[2], 0.0, -t[0]],
                        [-t[1], t[0], 0.0]])
    E = R @ t_cross                            
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)   # from normalized coordinates to pixels
    F = F / np.linalg.norm(F)           
    
    # STUDENT END 1.2
    return F


def triangulate_linear(pixels1, pixels2, P1, P2):
    """Triangulate supplied corresponding pixels with a four-row linear system.

    Parameters
    ----------
    pixels1, pixels2 : (N, 2) arrays
        Corresponding floating-point (u, v) locations.
    P1, P2 : (3, 4) arrays
        Camera matrices K[R|-RC], using the same world frame. Their third rows
        produce signed camera-frame depth; they must not carry arbitrary signs.

    Returns
    -------
    points_world : (N, 3) float64
        Reconstructed points in the common frame of P1/P2; NaN when invalid.
    valid : (N,) bool
        Finite points whose homogeneous scale |w| exceeds EPS, with positive
        depth in both cameras. |w| <= EPS is a point at infinity. This is not
        an uncertainty or correspondence-quality score.

    Students assemble A, use NumPy SVD, select Vh[-1], divide by its fourth
    component w only when |w| > EPS (Vh[-1] has unit length, and at infinity
    w is round-off, usually not exactly zero), and use the supplied predicate
    positive_depth_in_both. The match loop and storage are provided.
    Ready-made triangulation functions are forbidden.
    """
    pixels1 = points_array(pixels1, 2, "pixels1")
    pixels2 = points_array(pixels2, 2, "pixels2")
    if pixels1.shape != pixels2.shape:
        raise ValueError("correspondence arrays must have the same shape")
    P1 = finite_matrix(P1, (3, 4), "P1")
    P2 = finite_matrix(P2, (3, 4), "P2")
    points_world = np.full((len(pixels1), 3), np.nan, dtype=np.float64)
    valid = np.zeros(len(pixels1), dtype=bool)
    for i, ((u1, v1), (u2, v2)) in enumerate(zip(pixels1, pixels2)):
        if not np.isfinite([u1, v1, u2, v2]).all():
            continue
        # STUDENT BEGIN 1.3
        # raise NotImplementedError("TODO 1.3: implement triangulate_linear; see its docstring and handout")

        A = np.array([v1 * P1[2] - P1[1],       # two rows from view 1
                      P1[0] - u1 * P1[2],
                      v2 * P2[2] - P2[1],       # two rows from view 2
                      P2[0] - u2 * P2[2]])
        _, _, Vh = np.linalg.svd(A)
        X_h = Vh[-1]                            # unit vector minimizing |A X_h|
        w = X_h[3]
        if abs(w) <= EPS:                       # point at infinity (parallel rays): leave it invalid
            continue
        X = X_h[:3] / w
        if positive_depth_in_both(X, P1, P2):   # must be in front of both cameras
            points_world[i] = X
            valid[i] = True
        # STUDENT END 1.3
    return points_world, valid
