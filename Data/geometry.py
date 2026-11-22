"""Shared point-cloud geometry helpers for CFD conversion and gridding."""

from __future__ import annotations

import numpy as np
import matplotlib.tri as mtri
from scipy.spatial import cKDTree


def alpha_shape_triangulation(points: np.ndarray, alpha: float = 3.0) -> mtri.Triangulation:
    """Triangulate a fluid point cloud while rejecting triangles across voids.

    Both edge length and circumradius are compared with local mesh spacing.
    The circumradius check matters for enclosed obstacles: Delaunay can fill a
    circular hole with many short triangles whose edges look locally plausible.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("points must contain at least three 2D coordinates")
    if not np.isfinite(points).all():
        raise ValueError("triangulation points must be finite")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("points must be deduplicated before triangulation")

    tri = mtri.Triangulation(points[:, 0], points[:, 1])
    distances, _ = cKDTree(points).query(points, k=2)
    spacing = distances[:, 1]
    triangles = tri.triangles
    vertices = points[triangles]
    a = np.linalg.norm(vertices[:, 0] - vertices[:, 1], axis=1)
    b = np.linalg.norm(vertices[:, 1] - vertices[:, 2], axis=1)
    c = np.linalg.norm(vertices[:, 2] - vertices[:, 0], axis=1)
    twice_area = np.abs(
        (vertices[:, 1, 0] - vertices[:, 0, 0]) * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 2, 0] - vertices[:, 0, 0]) * (vertices[:, 1, 1] - vertices[:, 0, 1])
    )
    circumradius = np.divide(
        a * b * c,
        2.0 * twice_area,
        out=np.full_like(twice_area, np.inf),
        where=twice_area > np.finfo(float).eps,
    )
    local_spacing = spacing[triangles].max(axis=1)
    reject = (np.maximum.reduce((a, b, c)) > alpha * local_spacing) | (
        circumradius > alpha * local_spacing
    )
    if np.all(reject):
        raise ValueError(
            f"alpha={alpha:g} rejected every triangle; increase alpha for this point-cloud aspect ratio"
        )
    tri.set_mask(reject)
    return tri
