"""Surface-region measurements, manuscript equations (19)–(22)."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist

from .geometry_io import MeasurementError


def _diameter_candidates(points):
    centered = points - points.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    tolerance = singular[0] * np.finfo(float).eps * max(centered.shape)
    rank = int(np.count_nonzero(singular > tolerance))
    if rank == 1:
        coordinates = centered @ axes[0]
        return points[[coordinates.argmin(), coordinates.argmax()]], "collinear_extrema"
    if rank >= 2 and len(points) > rank:
        try:
            coordinates = centered if rank == 3 else centered @ axes[:2].T
            return points[ConvexHull(coordinates).vertices], f"convex_hull_{rank}d"
        except QhullError:
            pass
    return points, "all_unique_points"


def crack(geometry):
    mask = geometry.require("mask")
    points = geometry.xyz[geometry.at_points(mask)]
    diagnostics = {"mask_pixels": int(mask.sum()), "observed_mask_pixels": len(points),
                   "mask_coverage": len(points) / int(mask.sum())}
    unique = np.unique(points, axis=0)
    if len(unique) < 2:
        raise MeasurementError("insufficient_geometry", "Need two distinct observed crack points", **diagnostics)
    vertices, search = _diameter_candidates(unique)
    best_squared = -1.0
    for start in range(0, len(vertices), 256):
        distances = cdist(vertices[start:start + 256], vertices, metric="sqeuclidean")
        row, col = np.unravel_index(distances.argmax(), distances.shape)
        if distances[row, col] > best_squared:
            best_squared = distances[row, col]
            endpoints = vertices[[start + row, col]]
    length = np.sqrt(best_squared)
    axis = (endpoints[1] - endpoints[0]) / length
    deviations = np.linalg.norm(np.cross(points - endpoints[0], axis), axis=1)
    farthest = deviations.argmax()
    return (
        {"crack_max_length": float(length), "crack_max_orthogonal_deviation": float(deviations[farthest])},
        {**diagnostics, "diameter_search": search, "diameter_candidates": len(vertices)},
        {"axis_endpoints_xyz": endpoints.tolist(), "max_deviation_point_xyz": points[farthest].tolist()},
    )


def triangle_areas(vertices):
    return 0.5 * np.linalg.norm(np.cross(vertices[:, 1] - vertices[:, 0],
                                         vertices[:, 2] - vertices[:, 0]), axis=1)


def burn_faces(geometry, max_relative_depth_jump=None):
    mask = geometry.require("mask")
    h, w = mask.shape
    u, v = geometry.uv.T
    lookup = np.full((h, w), -1, dtype=np.int32)
    lookup[v, u] = np.arange(len(u))
    # Use the same upper-left to lower-right diagonal in every 2×2 cell.
    corners = (np.s_[:-1, :-1], np.s_[:-1, 1:], np.s_[1:, 1:], np.s_[1:, :-1])
    candidate_faces = valid_faces = rejected_jump = 0
    triangles = []
    for indices in ((0, 1, 2), (0, 2, 3)):
        a, b, c = (corners[i] for i in indices)
        inside = mask[a] & mask[b] & mask[c]
        candidate_faces += int(inside.sum())
        faces = np.column_stack((lookup[a][inside], lookup[b][inside], lookup[c][inside]))
        faces = geometry.xyz[faces[(faces >= 0).all(axis=1)]]
        if max_relative_depth_jump is not None:
            z = faces[:, :, 2]
            continuous = np.ptp(z, axis=1) <= max_relative_depth_jump * z.min(axis=1)
            rejected_jump += int((~continuous).sum())
            faces = faces[continuous]
        areas = triangle_areas(faces)
        positive = np.isfinite(areas) & (areas > 0)
        valid_faces += int(positive.sum())
        triangles.append(faces[positive])
    observed = int(geometry.at_points(mask).sum())
    diagnostics = {"mask_pixels": int(mask.sum()), "observed_mask_pixels": observed,
                   "mask_coverage": observed / int(mask.sum()), "candidate_faces": candidate_faces,
                   "valid_faces": valid_faces, "faces_rejected_depth_jump": rejected_jump,
                   "face_coverage": valid_faces / candidate_faces if candidate_faces else 0.0}
    return np.concatenate(triangles), diagnostics


def burn(geometry, max_relative_depth_jump=None):
    faces, diagnostics = burn_faces(geometry, max_relative_depth_jump)
    if not len(faces):
        raise MeasurementError("insufficient_geometry", "No valid observed triangle inside the burn mask", **diagnostics)
    return {"burn_surface_area": float(triangle_areas(faces).sum())}, diagnostics, {}
