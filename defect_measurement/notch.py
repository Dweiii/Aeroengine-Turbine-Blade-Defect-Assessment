"""Healthy edge fitting and notch depth, manuscript equation (23)."""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import polynomial as poly

from .geometry_io import MeasurementError


@dataclass
class Boundary:
    damage: np.ndarray
    normal: np.ndarray
    damage_profile: np.ndarray
    reference_uv: tuple
    origin: np.ndarray
    axes: np.ndarray
    diagnostics: dict

    def local(self, uv):
        return (uv - self.origin) @ self.axes.T


def _pixels(grid):
    v, u = np.nonzero(grid)
    return np.column_stack((u, v))


def _bins(points, step):
    bi = np.floor(points[:, 0] / step).astype(int)
    order = np.argsort(bi, kind="stable")
    split = np.flatnonzero(np.diff(bi[order])) + 1
    return np.split(order, split) if len(order) else []


def _profile(points, step):
    return np.asarray([np.median(points[group], axis=0) for group in _bins(points, step)])


def locate_boundary(geometry, options):
    damage = geometry.require("edge_d")
    normal = geometry.require("edge_r")
    overlap = damage & normal
    fraction = int(overlap.sum()) / min(int(damage.sum()), int(normal.sum()))
    diagnostics = {"edge_d_pixels": int(damage.sum()), "edge_r_pixels": int(normal.sum()),
                   "edge_overlap_fraction": fraction,
                   "observed_edge_d_pixels": int(geometry.at_points(damage).sum()),
                   "observed_edge_r_pixels": int(geometry.at_points(normal).sum())}
    if fraction > options["max_edge_overlap"]:
        raise MeasurementError("insufficient_geometry", "Damage and reference edges overlap too much", **diagnostics)
    damage, normal = damage & ~overlap, normal & ~overlap
    damage_uv = _pixels(damage)
    if len(damage_uv) < 3 or not normal.any():
        raise MeasurementError("insufficient_geometry", "Need distinct damage and reference edges", **diagnostics)

    # Sort in the dominant image-plane direction of the damaged edge. Binning
    # reduces thick predictions to one representative point at each position.
    origin = damage_uv.mean(axis=0)
    centered = damage_uv - origin
    _, axes = np.linalg.eigh(centered.T @ centered)
    along = axes[:, -1]
    along *= np.sign(along[np.abs(along).argmax()])
    across = np.array([-along[1], along[0]])
    axes = np.stack((along, across))
    local_damage = centered @ axes.T
    profile = _profile(local_damage, options["profile_bin_px"])
    if len(profile) < 3:
        raise MeasurementError("insufficient_geometry", "Damage edge has too little along-edge extent", **diagnostics)
    lo, hi = profile[[0, -1], 0]
    uv = _pixels(normal)
    local = (uv - origin) @ axes.T
    t = local[:, 0]
    center = (lo + hi) / 2
    window, max_gap = options["reference_window_px"], options["max_junction_gap_px"]
    before = (t >= lo - window) & (t <= min(center, lo + max_gap / 2))
    after = (t >= max(center, hi - max_gap / 2)) & (t <= hi + window)
    sides = (before, after)
    joins = [float(np.linalg.norm(local[keep] - junction, axis=1).min()) if keep.any() else None
             for keep, junction in zip(sides, profile[[0, -1]])]
    diagnostics.update(reference_side_pixels=[int(keep.sum()) for keep in sides], junction_gap_px=joins,
                       damage_extent_px=float(hi - lo),
                       largest_damage_profile_gap_px=float(np.diff(profile[:, 0]).max()))
    if any(gap is None or gap > max_gap for gap in joins):
        raise MeasurementError("insufficient_geometry", "Could not locate normal leaf edges at both damage junctions", **diagnostics)
    return Boundary(damage, normal, profile, tuple(uv[keep] for keep in sides), origin, axes, diagnostics)


def fit_reference_curve(points, degree, smoothing):
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distance = np.r_[0.0, np.cumsum(segment_lengths)]
    if len(points) <= degree or distance[-1] <= 0:
        raise MeasurementError("fit_failed", "Too few distinct points for a healthy reference curve")
    t = distance / distance[-1]
    design = poly.polyvander(t, degree)
    if np.linalg.matrix_rank(design) != degree + 1:
        raise MeasurementError("fit_failed", "Reference curve fit is rank deficient")
    # Integral from 0 to 1 of the squared second derivative.
    smooth = np.zeros((degree + 1, degree + 1))
    i, j = np.indices((degree - 1, degree - 1)) + 2
    smooth[2:, 2:] = (i * (i - 1) * j * (j - 1)) / (i + j - 3)
    origin = points.mean(axis=0)
    coeff = np.linalg.solve(design.T @ design / len(t) + smoothing * smooth,
                            design.T @ (points - origin) / len(t))
    coeff[0] += origin
    residual = np.linalg.norm(design @ coeff - points, axis=1)
    return coeff, float(np.sqrt(np.mean(residual ** 2)))


def max_distance_to_curve(points, coefficients):
    origin = coefficients[0].copy()
    coefficients = coefficients.copy()
    coefficients[0] = 0.0
    derivative = poly.polyder(coefficients)
    fixed = np.zeros(1)
    for coordinate, gradient in zip(coefficients.T, derivative.T):
        fixed = poly.polyadd(fixed, poly.polymul(coordinate, gradient))
    best_distance = -1.0
    for point in points:
        stationary = poly.polysub(fixed, derivative @ (point - origin))
        roots = poly.polyroots(stationary)
        interior = roots.real[(np.abs(roots.imag) < 1e-8) & (roots.real > 0) & (roots.real < 1)]
        t = np.r_[0.0, 1.0, interior]
        curve = poly.polyval(t, coefficients).T + origin
        distances = np.linalg.norm(curve - point, axis=1)
        nearest = distances.argmin()
        if distances[nearest] > best_distance:
            best_distance = float(distances[nearest])
            best = point, curve[nearest], float(t[nearest])
    return best_distance, best


def notch(geometry, boundary_options, options):
    boundary = locate_boundary(geometry, boundary_options)
    sides = []
    h, w = boundary.damage.shape
    lookup = np.full((h, w), -1, dtype=np.int32)
    u, v = geometry.uv.T
    lookup[v, u] = np.arange(len(u))
    for uv in boundary.reference_uv:
        u, v = uv.T
        ids = lookup[v, u]
        valid = ids >= 0
        local = boundary.local(uv[valid])
        xyz = geometry.xyz[ids[valid]]
        groups = _bins(local, boundary_options["profile_bin_px"])
        # Keep observed samples closest to each thin profile's median pixel.
        indices = [group[np.linalg.norm(local[group] - np.median(local[group], axis=0), axis=1).argmin()]
                   for group in groups]
        sides.append(xyz[np.asarray(indices, dtype=int)])
    damage_xyz = geometry.xyz[geometry.at_points(boundary.damage)]
    diagnostics = {**boundary.diagnostics, "fit_points_by_side": [len(s) for s in sides],
                   "damage_points": len(damage_xyz)}
    if any(len(s) < options["min_points_per_side"] for s in sides) or not len(damage_xyz):
        raise MeasurementError("insufficient_geometry", "Insufficient observed damage points or 3D reference points on one side", **diagnostics)
    try:
        coefficients, rmse = fit_reference_curve(np.concatenate(sides), options["degree"], options["smoothing"])
        value, (damage_point, reference_point, t) = max_distance_to_curve(damage_xyz, coefficients)
    except (MeasurementError, np.linalg.LinAlgError) as error:
        raise MeasurementError("fit_failed", str(error), **diagnostics) from error
    return {"notch_max_depth": value}, {**diagnostics, "fit_rmse": rmse, "closest_reference_parameter": t}, {
        "reference_curve_coefficients_xyz": coefficients.tolist(),
        "deepest_damage_point_xyz": damage_point.tolist(),
        "nearest_reference_point_xyz": reference_point.tolist(),
    }
