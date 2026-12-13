"""Estimate missing healthy surface area, manuscript equations (24)–(25)."""

import numpy as np
import shapely
from numpy.polynomial import polynomial as poly
from scipy.ndimage import distance_transform_edt
from scipy.stats import theilslopes
from shapely.errors import GEOSException
from shapely.geometry import Polygon
from shapely.validation import explain_validity

from .geometry_io import MeasurementError
from .notch import locate_boundary, _profile
from .surface import triangle_areas


def _leaf_direction(boundary, side, radius, minimum_agreement):
    near_damage = distance_transform_edt(~boundary.damage) <= radius
    v, u = np.nonzero((side != 0) & near_damage)
    local = boundary.local(np.column_stack((u, v)))
    profile = boundary.damage_profile
    offset = local[:, 1] - np.interp(local[:, 0], profile[:, 0], profile[:, 1])
    keep = ((local[:, 0] >= profile[0, 0]) & (local[:, 0] <= profile[-1, 0])
            & (np.abs(offset) >= 1.5) & (np.abs(offset) <= radius))
    votes = side[v[keep], u[keep]] * np.sign(offset[keep])
    direction = 1 if votes.sum() > 0 else -1
    agreement = float(np.mean(votes == direction)) if len(votes) else 0.0
    diagnostics = {"leaf_side_votes": len(votes), "leaf_side_agreement": agreement}
    if len(votes) < 8 or agreement < minimum_agreement:
        raise MeasurementError("insufficient_geometry", "Leaf-side direction near the damage is ambiguous", **diagnostics)
    return direction, diagnostics


def _oriented_region(along, damaged, healthy, leaf_direction, boundary):
    # Split where the profiles intersect. An extension on the observed blade
    # side of the damaged edge does not represent missing material.
    signed = (damaged - healthy) * leaf_direction
    crossing = signed[:-1] * signed[1:] < 0
    left = np.flatnonzero(crossing)
    roots = along[left] - signed[left] * (along[left + 1] - along[left]) / (signed[left + 1] - signed[left])
    t = np.sort(np.r_[along, roots])
    d, h = np.interp(t, along, damaged), np.interp(t, along, healthy)
    at_root = np.isin(t, roots)
    h[at_root] = d[at_root]
    differences = (d - h) * leaf_direction
    differences[np.abs(differences) < 1e-10] = 0
    signed_area = 0.5 * (differences[:-1] + differences[1:]) * np.diff(t)
    area_total = np.abs(signed_area).sum()
    wrong_fraction = float(-signed_area[signed_area < 0].sum() / area_total) if area_total > 0 else 0.0
    indices = np.flatnonzero(signed_area > 0)
    sections = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1) if len(indices) else []
    polygons = []
    for section in sections:
        # Split also at a tangency where adjacent regions touch at just a point.
        pieces = np.split(section, np.flatnonzero(differences[section[1:]] == 0) + 1)
        for piece in pieces:
            span = slice(piece[0], piece[-1] + 2)
            outline = np.concatenate((np.column_stack((t[span], d[span])),
                                      np.column_stack((t[span], h[span]))[::-1]))
            polygon = Polygon(outline @ boundary.axes + boundary.origin)
            if not polygon.is_valid:
                raise MeasurementError("fit_failed", f"Invalid missing region: {explain_validity(polygon)}")
            polygons.append(polygon)
    return shapely.union_all(polygons), wrong_fraction


def _corner_candidate(sides, ends, options):
    local_sides = [points[np.abs(points[:, 0] - end) <= options["corner_window_px"]]
                   for points, end in zip(sides, ends)]
    stats = {"corner_reference_bins_by_side": [len(points) for points in local_sides]}
    if any(len(points) < 4 or np.ptp(points[:, 0]) < 4 for points in local_sides):
        return None, {**stats, "corner_rejected": "insufficient local reference span"}
    # Fit each side independently, with the same along-edge coordinate used
    # for the observed damage profile. Median slopes reduce isolated raster noise.
    lines = np.array([theilslopes(points[:, 1], points[:, 0], method="joint")[:2]
                      for points in local_sides])
    slopes, offsets = lines.T
    residuals = [float(np.sqrt(np.mean((points[:, 1] - slope * points[:, 0] - intercept) ** 2)))
                 for points, (slope, intercept) in zip(local_sides, lines)]
    turn = float(abs(np.diff(np.arctan(slopes))[0]) * 180 / np.pi)
    stats.update(corner_turn_deg=turn, corner_fit_rmse_px=residuals)
    if turn < options["corner_min_turn_deg"]:
        return None, {**stats, "corner_rejected": "reference directions are nearly continuous"}
    if max(residuals) > options["corner_max_fit_rmse_px"]:
        return None, {**stats, "corner_rejected": "local line residual is too large"}
    vertex_t = (offsets[1] - offsets[0]) / (slopes[0] - slopes[1])
    fraction = float((vertex_t - ends[0]) / np.ptp(ends))
    stats["corner_along_fraction"] = fraction
    margin = options["corner_min_leg_fraction"]
    if not margin <= fraction <= 1 - margin:
        return None, {**stats, "corner_rejected": "intersection falls outside the damage interval"}
    vertex = np.array([vertex_t, slopes[0] * vertex_t + offsets[0]])
    return (vertex, lines), stats


def _domain_for_profile(boundary, healthy, direction, boundary_options, options):
    damage = boundary.damage_profile
    connector = np.abs(healthy[[0, -1], 1] - damage[[0, -1], 1])
    diagnostics = {"closure_connector_px": connector.tolist()}
    if max(connector) > boundary_options["max_junction_gap_px"]:
        raise MeasurementError("fit_failed", "Healthy edge misses a damage junction", **diagnostics)
    t, y = healthy.T
    d = np.interp(t, damage[:, 0], damage[:, 1])
    polygon, fraction = _oriented_region(t, d, y, direction, boundary)
    diagnostics["wrong_side_area_fraction"] = fraction
    if fraction > options["max_wrong_side_fraction"] or polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
        raise MeasurementError("fit_failed", "Reference extension does not bound a credible missing region", **diagnostics)
    diagnostics["missing_region_area_px2"] = polygon.area
    return polygon, diagnostics


def smooth_reference_profile(sides, ends, sample_t):
    normal = np.concatenate(sides)
    center, span = ends.mean(), np.ptp(ends)
    design = poly.polyvander((normal[:, 0] - center) / span, 2)
    fit, _, rank, _ = np.linalg.lstsq(design, normal[:, 1], rcond=None)
    if rank != 3:
        raise MeasurementError("fit_failed", "Image-plane reference edge fit is rank deficient")
    rmse = float(np.sqrt(np.mean((design @ fit - normal[:, 1]) ** 2)))
    return np.column_stack((sample_t, poly.polyval((sample_t - center) / span, fit))), rmse


def missing_polygon(boundary, side, boundary_options, options):
    damage = boundary.damage_profile
    if boundary.diagnostics["largest_damage_profile_gap_px"] > options["max_damage_gap_px"]:
        raise MeasurementError("insufficient_geometry", "Damage profile has a gap too large to close reliably", **boundary.diagnostics)
    ends = damage[[0, -1], 0]
    span = ends[1] - ends[0]
    sides = [_profile(boundary.local(uv), boundary_options["profile_bin_px"]) for uv in boundary.reference_uv]
    if min(map(len, sides)) < 3:
        raise MeasurementError("insufficient_geometry", "Need three reference profile bins on each side", **boundary.diagnostics)
    n = np.unique(np.r_[damage[:, 0], np.linspace(*ends, int(np.ceil(span)) + 1)])
    diagnostics = boundary.diagnostics.copy()
    try:
        direction, side_diagnostics = _leaf_direction(boundary, side, options["side_vote_radius_px"],
                                                     options["min_side_agreement"])
        diagnostics.update(side_diagnostics)
        if options["reference_mode"] == "auto":
            candidate, stats = _corner_candidate(sides, ends, options)
            diagnostics.update(stats)
            if candidate is not None:
                vertex, lines = candidate
                depth = (np.interp(vertex[0], damage[:, 0], damage[:, 1]) - vertex[1]) * direction
                if 0 < depth <= 0.75 * span:
                    n_corner = np.unique(np.r_[n, vertex[0]])
                    chosen = lines[(n_corner > vertex[0]).astype(int)]
                    healthy = np.column_stack((n_corner, chosen[:, 0] * n_corner + chosen[:, 1]))
                    try:
                        polygon, details = _domain_for_profile(boundary, healthy, direction, boundary_options, options)
                    except MeasurementError as error:
                        diagnostics["corner_rejected"] = str(error)
                    else:
                        corner_uv = vertex @ boundary.axes + boundary.origin
                        return polygon, {**diagnostics, **details, "reference_mode_used": "corner"}, healthy, corner_uv
                else:
                    diagnostics["corner_rejected"] = "intersection lacks support on the missing side"

        healthy, diagnostics["reference_edge_fit_rmse_px"] = smooth_reference_profile(sides, ends, n)
        polygon, details = _domain_for_profile(boundary, healthy, direction, boundary_options, options)
    except MeasurementError as error:
        raise MeasurementError(error.status, str(error), **{**diagnostics, **error.diagnostics}) from error
    return polygon, {**diagnostics, **details, "reference_mode_used": "smooth"}, healthy, None


def _quadratic(uv):
    x, y = uv.T
    return np.column_stack((np.ones(len(uv)), x, y, x * x, x * y, y * y))


def fit_surface(uv, xyz, max_condition):
    center = uv.mean(axis=0)
    scale = uv.std(axis=0)
    if (scale <= 0).any():
        raise MeasurementError("fit_failed", "Healthy samples do not cover two image directions")
    design = _quadratic((uv - center) / scale)
    coefficients, _, rank, singular = np.linalg.lstsq(design, xyz, rcond=None)
    if rank != 6:
        raise MeasurementError("fit_failed", "Healthy surface fit is rank deficient", fit_rank=int(rank))
    condition = float(singular[0] / singular[-1])
    if condition > max_condition:
        raise MeasurementError("fit_failed", "Healthy surface fit is ill conditioned", fit_condition=condition)
    residual = np.linalg.norm(design @ coefficients - xyz, axis=1)
    return coefficients, center, scale, condition, float(np.sqrt(np.mean(residual ** 2)))


def triangulate_region(polygon, step):
    xmin, ymin, xmax, ymax = polygon.bounds
    x, y = np.meshgrid(np.arange(xmin, xmax, step), np.arange(ymin, ymax, step))
    # Tiling adds interior samples at a controlled resolution before each tile's
    # constrained triangulation. Clipped tiles preserve concavities and holes.
    tiles = shapely.box(x.ravel(), y.ravel(), x.ravel() + step, y.ravel() + step)
    tiles = shapely.get_parts(shapely.intersection(polygon, tiles))
    pieces = tiles[shapely.get_type_id(tiles) == 3]
    triangles = shapely.get_parts(shapely.constrained_delaunay_triangles(pieces))
    if not len(triangles) or not np.isclose(shapely.area(triangles).sum(), polygon.area, rtol=1e-8, atol=1e-8):
        raise MeasurementError("fit_failed", "Failed to mesh the complete closed missing region")
    coordinates = shapely.get_coordinates(triangles).reshape(-1, 4, 2)
    return coordinates[:, :3]


def material_loss(geometry, boundary_options, options):
    boundary = locate_boundary(geometry, boundary_options)
    diagnostics = boundary.diagnostics.copy()
    try:
        if "side" not in geometry.maps:
            raise MeasurementError("insufficient_geometry", "Missing DA-LGR structural side map")
        polygon, diagnostics, reference_edge, corner_uv = missing_polygon(
            boundary, geometry.maps["side"], boundary_options, options)
        guard = options["healthy_guard_px"]
        u, v = geometry.uv.T
        near_damage = geometry.at_points(distance_transform_edt(~boundary.damage)) <= guard
        in_missing_region = shapely.intersects_xy(polygon.buffer(guard), u, v)
        healthy = (geometry.at_points(geometry.maps["side"]) == 1) & ~near_damage & ~in_missing_region
        uv, xyz = geometry.uv[healthy], geometry.xyz[healthy]
        diagnostics["healthy_points"] = len(uv)
        if len(uv) < options["min_healthy_points"]:
            raise MeasurementError("insufficient_geometry", "Too few observed healthy leaf-side samples")
        local = boundary.local(uv)
        transverse_span = np.ptp(local[:, 1])
        diagnostics["healthy_transverse_span_px"] = float(transverse_span)
        if transverse_span < options["min_healthy_span_px"]:
            raise MeasurementError("insufficient_geometry", "Healthy samples lie in a narrow strip")
        coefficients, center, scale, condition, rmse = fit_surface(uv, xyz, options["max_fit_condition"])
        mesh_uv = triangulate_region(polygon, options["mesh_step_px"])
        mesh = (_quadratic((mesh_uv.reshape(-1, 2) - center) / scale) @ coefficients).reshape(-1, 3, 3)
        areas = triangle_areas(mesh)
        if not np.isfinite(areas).all() or areas.sum() <= 0:
            raise MeasurementError("fit_failed", "Estimated healthy surface has no finite positive area")
    except MeasurementError as error:
        raise MeasurementError(error.status, str(error), **{**diagnostics, **error.diagnostics}) from error
    except (GEOSException, np.linalg.LinAlgError) as error:
        raise MeasurementError("fit_failed", str(error), **diagnostics) from error
    return {"material_loss_reference_area": float(areas.sum())}, {
        **diagnostics, "fit_condition": condition, "fit_rmse": rmse, "triangles": len(areas),
    }, {
        "missing_outlines_uv": [list(map(list, part.exterior.coords)) for part in shapely.get_parts(polygon)],
        "reference_edge_uv": (reference_edge @ boundary.axes + boundary.origin).tolist(),
        "corner_uv": corner_uv.tolist() if corner_uv is not None else None,
        "surface_coefficients_xyz": coefficients.tolist(), "uv_center": center.tolist(), "uv_scale": scale.tolist(),
    }
