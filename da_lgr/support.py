"""Equation (11): construct instance-specific targets and geometric support."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Support:
    context: np.ndarray
    domain: np.ndarray
    target: np.ndarray
    candidates: np.ndarray
    recovery: np.ndarray
    side: np.ndarray


def _dilate(mask, radius):
    size = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask.astype(np.uint8), kernel) != 0


def _disparity_ridges(edge, context, disparity, valid, min_jump):
    """Find coherent discontinuity candidates near the predicted contour."""
    smooth = cv2.medianBlur(np.where(valid, disparity, 0).astype(np.float32), 3)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    magnitude = np.hypot(gx, gy)
    safe = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    y, x = np.nonzero(context & safe & _dilate(edge, 6) & (magnitude >= min_jump / 3))
    normal = np.column_stack((gx[y, x], gy[y, x])) / magnitude[y, x, None]
    dx, dy = np.rint(normal).astype(np.intp).T
    peak = ((magnitude[y, x] >= magnitude[y + dy, x + dx])
            & (magnitude[y, x] > magnitude[y - dy, x - dx]))
    return np.column_stack((x[peak], y[peak])), normal[peak]


def _structural_sides(edge, context, disparity, valid, radius, min_jump):
    """Infer local sides where a contour has two separated, coherent disparity bands."""
    side = np.zeros(edge.shape, dtype=np.int8)
    y, x = np.nonzero(edge)
    if not len(x):
        return side
    xy = np.column_stack((x, y))
    height, width = edge.shape
    # Fit a local contour normal by PCA in a 7×7 patch around each edge pixel.
    j, i = np.mgrid[-3:4, -3:4]
    offsets = np.column_stack((i.ravel(), j.ravel()))
    xx = x[:, None] + offsets[:, 0]
    yy = y[:, None] + offsets[:, 1]
    inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    neighbors = inside & edge[yy.clip(0, height - 1), xx.clip(0, width - 1)]
    count = neighbors.sum(axis=1)
    mean = (neighbors @ offsets) / np.maximum(count, 1)[:, None]
    centered = offsets[None, :, :] - mean[:, None, :]
    cov = centered.transpose(0, 2, 1) @ (centered * neighbors[:, :, None])
    eigenvalues, axes = np.linalg.eigh(cov)
    normal = axes[:, :, 0]
    linear = (count >= 4) & (eigenvalues[:, 1] >= 4 * np.maximum(eigenvalues[:, 0], 1e-6))
    # A thick or broken predicted edge can lack a reliable tangent. The initial
    # disparity supplies candidate normals within a narrow band around the edge.
    ridge_xy, ridge_normal = _disparity_ridges(edge, context, disparity, valid, min_jump)
    xy = np.concatenate((xy[linear], ridge_xy))
    normal = np.concatenate((normal[linear], ridge_normal))
    ridge_candidate = np.arange(len(xy)) >= int(linear.sum())

    offsets = np.array([2, 4, 6])
    probes = xy[:, None, None, :] + (normal[:, None, None, :] * offsets[None, None, :, None]
                                    * np.array([1, -1])[None, :, None, None])
    px, py = np.rint(probes).astype(np.intp).transpose(3, 0, 1, 2)
    inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    px, py = px.clip(0, width - 1), py.clip(0, height - 1)
    sample_ok = inside & valid[py, px] & context[py, px]
    sample_ok &= ridge_candidate[:, None, None] | ~edge[py, px]
    usable = (sample_ok.sum(axis=2) >= 2).all(axis=1)
    bands = np.where(sample_ok[usable], disparity[py[usable], px[usable]], np.nan)
    med = np.nanmedian(bands, axis=2)
    spread = np.nanmax(bands, axis=2) - np.nanmin(bands, axis=2)
    gap = np.abs(med[:, 0] - med[:, 1])
    separated = (gap >= min_jump) & (gap >= spread.max(axis=1) + 0.5)
    anchors = xy[usable][separated]
    if not len(anchors):
        return side
    # Prefer the measured contour tangent if both methods selected the same pixel.
    anchors, unique = np.unique(anchors, axis=0, return_index=True)
    bands_med = med[separated][unique]
    near = bands_med.max(axis=1)
    far = bands_med.min(axis=1)
    orient = normal[usable][separated][unique] * np.where(bands_med[:, :1] > bands_med[:, 1:], 1, -1)
    anchor_image = np.ones(edge.shape, np.uint8)
    ax, ay = anchors.T
    anchor_image[ay, ax] = 0
    distance, labels = cv2.distanceTransformWithLabels(
        anchor_image, cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL,
    )
    anchor_ids = np.empty(len(anchors) + 1, dtype=np.intp)
    anchor_ids[labels[ay, ax]] = np.arange(len(anchors))
    qy, qx = np.nonzero(context & valid & (distance <= radius))
    indices = anchor_ids[labels[qy, qx]]
    rel = np.column_stack((qx, qy)) - anchors[indices]
    signed = np.sum(rel * orient[indices], axis=1)
    margin = np.maximum(0.5, (near[indices] - far[indices]) * 0.2)
    midpoint = (near[indices] + far[indices]) / 2
    values = disparity[qy, qx]
    is_leaf = (signed >= -1) & (values > midpoint + margin)
    is_background = (signed <= 1) & (values < midpoint - margin)
    side[qy[is_leaf], qx[is_leaf]] = 1
    side[qy[is_background], qx[is_background]] = -1
    return side


def build_support(geometry, disparity, valid, target_radius, recovery_radius, side_min_jump_px):
    if target_radius < 0 or recovery_radius < max(6, target_radius) or side_min_jump_px <= 0:
        raise ValueError("Invalid support radii or structural disparity threshold")
    context = geometry.context
    empty = np.zeros_like(context)
    edge_d = geometry.maps.get("edge_d", empty)
    edge_r = geometry.maps.get("edge_r", empty)
    if geometry.surface:
        mask = geometry.maps.get("mask", empty)
        target = context & (mask | _dilate(edge_d, target_radius))
        recovery = context & (mask | edge_d)
        side = np.zeros(context.shape, dtype=np.int8)
    else:
        edge = edge_d | edge_r
        side = _structural_sides(edge, context, disparity, valid, recovery_radius + 2, side_min_jump_px)
        target = context & _dilate(edge, target_radius) & (side >= 0)
        recovery = context & _dilate(edge, recovery_radius) & (side == 1)
    candidates = context & valid
    return Support(context, candidates | target, target, candidates, recovery, side)
