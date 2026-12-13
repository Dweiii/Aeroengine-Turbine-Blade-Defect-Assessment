"""Equations (12)–(16): class-aware local residual matching."""

from dataclasses import dataclass, field

import cv2
import numpy as np


NO_INITIAL = 0
INSUFFICIENT = 1
FLAT_COST = 2
KEPT_INITIAL = 3
REFINED = 4
STATUS = {
    NO_INITIAL: "no_valid_initial",
    INSUFFICIENT: "insufficient_matching_support",
    FLAT_COST: "flat_matching_cost",
    KEPT_INITIAL: "zero_residual",
    REFINED: "nonzero_residual",
}


def _census(gray, valid, size):
    radius = size // 2
    height, width = gray.shape
    center = gray[radius:height - radius, radius:width - radius]
    bits = np.zeros(gray.shape, dtype=np.uint32 if size <= 5 else np.uint64)
    target = bits[radius:height - radius, radius:width - radius]
    for dy in range(size):
        for dx in range(size):
            if (dy, dx) == (radius, radius):
                continue
            target <<= 1
            target |= gray[dy:dy + center.shape[0], dx:dx + center.shape[1]] < center
    safe = cv2.erode(valid.astype(np.uint8), np.ones((size, size), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    return bits, safe


def _hamming(a, b):
    bits = a ^ b
    # Count the set bits in parallel inside each 32- or 64-bit Census word.
    if bits.dtype == np.uint32:
        pairs, fours, bytes_, sum_bytes, shift = (
            0x55555555, 0x33333333, 0x0F0F0F0F, 0x01010101, 24,
        )
    else:
        pairs, fours, bytes_, sum_bytes, shift = (
            0x5555555555555555, 0x3333333333333333, 0x0F0F0F0F0F0F0F0F,
            0x0101010101010101, 56,
        )
    bits -= (bits >> 1) & pairs
    bits = (bits & fours) + ((bits >> 2) & fours)
    bits = (bits + (bits >> 4)) & bytes_
    return (bits * sum_bytes >> shift).astype(np.int32)


@dataclass
class MatchCosts:
    residuals: np.ndarray
    costs: np.ndarray
    origin_yx: tuple[int, int] = (0, 0)
    common: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.common = np.isfinite(self.costs).all(axis=0)


def _descriptor_crop(image, valid, top, bottom, x0, x1, size):
    radius = size // 2
    y = max(0, top - radius)
    x = max(0, x0 - radius)
    roi = np.s_[y:bottom + radius, x:x1 + radius]
    gray = cv2.cvtColor(image[roi], cv2.COLOR_BGR2GRAY)
    descriptor, safe = _census(gray, valid[roi], size)
    return descriptor, safe, y, x


def build_match_costs(left, right, disparity, valid, left_valid, right_valid,
                      census_size, residual_radius_px, residual_step_px):
    """Compute Hamming costs at u_q − (d_init(q) + k), shared by all instances."""
    if census_size not in (3, 5, 7):
        raise ValueError("Census window must be 3, 5 or 7 pixels")
    if min(disparity.shape) < census_size:
        raise ValueError("Input is smaller than the Census window")
    if residual_step_px <= 0 or residual_radius_px < 0:
        raise ValueError("Invalid residual search radius or step")
    steps = round(residual_radius_px / residual_step_px)
    if not np.isclose(steps * residual_step_px, residual_radius_px):
        raise ValueError("Residual radius must be a multiple of the step")
    # Prefer zero, then the smallest absolute residual when scores tie.
    grid = np.arange(-steps, steps + 1, dtype=np.float32) * residual_step_px
    residuals = grid[np.argsort(np.abs(grid), kind="stable")]
    y, x = np.nonzero(valid & np.isfinite(disparity))
    if not len(x):
        return MatchCosts(residuals, np.empty((len(residuals), 0, 0), np.float32))

    y0, y1 = int(y.min()), int(y.max()) + 1
    x0, x1 = int(x.min()), int(x.max()) + 1
    width = disparity.shape[1]
    costs = np.full((len(residuals), y1 - y0, x1 - x0), np.inf, np.float32)
    initial = disparity[y, x]
    # Bound both images independently. The right bound includes the entire residual
    # search and both integer brackets of the subpixel lookup.
    right_min = np.min(x - (initial + grid[-1]))
    right_max = np.max(x - (initial + grid[0]))
    if right_max < 0 or right_min > width - 1:
        return MatchCosts(residuals, costs, (y0, x0))
    xr0 = int(np.floor(max(0, right_min)))
    xr1 = int(np.ceil(min(width - 1, right_max))) + 1
    ldesc, lok, ly, lx = _descriptor_crop(left, left_valid, y0, y1, x0, x1, census_size)
    rdesc, rok, ry, rx = _descriptor_crop(right, right_valid, y0, y1, xr0, xr1, census_size)
    keep_left = lok[y - ly, x - lx]
    y, x, initial = y[keep_left], x[keep_left], initial[keep_left]
    descriptors = ldesc[y - ly, x - lx]
    for index, residual in enumerate(residuals):
        candidate = initial + residual
        right_x = x - candidate
        keep = (candidate > 0) & (right_x >= 0) & (right_x <= width - 1)
        original = np.flatnonzero(keep)
        ya, xa, xr = y[original], x[original], right_x[original]
        lo, hi = np.floor(xr).astype(np.intp), np.ceil(xr).astype(np.intp)
        keep = rok[ya - ry, lo - rx] & rok[ya - ry, hi - rx]
        a = descriptors[original[keep]]
        ya, xa, xr, lo, hi = (v[keep] for v in (ya, xa, xr, lo, hi))
        c0 = _hamming(a, rdesc[ya - ry, lo - rx])
        c1 = _hamming(a, rdesc[ya - ry, hi - rx])
        costs[index, ya - y0, xa - x0] = c0 + (xr - lo) * (c1 - c0)
    return MatchCosts(residuals, costs, (y0, x0))


@dataclass
class Refinement:
    uv: np.ndarray
    disparity: np.ndarray
    residual: np.ndarray
    status: np.ndarray


def refine(geometry, support, initial, matching, support_size, spatial_sigma_px,
           rho_cross, rho_amb, tau_disp_px, lambda_init, category=True, compatibility=True):
    if (support_size < 3 or support_size % 2 != 1 or spatial_sigma_px <= 0
            or tau_disp_px <= 0 or lambda_init < 0 or not 0 < rho_cross < 1
            or not 0 <= rho_amb < 1):
        raise ValueError("Invalid local support or refinement parameters")
    y, x = np.nonzero(support.target)
    uv = np.column_stack((x, y)).astype(np.int32)
    status = np.full(len(x), NO_INITIAL, np.uint8)
    residual = np.full(len(x), np.nan, np.float32)
    result = np.full(len(x), np.nan, np.float32)
    active = np.flatnonzero(support.candidates[y, x])
    status[active] = INSUFFICIENT
    result[active] = initial[y[active], x[active]]
    residual[active] = 0
    y0, x0 = matching.origin_yx
    height, width = matching.common.shape
    inside_cost = ((y[active] >= y0) & (y[active] < y0 + height)
                   & (x[active] >= x0) & (x[active] < x0 + width))
    active = active[inside_cost]
    if not len(active):
        return Refinement(uv, result, residual, status)
    y, x = y[active], x[active]
    d = initial[y, x]
    # Compare the candidate residuals using the same set of valid support pixels.
    common = support.candidates[y0:y0 + height, x0:x0 + width] & matching.common
    weighted_cost = np.zeros((len(matching.residuals), len(active)), np.float32)
    weight_sum = np.zeros(len(active), np.float32)
    count = np.zeros(len(active), np.int32)
    radius = support_size // 2
    if geometry.surface:
        empty = np.zeros(initial.shape, bool)
        mask = geometry.maps.get("mask", empty)
        edge = geometry.maps.get("edge_d", empty)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            qy, qx = y + dy - y0, x + dx - x0
            inside = ((qx >= 0) & (qx < width) & (qy >= 0) & (qy < height))
            indices = np.flatnonzero(inside & common[qy.clip(0, height - 1), qx.clip(0, width - 1)])
            if not len(indices):
                continue
            qy, qx = qy[indices], qx[indices]
            py, px = y[indices], x[indices]
            neighbor_y, neighbor_x = qy + y0, qx + x0
            spatial = np.exp(-(dx * dx + dy * dy) / (2 * spatial_sigma_px ** 2))
            weights = np.full(len(indices), spatial, dtype=np.float32)
            if compatibility:
                weights *= np.exp(-np.abs(d[indices] - initial[neighbor_y, neighbor_x]) / tau_disp_px)
            if category and geometry.surface:
                crosses = mask[py, px] != mask[neighbor_y, neighbor_x]
                # Sample the segment interior so crossing an open Edge-D has an effect too.
                segments = max(abs(dx), abs(dy))
                for step in range(1, segments):
                    crosses |= edge[py + round(dy * step / segments),
                                    px + round(dx * step / segments)]
                weights[crosses] *= rho_cross
            elif category:
                p_side, q_side = support.side[py, px], support.side[neighbor_y, neighbor_x]
                same = (p_side == 1) & (q_side == 1)
                across = (p_side * q_side) == -1
                weights *= np.where(same, 1.0, np.where(across, 0.0, rho_amb))
            count[indices] += weights > 1e-6
            weight_sum[indices] += weights
            weighted_cost[:, indices] += matching.costs[:, qy, qx] * weights
    cost = weighted_cost / (weight_sum[None, :] + 1e-6)
    fits = np.isfinite(matching.costs[:, y - y0, x - x0])
    evidence = (count >= 3) & (weight_sum > 1e-6) & (fits.sum(axis=0) >= 2)
    spread = (np.where(fits, cost, -np.inf).max(axis=0)
              - np.where(fits, cost, np.inf).min(axis=0))
    status[active[evidence & (spread <= 1e-6)]] = FLAT_COST
    update = evidence & (spread > 1e-6)
    score = np.where(fits, cost + lambda_init * matching.residuals[:, None] ** 2, np.inf)
    winner = score[:, update].argmin(axis=0)
    k = matching.residuals[winner]
    indices = active[update]
    result[indices] += k
    residual[indices] = k
    status[indices] = np.where(k == 0, KEPT_INITIAL, REFINED)
    return Refinement(uv, result, residual, status)
