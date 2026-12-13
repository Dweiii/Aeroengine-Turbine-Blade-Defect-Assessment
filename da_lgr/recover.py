"""Equations (17)–(18): recover only measurement-related visible geometry."""

import numpy as np

from .refine import REFINED
from .stereo import disparity_valid


def recover(support, initial, calibration, refinement=None):
    selected = initial.copy()
    refined = np.zeros_like(initial, dtype=bool)
    if refinement is not None:
        changed = refinement.status == REFINED
        x, y = refinement.uv[changed].T
        selected[y, x] = refinement.disparity[changed]
        refined[y, x] = True
    keep = support.recovery & disparity_valid(selected, *calibration.valid)
    y, x = np.nonzero(keep)
    uv = np.column_stack((x, y)).astype(np.int32)
    disparity = selected[y, x]
    xyz = calibration.reproject(uv, disparity)
    physically_valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    return {
        "uv": uv[physically_valid],
        "xyz": xyz[physically_valid],
        "disparity_px": disparity[physically_valid],
        "used_refined": refined[y, x][physically_valid],
    }
