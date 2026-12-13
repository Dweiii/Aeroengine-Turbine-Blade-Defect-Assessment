"""Read the saved DA-LGR interface without loading either upstream model."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REFERENCE = "rectified_mirrored_source_L"
XYZ_FRAME = "rectified_calibration_camera_1"
CLASSES = {"crack", "burn", "nick", "missing material"}


class MeasurementError(ValueError):
    def __init__(self, status, reason, **diagnostics):
        super().__init__(reason)
        self.status = status
        self.diagnostics = diagnostics


@dataclass
class Geometry:
    maps: dict
    uv: np.ndarray
    xyz: np.ndarray
    used_refined: np.ndarray

    def at_points(self, grid):
        u, v = self.uv.T
        return grid[v, u]

    def require(self, name):
        grid = self.maps.get(name)
        if grid is None or not grid.any():
            raise MeasurementError("insufficient_geometry", f"Missing or empty {name}")
        return grid


def _directory_name(value):
    if not isinstance(value, str) or not value or value in {".", ".."} or any(c in value for c in '/\\:'):
        raise ValueError(f"Invalid capture directory name: {value!r}")
    return value


def read_run(folder):
    with (Path(folder) / "run.json").open(encoding="utf-8-sig") as stream:
        run = json.load(stream)
    if run.get("stage") != "full":
        raise ValueError("DA-LGR must have completed the full stage with 3D output")
    if run.get("coordinate_system") != REFERENCE or run.get("xyz_frame") != XYZ_FRAME:
        raise ValueError("Unexpected DA-LGR coordinate system or XYZ frame")
    if not isinstance(run.get("xyz_unit"), str) or not run["xyz_unit"].strip():
        raise ValueError("DA-LGR run does not identify the XYZ unit")
    q = np.asarray(run["reference_to_xyz_q"], dtype=float)
    if q.shape != (4, 4) or not np.isfinite(q).all() or np.linalg.matrix_rank(q) != 4:
        raise ValueError("Invalid reference-to-XYZ matrix")
    ids = [_directory_name(item["capture_id"]) for item in run["captures"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Run contains no completed captures or duplicate capture IDs")
    return run


def load_geometry(run_folder, capture_id, instance, q):
    instance_id = instance["instance_id"]
    if type(instance_id) is not int or instance_id < 1:
        raise ValueError("Invalid instance ID")
    if instance["class_name"] not in CLASSES:
        raise ValueError(f"Unexpected defect class: {instance['class_name']}")
    path = Path(run_folder) / _directory_name(capture_id) / f"{instance_id:02d}"
    with np.load(path / "support.npz", allow_pickle=False) as archive:
        recovery = archive["recovery"]
        keys = ("context", "side", "mask", "edge_d", "edge_r")
        maps = {key: archive[key] for key in keys if key in archive}
    if recovery.ndim != 2 or recovery.dtype != bool or any(v.shape != recovery.shape for v in maps.values()):
        raise ValueError("Invalid recovery raster or inconsistent raster shapes")
    if any(grid.dtype != bool for key, grid in maps.items() if key != "side"):
        raise ValueError("Expected boolean 2D geometry rasters from DA-LGR")
    if "side" in maps and not np.isin(maps["side"], [-1, 0, 1]).all():
        raise ValueError("Unrecognized structural side label")
    if "context" in maps and np.any(recovery & ~maps["context"]):
        raise ValueError("Recovery pixels outside the instance context")

    with np.load(path / "geometry_3d.npz", allow_pickle=False) as archive:
        uv, xyz, disparity, refined = (archive[k] for k in ("uv", "xyz", "disparity_px", "used_refined"))
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.issubdtype(uv.dtype, np.integer):
        raise ValueError("Expected integer N×2 uv in (column, row) order")
    n = len(uv)
    if xyz.shape != (n, 3) or disparity.shape != (n,) or refined.shape != (n,) or refined.dtype != bool:
        raise ValueError("Inconsistent 3D output dimensions")
    h, w = recovery.shape
    if (uv < 0).any() or (uv >= (w, h)).any():
        raise ValueError("Recovered pixels outside the raster")
    u, v = uv.T
    if len(np.unique(v.astype(np.int64) * w + u)) != n or not recovery[v, u].all():
        raise ValueError("Duplicate or out-of-domain pixels in the XYZ archive")
    if not np.isfinite(xyz).all() or not np.isfinite(disparity).all() or (xyz[:, 2] <= 0).any() or (disparity <= 0).any():
        raise ValueError("Invalid XYZ or disparity in DA-LGR output")
    homogeneous = np.column_stack((uv, disparity, np.ones(n))) @ np.asarray(q, dtype=float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = homogeneous[:, :3] / homogeneous[:, 3, None]
    if not np.isfinite(projected).all() or not np.allclose(projected, xyz, rtol=2e-6, atol=1e-8):
        raise MeasurementError("invalid_calibration", "Saved XYZ does not match the run projection matrix")
    for key, expected in instance.get("geometry_pixels", {}).items():
        if key not in maps or int(maps[key].sum()) != expected:
            raise ValueError(f"Unexpected {key} pixel count for this instance")
    if instance.get("points_3d", n) != n:
        raise ValueError("Unexpected point count for this instance")
    return Geometry(maps, uv, xyz.astype(np.float64, copy=False), refined)
