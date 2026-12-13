"""Calibration and reference-view transforms for the paired 720×720 dataset."""

from pathlib import Path

import cv2
import numpy as np

REFERENCE = "rectified_mirrored_source_L"
XYZ_FRAME = "rectified_calibration_camera_1"


def read_image(path: Path, flags=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


class StereoCalibration:
    def __init__(self, path, size_wh, unit):
        self.path = Path(path)
        self.width, self.height = size_wh
        self.unit = unit
        if self.width != self.height:
            raise ValueError("This dataset calibration expects square images")
        fs = cv2.FileStorage(self.path.read_text(encoding="utf-8-sig"),
                             cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        try:
            keys = ("M1", "D1", "M2", "D2", "R1", "R2", "P1", "P2", "Q")
            matrices = {key: fs.getNode(key).mat() for key in keys}
        finally:
            fs.release()
        if any(mat is None or not np.isfinite(mat).all() for mat in matrices.values()):
            raise ValueError(f"Invalid calibration matrices: {path}")
        self.p1, self.p2, self.q = (matrices[key] for key in ("P1", "P2", "Q"))
        if self.p2[0, 3] >= 0 or not np.isclose(self.p2[1, 3], 0.0):
            raise ValueError("Expected horizontally rectified calibration with positive left disparity")
        # u_camera_1 = width - 1 - u_reference + disparity.
        reference_to_camera_1 = np.array([[-1, 0, 1, self.width - 1], [0, 1, 0, 0],
                                          [0, 0, 1, 0], [0, 0, 0, 1]])
        self.reference_q = self.q @ reference_to_camera_1
        self.cameras = [tuple(matrices[key + i] for key in ("M", "D", "R", "P"))
                        for i in ("1", "2")]
        # Build inverse maps from output pixels directly into native image coordinates.
        self.maps = []
        self.valid = []
        for camera in reversed(self.cameras):
            x, y = cv2.initUndistortRectifyMap(*camera, (self.width, self.height), cv2.CV_32FC1)
            mx = np.ascontiguousarray(y[:, ::-1])
            my = np.ascontiguousarray(self.height - 1 - x[:, ::-1])
            self.maps.append((mx, my))
            self.valid.append((mx >= 0) & (mx <= self.width - 1)
                              & (my >= 0) & (my <= self.height - 1))

    @property
    def shape(self):
        return self.height, self.width

    def rectify_pair(self, source_left, source_right):
        if source_left.shape[:2] != self.shape or source_right.shape[:2] != self.shape:
            raise ValueError("Input size does not match this calibration")
        return tuple(cv2.remap(image, *maps, cv2.INTER_LINEAR)
                     for image, maps in zip((source_left, source_right), self.maps))

    def reference_pixels(self, xy):
        """Map native source _L pixel centers to the mirrored rectified reference."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if not len(xy):
            return xy
        rotated = np.column_stack((self.height - 1 - xy[:, 1], xy[:, 0]))
        m, d, r, p = self.cameras[1]
        rectified = cv2.undistortPointsIter(
            rotated[:, None, :], m, d, r, p,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-9),
        ).reshape(-1, 2)
        rectified[:, 0] = self.width - 1 - rectified[:, 0]
        return rectified

    def warp_reference_mask(self, mask, preserve_edges=False):
        if mask.shape != self.shape:
            raise ValueError("Geometry raster size does not match native source _L")
        result = cv2.remap(mask.astype(np.uint8), *self.maps[0], cv2.INTER_NEAREST) != 0
        if preserve_edges:
            y, x = np.nonzero(mask)
            xy = np.rint(self.reference_pixels(np.column_stack((x, y)))).astype(np.int64)
            x, y = xy.T
            inside = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
            result[y[inside], x[inside]] = True
        return result & self.valid[0]

    def reproject(self, xy, disparity):
        """Return XYZ in the rectified calibration camera 1 frame using Q."""
        coordinates = np.column_stack((xy, disparity, np.ones(len(xy))))
        homogeneous = coordinates @ self.reference_q.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return homogeneous[:, :3] / homogeneous[:, 3, None]


def disparity_valid(disparity, left_valid, right_valid):
    """Check both rectified views at the subpixel correspondence location."""
    height, width = disparity.shape
    y, x = np.indices((height, width), sparse=True)
    right_x = x - disparity
    valid = (left_valid & np.isfinite(disparity) & (disparity > 0)
             & (right_x >= 0) & (right_x <= width - 1))
    safe_x = np.where(valid, right_x, 0)
    lo, hi = np.floor(safe_x).astype(np.intp), np.ceil(safe_x).astype(np.intp)
    return valid & right_valid[y, lo] & right_valid[y, hi]
