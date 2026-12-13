# Aeroengine Turbine Blade Defect Assessment

Core algorithms for defect parsing, local 3D recovery, and geometric measurement.

## dfr_mgp

Reuses detector features to identify defect regions and edges.

- [detector.py](dfr_mgp/detector.py) Extracts detections and multiscale features.
- [roi.py](dfr_mgp/roi.py) Defines and aligns regions of interest and maps predictions back to the input image.
- [model.py](dfr_mgp/model.py) Fuses features and predicts defect masks, damage edges, and healthy reference edges.
- [losses.py](dfr_mgp/losses.py) Computes the joint loss for region and edge predictions.

## da_lgr

Uses defect geometry to refine local stereo disparity and recover 3D points for measurement.

- [support.py](da_lgr/support.py) Builds local support regions and identifies the blade side of an edge.
- [refine.py](da_lgr/refine.py) Refines disparity at key pixels using defect geometry.
- [recover.py](da_lgr/recover.py) Reconstructs 3D points at locations needed for measurement.
- [stereo.py](da_lgr/stereo.py) Handles stereo rectification, disparity validation, and 3D reprojection.

## defect_measurement

Measures defects using 2D regions and edges together with recovered 3D points.

- [geometry_io.py](defect_measurement/geometry_io.py) Loads and validates 2D and 3D geometry for each defect.
- [surface.py](defect_measurement/surface.py) Computes crack length, maximum perpendicular deviation, and burn surface area.
- [notch.py](defect_measurement/notch.py) Fits a healthy edge curve and measures maximum notch depth.
- [material_loss.py](defect_measurement/material_loss.py) Estimates the missing area on a fitted healthy surface.
- [grading.py](defect_measurement/grading.py) Assigns defect severity grades using supplied rules.

## Core Dependencies

NumPy, OpenCV, PyTorch, torchvision, SciPy, and Shapely 2.1 or later. The DFR-MGP detector adapter expects a compatible LFD-YOLO implementation based on Ultralytics.

## Citation

If you use this code in your research, please cite this repository using [CITATION.cff](CITATION.cff).

## License

The source code is released under the [Apache License 2.0](LICENSE).
