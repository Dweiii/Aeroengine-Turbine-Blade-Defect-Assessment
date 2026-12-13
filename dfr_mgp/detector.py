from dataclasses import dataclass
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch


@dataclass
class ImageTransform:
    height: int
    width: int
    scale_x: float
    scale_y: float
    pad_x: int
    pad_y: int

    def to_model(self, box):
        return (box * box.new_tensor([self.scale_x, self.scale_y] * 2)
                + box.new_tensor([self.pad_x, self.pad_y] * 2))

    def to_native(self, box):
        xyxy = ((box - box.new_tensor([self.pad_x, self.pad_y] * 2))
                / box.new_tensor([self.scale_x, self.scale_y] * 2))
        limits = box.new_tensor([self.width, self.height] * 2)
        return torch.minimum(xyxy.clamp_min(0), limits)


@dataclass
class Detection:
    class_id: int
    score: float
    box: tuple


def letterbox(rgb, size):
    height, width = rgb.shape[:2]
    scale = min(size / width, size / height)
    resized_w, resized_h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - resized_w) // 2, (size - resized_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + resized_h, left:left + resized_w] = cv2.resize(rgb, (resized_w, resized_h))
    transform = ImageTransform(height, width, resized_w / width, resized_h / height, left, top)
    return torch.from_numpy(canvas).permute(2, 0, 1), transform


def normalise_name(name):
    name = " ".join(name.lower().replace("_", " ").replace("-", " ").split())
    return {"notch": "nick", "material loss": "missing material"}.get(name, name)


def load_local_ultralytics(repo, project_root, output_root=None):
    repo = Path(repo).resolve()
    if not (repo / "ultralytics" / "__init__.py").is_file():
        raise FileNotFoundError(f"Local Ultralytics source missing: {repo}")
    if "ultralytics" not in sys.modules:
        base = Path(output_root) if output_root else Path(project_root) / "runs" / "dfr_mgp"
        runtime = base / "_runtime"
        for name, env in (("ultralytics", "YOLO_CONFIG_DIR"), ("matplotlib", "MPLCONFIGDIR")):
            folder = runtime / name
            folder.mkdir(parents=True, exist_ok=True)
            os.environ[env] = str(folder)
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_VERBOSE"] = "false"
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(repo))
    module = importlib.import_module("ultralytics")
    if Path(module.__file__).resolve().parent != repo / "ultralytics":
        raise RuntimeError(f"Different Ultralytics already imported: {module.__file__}")
    return module


class FrozenDetector:
    def __init__(self, cfg, project_root, names, device, output_root=None):
        weights = Path(cfg["weights"]).resolve(strict=True)
        package = load_local_ultralytics(cfg["repo"], project_root, output_root)
        from ultralytics.nn.modules.head import Detect
        from ultralytics.nn.tasks import attempt_load_one_weight
        from ultralytics.utils.ops import non_max_suppression

        self.model, _ = attempt_load_one_weight(str(weights), device=device, fuse=False)
        self.model.requires_grad_(False).eval()
        self.head = self.model.model[-1]
        if not isinstance(self.head, Detect):
            raise TypeError(f"Expected a Detect head, received {type(self.head).__name__}")
        self.strides = tuple(float(x) for x in self.head.stride.tolist())
        self.sources = tuple(self.head.f)
        if len(self.sources) != len(self.strides) or any(s <= 0 for s in self.strides):
            raise ValueError("Detect feature sources and strides disagree")
        self.device = device
        self.cfg = cfg
        self.nms = non_max_suppression

        model_names = self.model.names
        if not isinstance(model_names, dict):
            model_names = dict(enumerate(model_names))
        canonical = {normalise_name(name): class_id for class_id, name in names.items()}
        self.class_map = {int(i): canonical[normalise_name(name)] for i, name in model_names.items()
                          if normalise_name(name) in canonical}
        if set(self.class_map.values()) != set(names) or len(self.class_map) != len(names):
            raise ValueError(f"Detector class names cannot be mapped to the dataset: {model_names}")
        self.info = {"weights": str(weights), "sha256": sha256(weights.read_bytes()).hexdigest(),
                     "ultralytics_version": package.__version__, "sources": list(self.sources),
                     "strides": list(self.strides), "detector_to_dataset_class": self.class_map}

    def prepare(self, samples):
        prepared = [letterbox(s.rgb, self.cfg["input_size"]) for s in samples]
        images, transforms = zip(*prepared)
        return torch.stack(images).to(self.device, torch.float32).div_(255), transforms

    @torch.no_grad()
    def forward(self, images, transforms, detect):
        feature_maps = ()

        def capture(_head, args):
            nonlocal feature_maps
            feature_maps = tuple(args[0])

        handle = self.head.register_forward_pre_hook(capture)
        try:
            raw = self.model(images)
        finally:
            handle.remove()
        if len(feature_maps) != len(self.strides):
            raise RuntimeError("Could not capture all feature maps before Detect")
        for feature, stride in zip(feature_maps, self.strides):
            if feature.ndim != 4 or any(n * stride != m for n, m in zip(feature.shape[-2:], images.shape[-2:])):
                raise RuntimeError(f"Feature shape {tuple(feature.shape)} does not match stride {stride}")

        if not detect:
            return feature_maps, None
        return feature_maps, self.decode(raw, transforms)

    @torch.no_grad()
    def decode(self, raw, transforms):
        rows = self.nms(raw, conf_thres=self.cfg["confidence"], iou_thres=self.cfg["nms_iou"],
                        classes=list(self.class_map), max_det=self.cfg["max_detections"],
                        max_time_img=self.cfg.get("nms_seconds_per_image", 1.0))
        detections = []
        for output, tf in zip(rows, transforms):
            native = tf.to_native(output[:, :4]).cpu().tolist()
            items = []
            for box, (score, class_id) in zip(native, output[:, 4:6].cpu().tolist()):
                if box[2] > box[0] and box[3] > box[1]:
                    items.append(Detection(self.class_map[int(class_id)], score, tuple(box)))
            detections.append(items)
        return detections
