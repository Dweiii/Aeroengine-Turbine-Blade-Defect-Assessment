from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

from .config import TASKS
from .roi import align_local, expand_boxes


def conv_block(in_channels, out_channels, size=1, groups=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, size, padding=size // 2,
                                  groups=groups, bias=False),
                         nn.BatchNorm2d(out_channels), nn.SiLU())


@dataclass
class Prediction:
    logits: torch.Tensor
    local: torch.Tensor
    context: torch.Tensor
    weights: torch.Tensor


class DFRMGP(nn.Module):
    def __init__(self, feature_channels, strides, class_ids, cfg):
        super().__init__()
        self.strides = strides
        self.cfg = cfg
        self.class_index = {class_id: i for i, class_id in enumerate(sorted(class_ids))}
        channels = cfg["channels"]
        embedding = cfg["embedding_channels"]
        self.project = nn.ModuleList(conv_block(c, channels) for c in feature_channels)
        self.local_aggregate = conv_block(len(strides) * channels, channels)
        self.context_aggregate = nn.Sequential(conv_block(len(strides) * channels, channels),
                                               conv_block(channels, channels, 3, groups=channels),
                                               conv_block(channels, channels))
        self.embedding = nn.Embedding(len(class_ids), embedding)
        self.gate = nn.Sequential(nn.Linear(embedding + 2 * channels, channels), nn.SiLU(),
                                  nn.Linear(channels, 2))
        self.fusion = conv_block(2 * channels, channels)
        self.decode_coarse = nn.Sequential(conv_block(channels, channels, 3, groups=channels),
                                           conv_block(channels, channels // 2))
        self.decode_fine = conv_block(channels // 2, channels // 2, 3, groups=channels // 2)
        self.heads = nn.ModuleDict({task: nn.Conv2d(channels // 2, 1, 1) for task in TASKS})

    def _sample(self, features, regions, batch_indices, transforms):
        native_to_net = torch.stack([transforms[i].to_model(box) for i, box in zip(batch_indices, regions)])
        rois = torch.cat((regions.new_tensor(batch_indices)[:, None], native_to_net), dim=1)
        projected = []
        for fmap, stride, project in zip(features, self.strides, self.project):
            sampled = roi_align(fmap, rois, output_size=self.cfg["roi_size"], spatial_scale=1.0 / stride,
                                sampling_ratio=self.cfg["sampling_ratio"], aligned=True)
            projected.append(project(sampled))
        return torch.cat(projected, dim=1)

    def forward(self, features, regions, transforms):
        if not regions:
            return None
        batch_indices = [region.image_index for region in regions]
        boxes = features[0].new_tensor([region.box for region in regions])
        sizes = boxes.new_tensor([(transforms[i].width, transforms[i].height) for i in batch_indices])
        local = expand_boxes(boxes, sizes, self.cfg["local_expansion"])
        context = expand_boxes(boxes, sizes, self.cfg["context_expansion"])
        detail = self.local_aggregate(self._sample(features, local, batch_indices, transforms))
        nearby = self.context_aggregate(self._sample(features, context, batch_indices, transforms))
        aligned = align_local(detail, local, context, self.cfg["roi_size"])

        indices = torch.tensor([self.class_index[region.class_id] for region in regions], device=boxes.device)
        summary = torch.cat((self.embedding(indices), detail.mean((2, 3)), nearby.mean((2, 3))), dim=1)
        weights = self.gate(summary).softmax(dim=1)
        weighted = torch.cat((aligned * weights[:, 0, None, None, None],
                              nearby * weights[:, 1, None, None, None]), dim=1)
        fused = nearby + self.fusion(weighted)
        decoded = self.decode_coarse(fused)
        decoded = F.interpolate(decoded, scale_factor=2, mode="bilinear", align_corners=False)
        decoded = self.decode_fine(decoded)
        decoded = F.interpolate(decoded, size=(self.cfg["output_size"],) * 2,
                                mode="bilinear", align_corners=False)
        logits = torch.cat([self.heads[task](decoded) for task in TASKS], dim=1)
        return Prediction(logits, local, context, weights)
