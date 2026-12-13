import torch
from torch.nn import functional as F

from .config import TASKS
from .roi import sample_bitmap


def native_valid(sample, instance, task):
    valid = ~sample.ignore
    n = instance.ignore_edge_frame
    if task == "edge_d" and n:
        valid[:n, :] = valid[-n:, :] = False
        valid[:, :n] = valid[:, -n:] = False
    return valid


def geometry_loss(prediction, regions, samples, cfg):
    logits = prediction.logits
    boxes = prediction.context.detach().cpu()
    size = logits.shape[-1]
    losses = {}
    counts = {}
    for j, task in enumerate(TASKS):
        outputs, targets, valid_masks = [], [], []
        for i, region in enumerate(regions):
            instance = region.truth
            if instance is None or task not in instance.targets:
                continue
            sample = samples[region.image_index]
            valid = ~sample_bitmap(~native_valid(sample, instance, task), boxes[i], size, preserve_pixels=True)
            if not valid.any():
                continue
            outputs.append(logits[i, j])
            targets.append(sample_bitmap(instance.targets[task], boxes[i], size, preserve_pixels=task != "mask"))
            valid_masks.append(valid)
        counts[task] = len(outputs)
        if not outputs:
            losses[task] = logits.new_zeros(())
            continue
        p = torch.stack(outputs)
        y = torch.stack(targets).to(device=p.device, dtype=p.dtype)
        valid = torch.stack(valid_masks).to(p.device)
        weight = p.new_tensor(cfg["positive_weights"][task]) if task != "mask" else None
        bce = F.binary_cross_entropy_with_logits(p, y, pos_weight=weight, reduction="none")
        bce = (bce * valid).sum((1, 2)) / valid.sum((1, 2))
        if task == "mask":
            probability = p.sigmoid() * valid
            y = y * valid
            overlap = (probability * y).sum((1, 2))
            dice = (2 * overlap + 1e-6) / (probability.sum((1, 2)) + y.sum((1, 2)) + 1e-6)
            bce = bce + 1 - dice
        losses[task] = bce.mean()
    total = sum(losses[task] * cfg["task_weights"][task] for task in TASKS)
    return total, losses, counts
