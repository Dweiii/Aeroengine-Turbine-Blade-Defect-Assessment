import torch
from torch.nn import functional as F


def expand_boxes(boxes, image_sizes, factor):
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    radius = (boxes[:, 2:] - boxes[:, :2]) * (factor / 2)
    expanded = torch.cat((center - radius, center + radius), dim=1)
    return torch.minimum(expanded.clamp_min(0), image_sizes.repeat(1, 2))


def box_grid(boxes, height, width):
    y = (torch.arange(height, device=boxes.device, dtype=boxes.dtype) + 0.5) / height
    x = (torch.arange(width, device=boxes.device, dtype=boxes.dtype) + 0.5) / width
    y, x = torch.meshgrid(y, x, indexing="ij")
    unit = torch.stack((x, y), dim=-1)
    low = boxes[:, None, None, :2]
    return low + unit * (boxes[:, None, None, 2:] - low)


def align_local(local_features, local, context, output_size):
    coordinates = box_grid(context, output_size, output_size)
    unit = ((coordinates - local[:, None, None, :2])
            / (local[:, None, None, 2:] - local[:, None, None, :2]))
    valid = ((unit >= 0) & (unit < 1)).all(dim=-1)
    result = F.grid_sample(local_features, 2 * unit - 1, align_corners=False, padding_mode="border")
    return result * valid[:, None]


def sample_bitmap(bitmap, box, size, preserve_pixels=False):
    height, width = bitmap.shape
    box = torch.as_tensor(box, dtype=torch.float32, device=bitmap.device)
    coords = box_grid(box[None], size, size)
    grid = coords * (2 / coords.new_tensor([width, height])) - 1
    result = F.grid_sample(bitmap[None, None].float(), grid, mode="nearest",
                           align_corners=False)[0, 0] > 0
    if preserve_pixels:
        y, x = bitmap.nonzero(as_tuple=True)
        centers = torch.stack((x, y), dim=1) + 0.5
        indices = ((centers - box[:2]) * (size / (box[2:] - box[:2]))).floor().long()
        indices = indices[((indices >= 0) & (indices < size)).all(dim=1)]
        result[indices[:, 1], indices[:, 0]] = True
    return result


def paste_probabilities(probabilities, box, height, width):
    box = torch.as_tensor(box, dtype=torch.float32, device=probabilities.device)
    x0, y0, x1, y1 = box.tolist()
    left, top = max(0, int(x0)), max(0, int(y0))
    right, bottom = min(width, int(x1) + 1), min(height, int(y1) + 1)
    y, x = torch.meshgrid(torch.arange(top, bottom, device=box.device) + 0.5,
                          torch.arange(left, right, device=box.device) + 0.5, indexing="ij")
    unit = (torch.stack((x, y), dim=-1) - box[:2]) / (box[2:] - box[:2])
    domain = ((unit >= 0) & (unit < 1)).all(dim=-1)
    tile = F.grid_sample(probabilities[None].float(), 2 * unit[None] - 1,
                         align_corners=False, padding_mode="border")[0] * domain
    values = probabilities.new_zeros((probabilities.shape[0], height, width))
    values[:, top:bottom, left:right] = tile
    valid = torch.zeros((height, width), dtype=torch.bool, device=probabilities.device)
    valid[top:bottom, left:right] = domain
    return values, valid
