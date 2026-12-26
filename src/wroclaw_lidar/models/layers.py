"""Point operations for equal-sized batches without compiled neighbour extensions."""

import torch
from torch import Tensor, nn


def mlp(*widths: int) -> nn.Sequential:
    layers = []
    for a, b in zip(widths[:-1], widths[1:], strict=True):
        layers.extend([nn.Linear(a, b, bias=False), nn.LayerNorm(b), nn.LeakyReLU(0.2)])
    return nn.Sequential(*layers)


def gather(features: Tensor, idx: Tensor) -> Tensor:
    shape = (len(idx),) + (1,) * (idx.ndim - 1)
    batches = torch.arange(len(idx), device=idx.device).reshape(shape)
    return features[batches, idx]


def neighbors(query: Tensor, cloud: Tensor, k: int) -> tuple[Tensor, Tensor]:
    # Use full precision for distance ranking even during mixed-precision training.
    with torch.autocast(device_type=cloud.device.type, enabled=False):
        distances = torch.cdist(query.float(), cloud.float())
        dist, idx = distances.topk(min(k, cloud.shape[1]), dim=-1, largest=False)
    return dist, idx


def interpolate(query: Tensor, cloud: Tensor, features: Tensor, k: int) -> Tensor:
    dist, idx = neighbors(query, cloud, k)
    values = gather(features, idx)
    weights = dist.square().clamp_min(1e-10).reciprocal()
    weights = weights / weights.sum(-1, keepdim=True)
    return (values * weights.unsqueeze(-1)).sum(-2)
