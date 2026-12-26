"""PointNet++ with farthest point sampling, radius grouping and feature propagation."""

import torch
from torch import Tensor, nn

from .layers import gather, interpolate, mlp, neighbors


def farthest(pos: Tensor, count: int) -> Tensor:
    indices = torch.empty((len(pos), count), dtype=torch.long, device=pos.device)
    minimum = torch.full(pos.shape[:2], torch.inf, device=pos.device)
    choice = (pos - pos.mean(1, keepdim=True)).square().sum(-1).argmax(-1)
    for i in range(count):
        indices[:, i] = choice
        delta = pos - gather(pos, choice[:, None])
        minimum = torch.minimum(minimum, delta.square().sum(-1))
        choice = minimum.argmax(-1)
    return indices


class Abstract(nn.Module):
    def __init__(self, width: int, out: int, radius: float) -> None:
        super().__init__()
        self.radius = radius
        self.local = mlp(width + 3, out // 2, out, out)

    def forward(self, pos: Tensor, x: Tensor) -> tuple[Tensor, Tensor]:
        samples = gather(pos, farthest(pos, max(1, pos.shape[1] // 4)))
        distance, idx = neighbors(samples, pos, 32)
        relative = gather(pos, idx) - samples.unsqueeze(2)
        values = self.local(torch.cat([relative, gather(x, idx)], dim=-1))
        # Always include the sample itself, even with roundoff in cdist.
        outside = distance > self.radius
        outside[:, :, 0] = False
        return samples, values.masked_fill(outside.unsqueeze(-1), -torch.inf).amax(2)


class PointNet2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = Abstract(7, 64, 0.1)
        self.second = Abstract(64, 128, 0.25)
        self.global_pool = mlp(131, 256, 512)
        self.coarse = mlp(512 + 128, 256, 128)
        self.medium = mlp(128 + 64, 128, 96)
        self.fine = mlp(96 + 7, 96, 64)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(64, 5))

    def forward(self, pos: Tensor, x: Tensor) -> Tensor:
        p1, h1 = self.first(pos, x)
        p2, h2 = self.second(p1, h1)
        pooled = self.global_pool(torch.cat([p2, h2], dim=-1)).amax(1, keepdim=True)
        a = self.coarse(torch.cat([h2, pooled.expand(-1, p2.shape[1], -1)], dim=-1))
        b = self.medium(torch.cat([h1, interpolate(p1, p2, a, 3)], dim=-1))
        return self.head(self.fine(torch.cat([x, interpolate(pos, p1, b, 3)], dim=-1)))
