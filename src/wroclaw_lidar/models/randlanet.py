"""RandLA-Net variant with random decimation and attentive residual aggregation."""

import torch
from torch import Tensor, nn

from .layers import gather, interpolate, mlp, neighbors


class Attention(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.position = mlp(10, width)
        self.score = nn.Linear(2 * width, 2 * width, bias=False)
        self.project = mlp(2 * width, width)

    def forward(self, x: Tensor, edges: Tensor, index: Tensor) -> Tensor:
        values = torch.cat([gather(x, index), self.position(edges)], dim=-1)
        weights = torch.softmax(self.score(values), dim=-2)
        return self.project((weights * values).sum(-2))


class Residual(nn.Module):
    def __init__(self, src: int, dst: int) -> None:
        super().__init__()
        width = dst // 4
        self.reduce = mlp(src, width)
        self.first = Attention(width)
        self.second = Attention(width)
        self.expand = nn.Linear(width, dst)
        self.skip = nn.Linear(src, dst)
        self.activate = nn.LeakyReLU(0.2)

    def forward(self, pos: Tensor, x: Tensor, k: int) -> Tensor:
        distances, idx = neighbors(pos, pos, k)
        near = gather(pos, idx)
        center = pos.unsqueeze(2).expand_as(near)
        edges = torch.cat([center, near, center - near, distances.unsqueeze(-1)], dim=-1)
        h = self.first(self.reduce(x), edges, idx)
        h = self.second(h, edges, idx)
        return self.activate(self.skip(x) + self.expand(h))


class RandLANet(nn.Module):
    def __init__(self, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.embed = mlp(10, 24)
        sizes = [24, 32, 64, 128, 256]
        self.encoder = nn.ModuleList(
            [Residual(a, b) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        )
        self.decoder = nn.ModuleList(
            [mlp(a + b, a) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        )
        self.head = nn.Sequential(mlp(24, 64, 32), nn.Dropout(0.4), nn.Linear(32, 5))

    def forward(self, pos: Tensor, x: Tensor) -> Tensor:
        h = self.embed(torch.cat((pos, x), dim=-1))
        skips = []
        for layer in self.encoder:
            skips.append((pos, h))
            h = layer(pos, h, self.k)
            n = max(1, pos.shape[1] // 4)
            if self.training:
                idx = torch.rand(pos.shape[:2], device=pos.device).argsort(1)[:, :n]
            else:
                # The packed samples are already in seeded random order.
                idx = torch.arange(0, n * 4, 4, device=pos.device).expand(len(pos), -1)
            pos, h = gather(pos, idx), gather(h, idx)
        for layer, (fine, skip) in zip(reversed(self.decoder), reversed(skips), strict=True):
            h = layer(torch.cat((skip, interpolate(fine, pos, h, 1)), dim=-1))
            pos = fine
        return self.head(h)
