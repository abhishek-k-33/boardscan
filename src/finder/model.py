"""The board finder network: 256x256 picture -> where are the corners, where is the board,
and are the pieces flat (screen or print) or standing (a real set)?"""
import torch
from torch import nn

from src.screenshots.model import Block, _conv


class FinderNet(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (16, 32, 64, 128, 192), joined: int = 48):
        super().__init__()
        steps, last = [], 3
        for i, width in enumerate(widths):  # 256 -> 128 -> 64 -> 32 -> 16 -> 8
            steps.append(nn.Sequential(_conv(last, width, stride=2),
                                       *(Block(width) for _ in range((0, 1, 2, 3, 3)[i]))))
            last = width
        self.steps = nn.ModuleList(steps)
        self.overview = nn.Sequential(nn.Conv2d(last, joined, 1), nn.ReLU())
        self.sides = nn.ModuleList(nn.Conv2d(w, joined, 1) for w in (last, *widths[-2:0:-1]))
        self.mixers = nn.ModuleList(Block(joined) for _ in range(4))
        self.maps = nn.Sequential(_conv(joined, joined), nn.Conv2d(joined, 2, 1))
        self.kind = nn.Linear(last, 1)

    def forward(self, pictures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """pictures: N x 3 x 256 x 256, BGR, 0..1 -> scores (before sigmoid):
        N x 2 x 64 x 64 (corner here? board here?) and N (standing pieces?)"""
        x, seen = (pictures - 0.5) / 0.25, []
        for step in self.steps:
            x = step(x)
            seen.append(x)
        summary = x.mean((2, 3), keepdim=True)
        y = self.mixers[0](self.sides[0](x) + self.overview(summary))
        for side, mixer, skip in zip(list(self.sides)[1:], list(self.mixers)[1:], seen[-2:0:-1]):
            y = mixer(nn.functional.interpolate(y, scale_factor=2.0, mode="nearest") + side(skip))
        return self.maps(y), self.kind(summary.flatten(1))[:, 0]
