"""The screenshot reader network: 512x512 board -> 8x8 squares x 13 answers.

It shrinks the picture until one cell is one square. Each square then also gets a
summary of the whole board, because "is this piece White's?" is easier to answer
when you can compare it with the other pieces (some sets are red against yellow).
"""
import torch
from torch import nn

import config


def _conv(inputs: int, outputs: int, stride: int = 1, groups: int = 1, size: int = 3) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, size, stride, size // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU())


class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.path = nn.Sequential(_conv(width, width, groups=width, size=5),
                                  _conv(width, 2 * width, size=1),
                                  nn.Conv2d(2 * width, width, 1, bias=False), nn.BatchNorm2d(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.path(x)


class ScreenshotNet(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (16, 32, 64, 128, 160, 192)):
        super().__init__()
        layers, last = [], 3
        for i, width in enumerate(widths):  # 512 -> 256 -> 128 -> 64 -> 32 -> 16 -> 8
            layers.append(_conv(last, width, stride=2))
            layers += [Block(width) for _ in range(2 if i >= 2 else 0)]
            last = width
        self.squares = nn.Sequential(*layers)
        self.answer = nn.Sequential(nn.Conv2d(3 * last, 256, 1), nn.ReLU(), nn.Dropout(0.1),
                                    nn.Conv2d(256, config.MODEL_NUM_CLASSES, 1))

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        """boards: N x 3 x 512 x 512, BGR, 0..1 -> N x 13 x 8 x 8 scores"""
        x = self.squares((boards - 0.5) / 0.25)
        summary = torch.cat([x.mean((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)], 1)
        return self.answer(torch.cat([x, summary.expand(-1, -1, 8, 8)], 1))
