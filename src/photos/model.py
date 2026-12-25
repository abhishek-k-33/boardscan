"""The photo reader network: upright pictures of single squares -> 13 answers each.

The square being asked about is always at the same place in the picture, so the last step
looks at every place separately instead of averaging them. That way the network can tell
the piece on this square from the pieces around it.
"""
import torch
from torch import nn

import config
from src.photos.pieces import HEIGHT, WIDTH
from src.screenshots.model import Block, _conv


class PieceNet(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (24, 40, 80, 128, 160)):
        super().__init__()
        layers, last = [], 3
        for i, width in enumerate(widths):  # 160x112 -> 80x56 -> 40x28 -> 20x14 -> 10x7 -> 5x4
            layers.append(_conv(last, width, stride=2))
            layers += [Block(width) for _ in range((0, 1, 2, 3, 2)[i])]
            last = width
        self.look = nn.Sequential(*layers, _conv(last, 48, size=1))
        places = -(-HEIGHT // 32) * -(-WIDTH // 32)
        self.answer = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(48 * places, 192), nn.ReLU(),
                                    nn.Dropout(0.3), nn.Linear(192, config.MODEL_NUM_CLASSES))

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        """pictures: N x 3 x 160 x 112, BGR, 0..1 -> N x 13 scores"""
        return self.answer(self.look((pictures - 0.5) / 0.25))
