"""The photo reader network: upright pictures of single squares -> 13 answers each.

It starts from MobileNetV3, which torchvision offers already trained on ImageNet: more than
a million everyday photos. So it knows edges, curves and shapes before it sees a chess piece
(transfer learning). Only the last step is new.

The square being asked about is always at the same place in the picture, so the last step
looks at every place separately instead of averaging them. That way the network can tell
the piece on this square from the pieces around it.
"""
import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

import config
from src.photos.pieces import HEIGHT, WIDTH


class PieceNet(nn.Module):
    def __init__(self, pretrained: bool = False):
        """pretrained: download the ImageNet weights (once, about 21 MB)"""
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        self.look = mobilenet_v3_large(weights=weights).features  # 160x112 -> 5x4 places
        self.narrow = nn.Sequential(nn.Conv2d(960, 64, 1, bias=False), nn.BatchNorm2d(64), nn.Hardswish())
        places = -(-HEIGHT // 32) * -(-WIDTH // 32)
        self.answer = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * places, 256), nn.Hardswish(),
                                    nn.Dropout(0.3), nn.Linear(256, config.MODEL_NUM_CLASSES))
        # the colours ImageNet networks expect: red, green, blue
        self.register_buffer("middle", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("spread", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        """pictures: N x 3 x 160 x 112, BGR, 0..1 -> N x 13 scores"""
        rgb = torch.cat([pictures[:, 2:3], pictures[:, 1:2], pictures[:, 0:1]], 1)
        return self.answer(self.narrow(self.look((rgb - self.middle) / self.spread)))
