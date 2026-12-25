"""Read real pieces in a photo. Needs only ONNX Runtime, not PyTorch."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

import config
from src.finder.geometry import unit_board
from src.photos.pieces import cut_piece, piece_views
from src.screenshots.reader import apply_rules

DOUBTFUL = 0.93  # chosen on validation photos: good readings average more, badly cut boards less
CLEAR_CONTRAST = 15  # photos and 3D pictures had 50 or more
ROOM, SQUARE = config.PHOTO_ROOM, config.PHOTO_SQUARE
SIZE = (8 + 2 * ROOM) * SQUARE


def cut(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Flatten the board, with room around it. The first corner given goes to the top left."""
    matrix = cv2.getPerspectiveTransform(
        np.float32(corners), unit_board(8 * SQUARE) + np.float32(ROOM * SQUARE))
    return cv2.warpPerspective(image, matrix, (SIZE, SIZE), borderValue=(128, 128, 128))


def side_contrast(picture: np.ndarray) -> float:
    """Above 0: seen from a player's side. Below 0: from the side of the board. In grey levels.

    On every chessboard the bottom right square is light, seen from both players. If it
    is dark, we look from the side. Only the corners of the squares are measured, because
    pieces stand in the middle."""
    edge = ROOM * SQUARE
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)[edge:-edge, edge:-edge].astype(np.float32)
    cells = grey.reshape(8, SQUARE, 8, SQUARE).transpose(0, 2, 1, 3)
    low, high = slice(SQUARE // 12, SQUARE // 4), slice(-SQUARE // 4, -SQUARE // 12)
    spots = np.stack([cells[:, :, a, b].mean((2, 3)) for a in (low, high) for b in (low, high)], -1)
    shade = np.median(spots, axis=-1)
    even = np.indices((8, 8)).sum(0) % 2 == 0
    return float(np.median(shade[even]) - np.median(shade[~even]))


def quarter_turned(picture: np.ndarray) -> bool:
    return side_contrast(picture) < 0


@dataclass
class PhotoReading:
    grid: list[list[str]]  # 8x8 labels, seen from White's or Black's side
    sure: np.ndarray       # 8x8, chance the model gives to each chosen answer (0..1)
    corners: np.ndarray    # the corners in the order that belongs to the grid
    contrast: float        # grey levels between light and dark squares; it decides the side

    @property
    def doubtful(self) -> bool:
        return float(self.sure.mean()) < DOUBTFUL or self.contrast < CLEAR_CONTRAST


class PhotoReader:
    def __init__(self, model: Path = config.PHOTO_MODEL):
        self.session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def _run(self, pictures: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"squares": pictures})[0]

    def read(self, image: np.ndarray, corners: np.ndarray) -> PhotoReading:
        """image: BGR, not cropped much. corners: clockwise. Every square is read twice, the
        second time in a mirror, and the answers are averaged."""
        corners = np.float32(corners)
        contrast = side_contrast(cut(image, corners))
        if contrast < 0:
            corners = np.roll(corners, -1, axis=0)
        views = piece_views(corners, image.shape[1::-1]).reshape(64, 2, 3)
        x = np.stack([cut_piece(image, v) for v in views]).transpose(0, 3, 1, 2).astype(np.float32) / 255
        chances = np.zeros((64, config.MODEL_NUM_CLASSES))
        for pictures in (x, x[..., ::-1].copy()):
            scores = np.concatenate([self._run(pictures[i:i + 16]) for i in range(0, 64, 16)])
            each = np.exp(scores - scores.max(1, keepdims=True))
            chances += each / each.sum(1, keepdims=True) / 2
        chances = chances.T.reshape(-1, 8, 8)
        best = apply_rules(chances)
        return PhotoReading([[config.CLASS_LABELS[k] for k in row] for row in best],
                            np.take_along_axis(chances, best[None], 0)[0], corners, abs(contrast))
