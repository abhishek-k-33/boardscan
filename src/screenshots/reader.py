"""Read a cropped screenshot of a chessboard. Needs only ONNX Runtime, not PyTorch."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

import config


KINGS = tuple(config.CLASS_LABELS.index(k) for k in "Kk")
PAWNS = tuple(config.CLASS_LABELS.index(p) for p in "Pp")
DOUBTFUL = 0.93  # chosen on the TUNE styles: good crops average about 0.95 or more, bad ones 0.92 or less
DOUBT_MESSAGE = ("The reader is unsure about this picture. Does it show only the board, "
                 "right up to its edges? Check the squares.")
KING_POSSIBLE = 0.001  # below this chance on every square, accept a board without that king


def apply_rules(chances: np.ndarray) -> np.ndarray:
    """13x8x8 chances -> 8x8 best answers that obey chess: no pawns on the first or
    last rank, and one king per side. Without this a queen that looks like a king
    becomes a second king, although the real king is standing next to it."""
    log = np.log(np.maximum(chances, 1e-12))
    for pawn in PAWNS:
        log[pawn, [0, 7]] = -np.inf
    others = log.copy()
    others[list(KINGS)] = -np.inf
    best = others.argmax(0)
    gain = np.stack([log[k] - others.max(0) for k in KINGS]).reshape(2, 64)
    present = [chances[k].max() >= KING_POSSIBLE for k in KINGS]
    if all(present):  # the best pair of different squares
        pairs = gain[0][:, None] + gain[1][None]
        np.fill_diagonal(pairs, -np.inf)
        places = np.unravel_index(pairs.argmax(), pairs.shape)
    else:
        places = [g.argmax() if p else None for g, p in zip(gain, present)]
    for king, place in zip(KINGS, places):
        if place is not None:
            best[place // 8, place % 8] = king
    return best


@dataclass
class Reading:
    grid: list[list[str]]  # 8x8 labels, row 0 = top of the picture
    sure: np.ndarray       # 8x8, chance the model gives to each chosen answer (0..1)

    @property
    def doubtful(self) -> bool:
        """True when the picture is probably not a board cropped to its edges."""
        return float(self.sure.mean()) < DOUBTFUL


class ScreenshotReader:
    def __init__(self, model: Path = config.SCREENSHOT_MODEL):
        self.session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def read(self, board: np.ndarray, rules: bool = True) -> Reading:
        """board: BGR picture that shows only the board, edge to edge."""
        size = config.SCREENSHOT_INPUT_SIZE
        shrinking = max(board.shape[:2]) > size
        board = cv2.resize(board, (size, size),
                           interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
        x = board.transpose(2, 0, 1)[None].astype(np.float32) / 255
        scores = self.session.run(None, {"boards": x})[0][0]
        chances = np.exp(scores - scores.max(0))
        chances /= chances.sum(0)
        best = apply_rules(chances) if rules else chances.argmax(0)
        return Reading([[config.CLASS_LABELS[k] for k in row] for row in best],
                       np.take_along_axis(chances, best[None], 0)[0])
