"""Find the chessboard in any picture. Needs only ONNX Runtime, not PyTorch."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

import config
from src.finder.geometry import clockwise, move
from src.finder.rows import SQUARES_MATCH, crossing_score, snap_rows

SIZE, CELL = config.FINDER_INPUT_SIZE, config.FINDER_CELL
FIRST_MARGIN, SECOND_MARGIN = 0.04, 0.14  # empty space left around the picture / the board
MAX_PEAKS = 8
# Is it really a board? Either the network is sure (boards like those in training score 0.82
# or more), or it is half sure and the squares match a chessboard. The second helps with
# unknown chess sets. Chosen on TUNE styles, validation photos and made-up sets.
SURE_ENOUGH = 0.78
HALF_SURE = 0.5


def view(image: np.ndarray, matrix: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Look at the image through a matrix. Shrinks smoothly, fills the outside with grey."""
    matrix = np.float64(matrix)
    height, width = image.shape[:2]
    zoom = np.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    if zoom < 0.67:
        small = cv2.resize(image, (max(1, round(width * zoom)), max(1, round(height * zoom))),
                           interpolation=cv2.INTER_AREA)
        matrix = matrix @ np.diag([width / small.shape[1], height / small.shape[0], 1.0])
        image = small
    return cv2.warpPerspective(image, matrix, (size, size), borderValue=(128, 128, 128))


def square_view(low: np.ndarray, high: np.ndarray, margin: float, size: int = SIZE) -> np.ndarray:
    """Matrix that shows the box low..high in the middle of a size x size picture."""
    zoom = size / (float(max(high - low)) * (1 + 2 * margin))
    shift = size / 2 - (low + high) / 2 * zoom
    return np.array([[zoom, 0, shift[0]], [0, zoom, shift[1]], [0, 0, 1]])


def _peak(chances: np.ndarray, row: int, col: int) -> tuple[float, float]:
    """Exact top of a bump, between the cells: the bumps are drawn as bell curves."""
    logs, spot = np.log(np.maximum(chances, 1e-6)), []
    for place, line in ((col, logs[row]), (row, logs[:, col])):
        offset = 0.0
        if 0 < place < len(line) - 1:
            a, b, c = line[place - 1:place + 2]
            if (curve := a - 2 * b + c) < -1e-6:
                offset = float(np.clip((a - c) / (2 * curve), -0.5, 0.5))
        spot.append((place + 0.5 + offset) * CELL)
    return spot[0], spot[1]


def best_quad(corner: np.ndarray, board: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Two 64x64 chance maps -> (corners in input pixels, how sure 0..1). Tries every
    four of the strongest corner spots and keeps the four that fit the board area best."""
    tops = np.argwhere((corner >= cv2.dilate(corner, np.ones((3, 3)))) & (corner > 0.03))
    spots: list[tuple[tuple[float, float], float]] = []
    for r, c in sorted(tops.tolist(), key=lambda p: -corner[p[0], p[1]]):
        spot = _peak(corner, r, c)
        # a corner exactly between two cells gives two equal tops: keep one
        if all(np.hypot(spot[0] - s[0], spot[1] - s[1]) > 2 * CELL for s, _ in spots):
            spots.append((spot, float(corner[r, c])))
        if len(spots) == MAX_PEAKS:
            break
    best, best_score = None, 0.0
    for four in combinations(spots, 4):
        quad = clockwise([spot for spot, _ in four])
        if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 0.01 * SIZE ** 2:
            continue
        inside = np.zeros(board.shape, np.uint8)
        cv2.fillConvexPoly(inside, np.int32(np.round(quad / CELL * 16 - 8)), 1, shift=4)
        overlap = np.minimum(board, inside).sum() / np.maximum(board, inside).sum()
        score = float(overlap * np.prod([chance for _, chance in four]) ** 0.125)
        if score > best_score:
            best, best_score = quad, score
    return best, best_score


@dataclass
class Found:
    corners: np.ndarray | None  # 4x2, clockwise, in pixels of the picture; None = no board
    sure: float                 # 0..1
    standing: bool = False      # real pieces (True) or flat ones on a screen or page


class BoardFinder:
    def __init__(self, model: Path = config.FINDER_MODEL):
        self.session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def _run(self, pictures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.session.run(None, {"pictures": pictures})

    def _look(self, image: np.ndarray, matrix: np.ndarray) -> Found:
        x = view(image, matrix).transpose(2, 0, 1)[None].astype(np.float32) / 255
        maps, kind = self._run(x)
        chances = 1 / (1 + np.exp(-maps[0]))
        quad, sure = best_quad(*chances)
        if quad is None:
            return Found(None, 0.0)
        return Found(move(quad, np.linalg.inv(matrix)), sure, bool(kind[0] > 0))

    def find(self, image: np.ndarray, looks: int = 2, exact: bool = True) -> Found:
        """image: BGR. The first look is at the whole picture, the second zooms in.
        exact: then snap the corners onto the squares."""
        size = np.array(image.shape[1::-1], np.float64)
        found = self._look(image, square_view(np.zeros(2), size, FIRST_MARGIN))
        for _ in range(looks - 1):
            if found.corners is None:
                break
            again = self._look(image, square_view(found.corners.min(0), found.corners.max(0),
                                                  SECOND_MARGIN))
            if again.corners is None:
                break
            found = again
        if exact and found.corners is not None:
            found.corners = snap_rows(image, found.corners)
        return found

    def find_board(self, image: np.ndarray) -> Found | None:
        """find(), but None when it probably isn't a chessboard"""
        found = self.find(image, exact=False)
        if found.corners is None or found.sure < HALF_SURE:
            return None
        found.corners = snap_rows(image, found.corners)
        if found.sure < SURE_ENOUGH and crossing_score(image, found.corners) < SQUARES_MATCH:
            return None
        return found
