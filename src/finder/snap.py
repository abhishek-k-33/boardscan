"""Fine-tune the corners: snap the board onto the 49 points where four squares meet.

The network is a little off, because it sees a small picture. Those crossing points can
be measured exactly in the full picture, and pieces rarely hide more than a few of them.
"""
import cv2
import numpy as np

from src.finder.geometry import clockwise, flatten, move, unit_board

SQUARE = 40        # pixels per square while measuring
ARM = 8            # the crossing pattern looks this far to each side
REACH = (0.4, 0.15)  # how far from the expected place to look, in squares; per round
MIN_CROSSINGS = 10
CONTRAST = 5.0     # grey levels between light and dark squares around a crossing

_side = np.sign(np.arange(-ARM, ARM + 1)).astype(np.float32)
PATTERN = np.outer(_side, _side) / (2 * ARM) ** 2 * 2  # light, dark / dark, light


def _crossings(grey: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """-> (where 49 crossings should be, where they are); bad ones are left out"""
    ideal = np.float32([[c, r] for r in range(2, 9) for c in range(2, 9)]) * SQUARE
    turns = np.array([(-1) ** (i // 7 + i % 7) for i in range(49)])
    answer = cv2.filter2D(grey.astype(np.float32), -1, PATTERN)
    middle = np.array([answer[int(y), int(x)] for x, y in ideal]) * turns
    side = np.sign(np.median(middle)) or 1.0  # is the first corner light or dark?
    window = int(reach * SQUARE)
    found, strength = [], []
    for (x, y), turn in zip(ideal.astype(int), turns):
        area = answer[y - window:y + window + 1, x - window:x + window + 1] * turn * side
        row, col = np.unravel_index(area.argmax(), area.shape)
        found.append((x - window + col, y - window + row))
        inside = 0 < row < 2 * window and 0 < col < 2 * window
        strength.append(area[row, col] if inside else 0.0)
    exact = cv2.cornerSubPix(grey, np.float32(found).reshape(-1, 1, 2).copy(), (5, 5), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))[:, 0]
    steady = np.abs(exact - np.float32(found)).max(1) < 3
    strength = np.array(strength)
    good = steady & (strength >= max(CONTRAST, 0.4 * np.median(strength)))
    return ideal[good], exact[good]


def snap(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Better corners, or the same ones when the crossings can't be seen."""
    start = clockwise(corners)
    corners = start - 0.5  # OpenCV counts from the middle of a pixel, we count from its edge
    moved = False
    for reach in REACH:
        size = 10 * SQUARE  # the board with one square of room around it
        room = unit_board(8 * SQUARE) + SQUARE
        # clockwise() may start at another corner of the larger quad when the board is turned
        # by about 45 degrees; flatten() does the same, so sort here to stay in step with it
        outer = clockwise(move(unit_board(size), cv2.getPerspectiveTransform(room, corners)))
        grey = cv2.cvtColor(flatten(image, outer, size), cv2.COLOR_BGR2GRAY)
        ideal, found = _crossings(grey, reach)
        if len(ideal) < MIN_CROSSINGS or np.ptp(ideal, axis=0).min() < 3 * SQUARE:
            break  # too few, or all in one strip of the board
        fix, fits = cv2.findHomography(ideal, found, cv2.RANSAC, 0.06 * SQUARE)
        if fix is None or fits.sum() < MIN_CROSSINGS:
            break
        better = move(room, fix)
        if np.linalg.norm(better - room, axis=1).max() > 0.8 * SQUARE:
            break
        corners = move(better, cv2.getPerspectiveTransform(unit_board(size), outer))
        moved = True
    return corners + 0.5 if moved else start
