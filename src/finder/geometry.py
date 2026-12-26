"""Corner lists are 4x2 arrays: top-left, top-right, bottom-right, bottom-left, in pixels."""
import cv2
import numpy as np

# How far off the worst corner may be, in squares, to call the result usable. Fixed before
# the first training run. Flat pictures are held to more: the screenshot reader was
# trained on cuts that are off by up to 0.05.
OK_SCREEN, OK_PHOTO = 0.10, 0.25


def unit_board(side: float = 8.0) -> np.ndarray:
    return np.float32([[0, 0], [side, 0], [side, side], [0, side]])


def clockwise(points: np.ndarray) -> np.ndarray:
    """Any four corners -> clockwise on screen, starting with the one nearest the top left."""
    points = np.asarray(points, np.float32).reshape(4, 2)
    middle = points.mean(0)
    points = points[np.argsort(np.arctan2(*(points - middle).T[::-1]))]
    return np.roll(points, -int(points.sum(1).argmin()), axis=0)


def move(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), np.float64(matrix))[0]


def has_room(corners: np.ndarray, squares: float) -> bool:
    """Can we look this many squares past the edges? On a very tilted board the far side
    would reach the horizon, where a square is infinitely small."""
    matrix = cv2.getPerspectiveTransform(unit_board(), np.float32(corners))
    room = np.column_stack([unit_board(8 + 2 * squares) - squares, np.ones(4)])
    depth = room @ matrix[2] / (matrix[2] @ (4, 4, 1))  # 1 = as far away as the middle
    return bool(depth.min() > 0.1)


def corner_error(found: np.ndarray, truth: np.ndarray) -> float:
    """Distance of the worst corner from the truth, measured in squares of the real
    board. That way far-away corners of a tilted board count as much as near ones."""
    truth = clockwise(truth)
    to_board = cv2.getPerspectiveTransform(truth, unit_board())
    spots = move(found, to_board)
    return min(float(np.linalg.norm(np.roll(spots, k, axis=0) - unit_board(), axis=1).max())
               for k in range(4))


def flatten(image: np.ndarray, corners: np.ndarray, size: int, sort: bool = True) -> np.ndarray:
    """Cut the board out as a size x size picture. sort=False: the first corner given
    becomes the top left, also when it isn't there in the picture."""
    corners = clockwise(corners) if sort else np.float32(corners)
    longest = max(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1))
    if longest > 1.5 * size:  # shrink first, or fine lines and pieces turn jagged
        scale = size / longest
        small = [max(1, round(side * scale)) for side in image.shape[1::-1]]
        corners = np.float32(corners * small / image.shape[1::-1])  # small is rounded: use the real zoom
        image = cv2.resize(image, small, interpolation=cv2.INTER_AREA)
    matrix = cv2.getPerspectiveTransform(corners, unit_board(size))
    return cv2.warpPerspective(image, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)
