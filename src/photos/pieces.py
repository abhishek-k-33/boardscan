"""Cut one upright picture per square out of a photo.

The four corners tell where the camera was. With that we know, for every square, which way
is up in the photo and how large a piece there looks. So a pawn in the far corner and a
pawn right in front of the camera come out standing straight and equally large.
"""
import cv2
import numpy as np

from src.finder.geometry import unit_board

WIDTH, HEIGHT = 112, 160   # pixels of one picture
SQUARES_WIDE = 2.0         # how much it shows, measured in squares
SQUARES_BELOW = 0.55       # from the middle of the square down to the lower edge
SQUARES_HIGH = SQUARES_WIDE * HEIGHT / WIDTH - SQUARES_BELOW


def camera(corners: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """3x4 matrix from the board (in squares, z = height above it) to the photo.
    size: width, height. Assumes that the photo wasn't cropped much."""
    middle, longest = np.array(size) / 2, max(size)
    points = np.float32((np.float32(corners) - middle) / longest)
    plane = cv2.getPerspectiveTransform(unit_board(), points)
    a, b, _ = plane.T
    # The two sides of a square are equally long and at a right angle. That gives the lens.
    bent = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
    flat = np.array([a[0] * b[0] + a[1] * b[1], a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2])
    one_by_f2 = -(bent @ flat) / max(flat @ flat, 1e-12)
    focal = np.clip(one_by_f2, 1 / 2.5 ** 2, 1 / 0.55 ** 2) ** -0.5 if one_by_f2 > 0 else 0.9
    lens = np.diag([focal, focal, 1.0])
    pose = np.linalg.inv(lens) @ plane
    pose /= np.sqrt(np.linalg.norm(pose[:, 0]) * np.linalg.norm(pose[:, 1]))
    pose *= np.sign(pose[2] @ (4, 4, 1))  # the board is in front of the camera
    up = np.cross(pose[:, 0], pose[:, 1])
    up *= -np.sign(up @ pose[:, 2])  # and the camera is above the board
    seen = lens @ np.column_stack([pose[:, 0], pose[:, 1], up, pose[:, 2]])
    return np.array([[longest, 0, middle[0]], [0, longest, middle[1]], [0, 0, 1]]) @ seen


def _spot(matrix: np.ndarray, x: float, y: float, z: float) -> np.ndarray:
    spot = matrix @ (x, y, z, 1)
    return spot[:2] / spot[2]


def piece_views(corners: np.ndarray, size: tuple[int, int],
                rng: np.random.Generator | None = None) -> np.ndarray:
    """-> 8x8x2x3 matrices from the photo to the picture of each square. Row 0, column 0
    is the square at the first corner. rng: shake them a little, for training."""
    matrix = camera(corners, size)
    views = np.empty((8, 8, 2, 3))
    for row in range(8):
        for col in range(8):
            foot = _spot(matrix, col + 0.5, row + 0.5, 0)
            top = _spot(matrix, col + 0.5, row + 0.5, 1)
            sides = [_spot(matrix, col + 0.5 + dx, row + 0.5 + dy, 0)
                     for dx, dy in ((-0.5, 0), (0.5, 0), (0, -0.5), (0, 0.5))]
            up = top - foot
            # Seen from high above, "up" is short and unsteady: then trust the photo's own up.
            steep = np.linalg.norm(up)
            across = np.sqrt((np.linalg.norm(sides[1] - sides[0]) ** 2
                              + np.linalg.norm(sides[3] - sides[2]) ** 2) / 2)
            across = max(across, steep)
            up = up / max(steep, 1e-6) if steep > 0.15 * across else np.array([0.0, -1.0])
            zoom = WIDTH / (SQUARES_WIDE * across)
            tilt = np.arctan2(up[0], -up[1])
            at = np.array([WIDTH / 2, HEIGHT - SQUARES_BELOW * WIDTH / SQUARES_WIDE])
            if rng is not None:
                zoom *= np.exp(rng.normal(0, 0.09))
                tilt += np.deg2rad(rng.normal(0, 4))
                at = at + rng.normal(0, 0.05, 2) * WIDTH / SQUARES_WIDE
            turn = zoom * np.array([[np.cos(tilt), np.sin(tilt)], [-np.sin(tilt), np.cos(tilt)]])
            views[row, col] = np.column_stack([turn, at - turn @ foot])
    return views


def cut_piece(image: np.ndarray, view: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(image, view, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                          borderValue=(128, 128, 128))
