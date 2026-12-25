"""Change real photos, so that networks don't learn one board and one table by heart."""
import cv2
import numpy as np

from src.finder.geometry import unit_board


def new_background(photo: np.ndarray, corners: np.ndarray, other: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Swap the table: ChessReD has few tables, and the finder must not learn them."""
    height, width = photo.shape[:2]
    around = (corners - corners.mean(0)) * rng.uniform(1.25, 1.6) + corners.mean(0)
    keep = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(keep, np.int32(around), 255)
    keep = cv2.GaussianBlur(keep, (0, 0), rng.uniform(1, 6))[..., None].astype(np.float32) / 255
    if rng.random() < 0.5:
        other = rng.integers(0, 256, (int(rng.integers(2, 12)),) * 2 + (3,)).astype(np.uint8)
    other = cv2.resize(other, (width, height), interpolation=cv2.INTER_LINEAR)
    return (photo * keep + other * (1 - keep)).astype(np.uint8)


def new_colours(photo: np.ndarray, corners: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Paint the board: ChessReD has only one, black and white with a white border."""
    px, rim = 32, int(rng.uniform(0.3, 0.9) * 32)
    side = 8 * px
    small = cv2.warpPerspective(photo, cv2.getPerspectiveTransform(corners, unit_board(side)), (side, side))
    checks = np.indices((8, 8)).sum(0) % 2
    shades = np.median(small.reshape(8, px, 8, px, 3).mean(-1), axis=(1, 3))
    if np.median(shades[checks == 1]) > np.median(shades[checks == 0]):
        checks = 1 - checks  # now 1 = dark square
    dark = np.kron(checks, np.ones((px, px))).astype(np.float32)
    hue, light = rng.uniform(0.3, 1, 3), rng.uniform(0.65, 1)
    tint = np.ones((side + 2 * rim,) * 2 + (3,), np.float32) * rng.uniform(0.15, 1, 3).astype(np.float32)
    tint[rim:-rim, rim:-rim] = light * (0.6 + 0.4 * hue)
    glow = np.zeros_like(tint)
    glow[rim:-rim, rim:-rim] = dark[..., None] * hue * rng.uniform(20, 140)
    size = photo.shape[1::-1]
    matrix = cv2.getPerspectiveTransform(unit_board(side) + rim, corners)
    tint = cv2.warpPerspective(tint, matrix, size, borderValue=(1, 1, 1))
    glow = cv2.warpPerspective(glow, matrix, size)
    return np.clip(photo * tint + glow * (1 - photo / 255), 0, 255).astype(np.uint8)


def vary_light(pictures: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """N pictures from one photo: another lamp, another camera, the same for all of them."""
    height, width = pictures.shape[1:3]
    if rng.random() < 0.5:  # a worse camera
        small = rng.uniform(0.3, 0.9)
        pictures = np.stack([cv2.resize(cv2.resize(p, None, fx=small, fy=small, interpolation=cv2.INTER_AREA),
                                        (width, height), interpolation=cv2.INTER_LINEAR) for p in pictures])
    out = pictures.astype(np.float32) / 255
    if rng.random() < 0.85:
        out = out ** rng.uniform(0.6, 1.6)
        out = (out - 0.5) * rng.uniform(0.7, 1.25) + 0.5 + rng.uniform(-0.12, 0.12)
        out *= rng.uniform(0.8, 1.2, 3).astype(np.float32)
    if rng.random() < 0.35:  # fade towards grey: other piece colours
        out += (out.mean(-1, keepdims=True) - out) * rng.uniform(0.2, 1)
    if rng.random() < 0.3:  # uneven light
        light = cv2.resize(rng.uniform(0.6, 1.25, (3, 2)).astype(np.float32), (width, height),
                           interpolation=cv2.INTER_CUBIC)
        out *= light[..., None]
    if rng.random() < 0.3:
        out += rng.normal(0, rng.uniform(0.01, 0.05), (*out.shape[:3], 1)).astype(np.float32)
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
