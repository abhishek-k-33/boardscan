"""Repair a board that is a row too big or too small on some side.

The network sometimes puts an edge one row off: tall pieces hide the far edge, or a wooden
frame looks like the end of the board. Here every side may move by about a row, also at a
slant, and the board whose 49 inner crossings match the picture best wins.
"""
import cv2
import numpy as np

from src.finder.geometry import clockwise, flatten, has_room, move, unit_board
from src.finder.snap import snap

SQUARE = 20                      # pixels per square while measuring
ROOM = 2                         # squares of room around the board
ARM = 5                          # the crossing pattern looks this far to each side
LOOSE, STRICT = 0.25, 0.08       # how far off a crossing may be, in squares
STEPS = np.arange(-1.5, 1.51, 0.5)  # how far each end of a side may move, in squares
GOOD_ENOUGH = 0.7                # so many crossings match: don't look any further
CLEARLY = 0.10                   # another board has to match this much better
SQUARES_MATCH = 0.55             # less than this is not a chessboard; right boards had 0.56 or more
FARTHER_COSTS = 0.01             # per square moved: with equal matches stay near the network

_side = np.sign(np.arange(-ARM, ARM + 1)).astype(np.float32)
_PATTERN = np.outer(_side, _side) / (2 * ARM) ** 2
_INNER = np.float64([[c, r, 1] for r in range(1, 8) for c in range(1, 8)]).T
_TURNS = np.array([(-1) ** (i // 7 + i % 7) for i in range(49)])
_ENDS = np.array(np.meshgrid(STEPS, STEPS)).reshape(2, -1).T


def _match(image: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (the board with room around it, how much each spot looks like a crossing, -1..1)"""
    size = (8 + 2 * ROOM) * SQUARE
    room = unit_board(8 * SQUARE) + ROOM * SQUARE
    outer = move(unit_board(size), cv2.getPerspectiveTransform(room, corners))
    grey = cv2.cvtColor(flatten(image, outer, size, sort=False), cv2.COLOR_BGR2GRAY).astype(np.float32)
    box = (2 * ARM + 1, 2 * ARM + 1)
    mean = cv2.blur(grey, box)
    spread = np.sqrt(np.maximum(cv2.blur(grey * grey, box) - mean * mean, 0))
    return outer, cv2.filter2D(grey, -1, _PATTERN) / (spread + 6)


def _widen(match: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    size = 2 * round(reach * SQUARE) + 1
    near = np.ones((size, size), np.uint8)
    return cv2.dilate(np.maximum(match, 0), near), cv2.dilate(np.maximum(-match, 0), near)


def _score(maps: tuple[np.ndarray, np.ndarray], quads: np.ndarray) -> np.ndarray:
    """quads: N x 4 x 2 in squares, (0, 0) = the network's first corner -> N scores, 0..1"""
    n = len(quads)
    x, y = quads[..., 0], quads[..., 1]
    u, v = np.broadcast_to(unit_board()[None], quads.shape).transpose(2, 0, 1)
    one, nil = np.ones_like(x), np.zeros_like(x)
    a = np.concatenate([np.stack([u, v, one, nil, nil, nil, -u * x, -v * x], -1),
                        np.stack([nil, nil, nil, u, v, one, -u * y, -v * y], -1)], 1)
    h = np.linalg.solve(a, np.concatenate([x, y], 1)[..., None])[..., 0]
    h = np.concatenate([h, np.ones((n, 1))], 1).reshape(n, 3, 3)
    spots = h @ _INNER
    spots = (spots[:, :2] / spots[:, 2:] + ROOM) * SQUARE
    col, row = np.clip(np.round(spots), 0, maps[0].shape[0] - 1).astype(int).transpose(1, 0, 2)
    light, dark = maps[0][row, col], maps[1][row, col]
    even = _TURNS > 0
    return np.maximum(np.where(even, light, dark).mean(1), np.where(even, dark, light).mean(1))


def _moved(quads: np.ndarray) -> np.ndarray:
    return np.abs(quads - unit_board()).mean((1, 2))


def crossing_score(image: np.ndarray, corners: np.ndarray) -> float:
    """How well the 49 crossings of this board match the picture, 0..1. 0 = can't tell."""
    if not has_room(corners, ROOM):
        return 0.0
    _, match = _match(image, np.float32(corners))
    return float(_score(_widen(match, STRICT), unit_board()[None].astype(np.float64))[0])


def snap_rows(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """snap(), and when another choice of rows matches the picture clearly better: that one"""
    best = snap(image, corners)
    score = crossing_score(image, best)
    if score >= GOOD_ENOUGH or not has_room(clockwise(corners), ROOM):
        return best
    for guess in right_rows(image, corners):
        other = snap(image, guess)
        if (points := crossing_score(image, other)) > max(score + CLEARLY, SQUARES_MATCH):
            best, score = other, points
    return best


def right_rows(image: np.ndarray, corners: np.ndarray, keep: int = 3) -> list[np.ndarray]:
    """The same board with its sides on other rows: the few best guesses, best first.
    They are rough: snap() has to follow."""
    outer, match = _match(image, clockwise(corners))
    maps = _widen(match, LOOSE)
    start = unit_board().astype(np.float64)
    # corner numbers of the two ends of a side; the left+right pair moves x, top+bottom moves y
    pairs = ((0, ((0, 3), (1, 2))), (1, ((0, 1), (3, 2))))
    guesses = []
    for order in (pairs, pairs[::-1]):
        beam = [start]
        for axis, (one, other) in order * 2:
            tries = []
            for quad in beam:
                many = np.repeat(quad[None], len(_ENDS) ** 2, 0)
                many[:, one, axis] = start[list(one), axis] + np.repeat(_ENDS, len(_ENDS), 0)
                many[:, other, axis] = start[list(other), axis] + np.tile(_ENDS, (len(_ENDS), 1))
                tries.append(many)
            many = np.concatenate(tries)
            points = _score(maps, many) - FARTHER_COSTS * _moved(many)
            beam = _different(many, points, keep)
        guesses += [(p, q) for q, p in zip(beam, _score(maps, np.array(beam))
                                           - FARTHER_COSTS * _moved(np.array(beam)))]
    guesses.sort(key=lambda g: -g[0])
    quads = np.array([q for _, q in guesses])
    best = _different(quads, np.array([p for p, _ in guesses]), keep)
    back = cv2.getPerspectiveTransform(unit_board((8 + 2 * ROOM) * SQUARE), outer)
    return [move((q + ROOM) * SQUARE, back) for q in best]


def _different(quads: np.ndarray, points: np.ndarray, keep: int) -> list[np.ndarray]:
    """The best few that are not almost the same board"""
    chosen: list[np.ndarray] = []
    for i in np.argsort(-points)[:400]:
        if all(np.abs(quads[i] - c).max() > 0.6 for c in chosen):
            chosen.append(quads[i])
            if len(chosen) == keep:
                break
    return chosen
