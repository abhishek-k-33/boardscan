"""Draw chessboard screenshots with exact labels, for training and testing.

Every board gets random colours, square size, coordinates, last-move highlights,
arrows, move dots and JPEG damage, and is cut out slightly wrong on purpose, the
way a board finder would. `vary_pieces` also recolours, mirrors and stretches the
pieces; it is only for training, so test styles keep their real shapes and colours.
"""
from collections.abc import Callable
from pathlib import Path

import chess
import cv2
import numpy as np

import config

PIECES = config.CLASS_LABELS[1:]  # P N B R Q K p n b r q k
ART_SIZE = 128
BOARD_PX = config.SCREENSHOT_INPUT_SIZE


def load_art(styles: tuple[str, ...], folder: Path = config.PIECE_ART_DIR) -> dict[str, np.ndarray]:
    missing = [s for s in styles if not (folder / f"{s}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"no artwork for {missing}: run scripts/get_piece_art.py")
    return {s: np.load(folder / f"{s}.npy") for s in styles}


def game_position(rng: np.random.Generator) -> np.ndarray:
    """8x8 class numbers after a random number of random legal moves."""
    board = chess.Board()
    for _ in range(int(rng.integers(0, 120))):
        moves = list(board.legal_moves)
        if not moves:
            break
        board.push(moves[rng.integers(len(moves))])
    grid = np.zeros((8, 8), np.int64)
    for square, piece in board.piece_map().items():
        grid[7 - chess.square_rank(square), chess.square_file(square)] = (
            1 + PIECES.index(piece.symbol()))
    return grid


def random_position(rng: np.random.Generator) -> np.ndarray:
    """Any piece anywhere, so rare pieces are seen as often as pawns."""
    filled = rng.random((8, 8)) < rng.uniform(0.2, 0.8)
    return np.where(filled, rng.integers(1, 13, (8, 8)), 0)


def _hsv(h: float, s: float, v: float) -> np.ndarray:
    return cv2.cvtColor(np.uint8([[[h % 180, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def _square_colours(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    hue, sat = rng.uniform(0, 180), rng.uniform(0, 170)
    light = _hsv(hue + rng.uniform(-15, 15), sat * rng.uniform(0, 0.5), rng.uniform(190, 255))
    dark = _hsv(hue, sat, rng.uniform(85, 185))
    return light, dark


def _vary(art: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    art = art.astype(np.float32)
    if rng.random() < 0.4:  # new colours: White's pieces stay lighter than Black's
        ranges = ((rng.uniform(0, 110), rng.uniform(205, 255)),
                  (rng.uniform(0, 30), rng.uniform(60, 150)))
        for part, (low, high) in zip((slice(0, 6), slice(6, 12)), ranges):
            grey = art[part, ..., :3].mean(-1, keepdims=True)
            visible = art[part, ..., 3:] > 128
            top = max(60.0, float(np.percentile(grey[visible], 95)))
            vivid = part.start == 6 and rng.random() < 0.35  # "Black" can be bright red or blue
            if vivid:
                high = rng.uniform(150, 250)
            tint = _hsv(rng.uniform(0, 180), rng.uniform(140, 250) if vivid else rng.uniform(0, 110), 255) / 255
            art[part, ..., :3] = (low + np.clip(grey / top, 0, 1) * (high - low)) * tint
    if rng.random() < 0.4:  # thicker outline
        rim = int(rng.integers(1, 5))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim + 1, 2 * rim + 1))
        inks = (rng.uniform(0, 60), rng.uniform(190, 255) if rng.random() < 0.3 else rng.uniform(0, 30))
        art = art.copy()
        for i, image in enumerate(art):
            old = image[..., 3:] / 255
            image[..., :3] = image[..., :3] * old + inks[i // 6] * (1 - old)
            image[..., 3] = cv2.dilate(image[..., 3], kernel)
    if rng.random() < 0.5:  # bend: wider here, slimmer there, the same for the whole set
        y, x = np.mgrid[0:ART_SIZE, 0:ART_SIZE].astype(np.float32)
        wave = np.sin(y / ART_SIZE * rng.uniform(3, 9) + rng.uniform(0, 6)) * rng.uniform(0, 0.18)
        middle = ART_SIZE / 2
        bent_x = (middle + (x - middle) * (1 + wave)).astype(np.float32)
        bent_y = (y + np.sin(y / ART_SIZE * np.pi) * rng.uniform(-9, 9)).astype(np.float32)
        art = np.stack([cv2.remap(image, bent_x, bent_y, cv2.INTER_LINEAR) for image in art])
    out = np.empty_like(art)
    for i, image in enumerate(art):
        sx, sy = rng.uniform(0.82, 1.08, 2) * (-1 if rng.random() < 0.25 else 1, 1)
        angle = np.deg2rad(rng.uniform(-4, 4))
        a = np.float32([[sx * np.cos(angle), -sy * np.sin(angle)],
                        [sx * np.sin(angle), sy * np.cos(angle)]])
        c = np.float32([ART_SIZE / 2, ART_SIZE / 2])
        out[i] = cv2.warpAffine(image, np.column_stack([a, c - a @ c]), (ART_SIZE, ART_SIZE))
    return out


def _paste(canvas: np.ndarray, picture: np.ndarray, x: int, y: int) -> None:
    h, w = picture.shape[:2]
    alpha = picture[..., 3:] / 255
    area = canvas[y:y + h, x:x + w]
    area += (picture[..., :3] - area) * alpha


def _overlay(canvas: np.ndarray, draw: Callable[[np.ndarray], None], strength: float) -> None:
    """Draw on an 8-bit copy (OpenCV text needs that) and blend it in."""
    copy = np.clip(canvas, 0, 255).astype(np.uint8)
    draw(copy)
    canvas += (copy - canvas) * strength


def paint_board(grid: np.ndarray, art: np.ndarray, rng: np.random.Generator,
                vary_pieces: bool = False) -> tuple[np.ndarray, int]:
    """grid: 8x8 class numbers, row 0 = top -> (BGR picture as floats, square size).
    The board has a plain frame around it, half a square wide."""
    cell = int(rng.integers(26, 105))
    pad = cell // 2
    size = 8 * cell
    colours = _square_colours(rng)
    canvas = np.empty((size + 2 * pad, size + 2 * pad, 3), np.float32)
    canvas[:] = _hsv(rng.uniform(0, 180), rng.uniform(0, 120), rng.uniform(20, 255))
    board = canvas[pad:pad + size, pad:pad + size]

    def square(r: int, c: int) -> np.ndarray:
        return board[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell]

    for r in range(8):
        for c in range(8):
            square(r, c)[:] = colours[(r + c) % 2]
    if rng.random() < 0.4:  # wood, marble or speckled stone, often stronger on one colour
        fine, long = rng.choice([1, 2, 4, 8]), rng.choice([1, 1, 5, 12])
        shape = (size // fine + 1, size // (fine * long) + 1)
        rough = rng.normal(0, 1, shape if rng.random() < 0.5 else shape[::-1]).astype(np.float32)
        rough = cv2.resize(rough, (size, size), interpolation=cv2.INTER_LINEAR)
        dark = (np.add.outer(np.arange(size) // cell, np.arange(size) // cell) % 2).astype(np.float32)
        strength = np.where(dark > 0, rng.uniform(3, 45), rng.uniform(0, 15))
        board += (rough * strength)[..., None]
    if rng.random() < 0.15:  # thin lines between squares
        for k in range(1, 8):
            board[k * cell] = board[:, k * cell] = rng.uniform(0, 120)
    if rng.random() < 0.6:  # last move, selected square, king in check
        glow = _hsv(rng.choice([25, 30, 45, 60, 100, 0]), rng.uniform(80, 255), rng.uniform(150, 255))
        strength = rng.uniform(0.25, 0.75)
        for r, c in rng.integers(0, 8, (int(rng.integers(1, 4)), 2)):
            square(r, c)[:] += (glow - square(r, c)) * strength
    if rng.random() < 0.6:  # coordinates inside the squares
        scale, corner = cell / rng.uniform(75, 120), rng.random() < 0.5

        def coordinates(image: np.ndarray) -> None:
            for k in range(8):
                rank = (int((0.05 if corner else 0.78) * cell), int((k + 0.27) * cell))
                file = (int((k + 0.8) * cell), int(7.93 * cell))
                for text, place, shade in ((str(8 - k), rank, colours[(k + 1) % 2]),
                                           ("abcdefgh"[k], file, colours[k % 2])):
                    cv2.putText(image, text, place, cv2.FONT_HERSHEY_SIMPLEX, scale,
                                shade.tolist(), max(1, round(scale * 2)), cv2.LINE_AA)
        _overlay(board, coordinates, 1.0)

    if vary_pieces:
        art = _vary(art, rng)
    side = max(8, round(cell * rng.uniform(0.8, 1.0)))
    small = [cv2.resize(a, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) for a in art]
    offset = (cell - side) // 2
    shadow = rng.random() < 0.15
    for r, c in zip(*np.nonzero(grid)):
        x, y = pad + c * cell + offset, pad + r * cell + offset
        picture = small[grid[r, c] - 1]
        if shadow:
            dark = picture * (0, 0, 0, 0.4)
            _paste(canvas, dark, x + cell // 25, y + cell // 25)
        _paste(canvas, picture, x, y)

    if rng.random() < 0.2:  # dots on squares a piece may move to
        spots = [(int(pad + (c + 0.5) * cell), int(pad + (r + 0.5) * cell))
                 for r, c in rng.integers(0, 8, (int(rng.integers(1, 8)), 2))]
        radius = int(cell * rng.uniform(0.1, 0.2))

        def dots(image: np.ndarray) -> None:
            for spot in spots:
                cv2.circle(image, spot, radius, (40, 60, 40), -1, cv2.LINE_AA)
        _overlay(canvas, dots, 0.4)
    if rng.random() < 0.15:  # an analysis arrow
        a, b = (tuple(int(v) for v in (rng.integers(0, 8, 2) + 0.5) * cell + pad) for _ in range(2))
        colour = _hsv(rng.choice([20, 60, 0, 110]), 200, rng.uniform(120, 230)).tolist()
        width = max(2, int(cell * rng.uniform(0.1, 0.2)))
        _overlay(canvas, lambda image: cv2.arrowedLine(image, a, b, colour, width, cv2.LINE_AA,
                                                       tipLength=0.15), rng.uniform(0.4, 0.8))
    return canvas, cell


def draw_board(grid: np.ndarray, art: np.ndarray, rng: np.random.Generator,
               vary_pieces: bool = False) -> np.ndarray:
    """grid: 8x8 class numbers, row 0 = top -> BOARD_PX x BOARD_PX BGR picture,
    cut out along the board's edges, not quite exactly."""
    canvas, cell = paint_board(grid, art, rng, vary_pieces)
    pad, size = cell // 2, 8 * cell
    corners = np.float32([[0, 0], [size, 0], [size, size], [0, size]]) + pad
    corners += rng.uniform(-0.05, 0.05, (4, 2)).astype(np.float32) * cell
    target = np.float32([[0, 0], [BOARD_PX, 0], [BOARD_PX, BOARD_PX], [0, BOARD_PX]])
    canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 96))]
        canvas = cv2.imdecode(cv2.imencode(".jpg", canvas, quality)[1], cv2.IMREAD_COLOR)
    if cell > BOARD_PX / 8:  # shrink cleanly instead of skipping pixels
        shrink = BOARD_PX / 8 / cell
        canvas = cv2.resize(canvas, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        corners *= canvas.shape[0] / (size + 2 * pad)
    return cv2.warpPerspective(canvas, cv2.getPerspectiveTransform(corners, target),
                               (BOARD_PX, BOARD_PX), borderMode=cv2.BORDER_REPLICATE)
