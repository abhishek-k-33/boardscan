"""Draw made-up web pages and phone screens with a chessboard somewhere on them.

Only used to train and test the board finder. Around the board go the things that
confuse a finder in real life: player bars as wide as the board, an evaluation bar
right next to it, move lists, buttons, pictures, small extra boards.
"""
import cv2
import numpy as np

from src.finder.geometry import move, unit_board
from src.screenshots.draw import paint_board

FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX)
LETTERS = np.array(list("abcdefghNBRQKx+#=0123456789 eaint sorl  "))


def _colour(rng: np.random.Generator, dark: bool) -> np.ndarray:
    base = rng.uniform(8, 75) if dark else rng.uniform(190, 255)
    return np.clip(base + rng.uniform(-12, 12, 3), 0, 255)


def _box(page: np.ndarray, x: int, y: int, w: int, h: int, colour) -> None:
    page[max(0, y):max(0, y + h), max(0, x):max(0, x + w)] = colour


def _text(page: np.ndarray, x: int, y: int, height: int, rng: np.random.Generator, colour) -> None:
    words = "".join(rng.choice(LETTERS, int(rng.integers(3, 26))))
    cv2.putText(page, words, (int(x), int(y + height)), FONTS[rng.integers(3)], height / 24,
                [float(v) for v in colour], max(1, round(height / 13)), cv2.LINE_AA)


def _thumbnail(page: np.ndarray, x: int, y: int, side: int, rng: np.random.Generator) -> None:
    """A small picture: noise, a face-like blob, or a tiny chessboard."""
    kind = rng.random()
    if kind < 0.35:
        small = rng.integers(0, 256, (int(rng.integers(2, 7)),) * 2 + (3,)).astype(np.uint8)
        picture = cv2.resize(small, (side, side), interpolation=cv2.INTER_CUBIC)
    elif kind < 0.6:
        picture = np.full((side, side, 3), rng.integers(0, 256, 3), np.uint8)
        cv2.circle(picture, (side // 2, side // 2), side // 3, rng.integers(0, 256, 3).tolist(), -1)
    else:
        checks = np.indices((8, 8)).sum(0) % 2
        colours = np.array([rng.integers(150, 256, 3), rng.integers(40, 170, 3)], np.uint8)
        picture = cv2.resize(colours[checks], (side, side), interpolation=cv2.INTER_NEAREST)
    area = page[max(0, y):max(0, y + side), max(0, x):max(0, x + side)]
    area[:] = picture[:area.shape[0], :area.shape[1]]


def _clutter(page: np.ndarray, rng: np.random.Generator, dark: bool, unit: int) -> None:
    height, width = page.shape[:2]
    ink = _colour(rng, not dark)
    for _ in range(int(rng.integers(0, 9))):  # panels with rows of text
        w, h = int(rng.uniform(1, 9) * unit), int(rng.uniform(0.5, 9) * unit)
        x, y = int(rng.uniform(-0.1, 1) * width), int(rng.uniform(-0.1, 1) * height)
        _box(page, x, y, w, h, _colour(rng, dark if rng.random() < 0.8 else not dark))
        line = int(rng.uniform(0.22, 0.5) * unit)
        for row in range(int(rng.integers(0, 1 + max(1, h // (2 * line))))):
            _text(page, x + line, y + line // 2 + row * 2 * line, line, rng, ink)
    for _ in range(int(rng.integers(0, 5))):  # buttons
        w, h = int(rng.uniform(0.6, 4) * unit), int(rng.uniform(0.4, 1) * unit)
        x, y = int(rng.uniform(0, 1) * width), int(rng.uniform(0, 1) * height)
        _box(page, x, y, w, h, rng.integers(0, 256, 3))
        _text(page, x + h // 4, y + h // 4, h // 2, rng, _colour(rng, rng.random() < 0.5))
    for _ in range(int(rng.integers(0, 4))):
        side = int(rng.uniform(0.5, 2.6) * unit)
        _thumbnail(page, int(rng.uniform(0, 1) * width), int(rng.uniform(0, 1) * height), side, rng)


def draw_page(grid: np.ndarray, art: np.ndarray, rng: np.random.Generator,
              vary_pieces: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """-> (BGR screenshot, the board's corners)"""
    board, unit = paint_board(grid, art, rng, vary_pieces)
    pad, side = unit // 2, 8 * unit
    frame = int(rng.integers(0, pad + 1)) if rng.random() < 0.35 else 0
    board = board[pad - frame:pad + side + frame, pad - frame:pad + side + frame]
    board = np.clip(board, 0, 255).astype(np.uint8)

    shape = rng.random()
    if shape < 0.45:  # computer
        height = side * rng.uniform(1.02, 2.4)
        width = height * rng.uniform(1.2, 2.1)
    elif shape < 0.75:  # phone held upright
        width = side * (1.0 if rng.random() < 0.5 else rng.uniform(1.0, 1.15))
        height = width * rng.uniform(1.4, 2.2)
    else:  # cut out roughly around the board
        width, height = side * rng.uniform(1.0, 1.35, 2)
    width, height = max(int(width), side), max(int(height), side)
    dark = rng.random() < 0.5
    page = np.empty((height, width, 3), np.float32)
    page[:] = _colour(rng, dark)
    if rng.random() < 0.2:  # soft shade from top to bottom
        page += np.linspace(-15, 15, height, dtype=np.float32)[:, None, None]
    page = np.clip(page, 0, 255).astype(np.uint8)
    _clutter(page, rng, dark, unit)

    x, y = int(rng.integers(0, width - side + 1)), int(rng.integers(0, height - side + 1))
    ink = _colour(rng, not dark)
    if rng.random() < 0.5:  # player names above and below
        bar, tone = int(rng.uniform(0.5, 1.1) * unit), _colour(rng, dark)
        for top in (y - bar, y + side):
            _box(page, x, top, side, bar, tone)
            if 0 <= top < height:
                _text(page, x + bar, top + bar // 4, bar // 2, rng, ink)
                if rng.random() < 0.5:
                    _thumbnail(page, x, top, bar, rng)
    left, top = max(0, frame - x), max(0, frame - y)
    area = page[max(0, y - frame):y + side + frame, max(0, x - frame):x + side + frame]
    area[:] = board[top:top + area.shape[0], left:left + area.shape[1]]
    if rng.random() < 0.35:  # evaluation bar
        thick, gap = int(rng.uniform(0.15, 0.6) * unit), int(rng.uniform(0, 0.3) * unit)
        bx = x - gap - thick if rng.random() < 0.6 else x + side + gap
        split = int(rng.uniform(0.05, 0.95) * side)
        _box(page, bx, y, thick, split, rng.uniform(20, 90))
        _box(page, bx, y + split, thick, side - split, rng.uniform(220, 255))
    if rng.random() < 0.06:  # a message on top of the board
        w, h = rng.uniform(1.5, 5, 2) * unit
        _box(page, int(x + rng.uniform(0, side - w)), int(y + rng.uniform(0, side - h)),
             int(w), int(h), _colour(rng, dark))
    if rng.random() < 0.5:
        quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 96))]
        page = cv2.imdecode(cv2.imencode(".jpg", page, quality)[1], cv2.IMREAD_COLOR)
    return page, unit_board(side) + np.float32([x, y])


def photograph(page: np.ndarray, corners: np.ndarray, rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray]:
    """A phone photo of that screen or of a printed page: tilted, uneven light, soft."""
    height, width = page.shape[:2]
    span = max(height, width)
    out = 700
    edges = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    angle, zoom = np.deg2rad(rng.normal(0, 9)), out / span * rng.uniform(0.7, 1.25)
    turn = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * zoom
    seen = (edges - edges.mean(0)) @ turn.T + rng.uniform(-0.11, 0.11, (4, 2)) * out + out / 2
    matrix = cv2.getPerspectiveTransform(edges, np.float32(seen))
    board = move(corners, matrix)  # aim the camera so that the whole board is in the photo
    low, high = board.min(0), board.max(0)
    fit = min(1.0, 0.97 * out / float((high - low).max()))
    shift = np.clip(0, 0.01 * out - low * fit, 0.99 * out - high * fit)
    matrix = np.array([[fit, 0, shift[0]], [0, fit, shift[1]], [0, 0, 1]]) @ matrix
    if zoom < 0.7:
        page = cv2.GaussianBlur(page, (0, 0), 0.4 / zoom)
    desk = cv2.resize(rng.normal(rng.uniform(40, 210), rng.uniform(2, 30), (24, 24, 3)).astype(np.float32),
                      (out, out), interpolation=cv2.INTER_CUBIC)
    inside = cv2.warpPerspective(np.ones((height, width), np.float32), matrix, (out, out))[..., None]
    photo = cv2.warpPerspective(page.astype(np.float32), matrix, (out, out)) * inside + desk * (1 - inside)
    light = cv2.resize(rng.uniform(0.65, 1.2, (3, 3)).astype(np.float32), (out, out),
                       interpolation=cv2.INTER_CUBIC)
    photo = cv2.GaussianBlur(photo * light[..., None], (0, 0), rng.uniform(0.3, 1.6))
    photo += rng.normal(0, rng.uniform(0, 9), photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8), move(corners, matrix)
