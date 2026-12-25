"""The board finder: geometry, drawn pages, reading corners off the network's maps."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.finder.finder import CELL, SIZE, best_quad, square_view, view
from src.finder.geometry import clockwise, corner_error, flatten, move, unit_board
from src.finder.page import draw_page, photograph
from src.screenshots.draw import ART_SIZE

QUAD = np.float32([[60, 70], [190, 50], [215, 200], [45, 180]])


def test_corner_error_counts_squares_and_ignores_the_starting_corner():
    board = unit_board(80) + 100  # one square = 10 pixels
    assert corner_error(np.roll(board, 2, axis=0), board) < 1e-3
    moved = board.copy()
    moved[2] += (3, 4)
    assert abs(corner_error(moved, board) - 0.5) < 1e-3


def test_clockwise_sorts_any_order():
    for order in ([2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]):
        assert np.allclose(clockwise(QUAD[order]), QUAD)


def bumps(spots) -> np.ndarray:
    across = (np.arange(SIZE // CELL) + 0.5) * CELL
    return np.max([np.exp(-((across[None] - x) ** 2 + (across[:, None] - y) ** 2) / (2 * CELL ** 2))
                   for x, y in spots], axis=0)


def test_best_quad_is_exact_and_ignores_a_false_corner():
    board = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillConvexPoly(board, np.int32(QUAD), 1)
    board = cv2.resize(board.astype(np.float32), (SIZE // CELL,) * 2, interpolation=cv2.INTER_AREA)
    corners = np.maximum(bumps(QUAD) * 0.8, bumps([(20, 240)]))  # the false one is the strongest
    quad, sure = best_quad(corners, board)
    assert np.abs(quad - QUAD).max() < 0.5 and sure > 0.8
    assert best_quad(np.zeros_like(corners), board) == (None, 0.0)


def test_view_moves_picture_and_points_together():
    image = np.zeros((900, 1600, 3), np.uint8)
    cv2.circle(image, (1200, 300), 25, (255, 255, 255), -1)
    matrix = square_view(np.zeros(2), np.array([1600.0, 900.0]), 0.04)
    row, col = np.argwhere(view(image, matrix)[..., 0] > 200).mean(0)
    assert np.abs(move([[1200, 300]], matrix)[0] - (col + 0.5, row + 0.5)).max() < 0.6


def test_drawn_pages_mark_the_true_board():
    """Cutting the board out along the marked corners must give a clean checkerboard."""
    art = np.zeros((12, ART_SIZE, ART_SIZE, 4), np.uint8)  # invisible pieces
    checks = np.indices((8, 8)).sum(0) % 2 == 0
    good = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        page, corners = draw_page(np.zeros((8, 8), np.int64), art, rng)
        if seed % 2:
            page, corners = photograph(page, corners, rng)
        assert corners.min() >= 0 and (corners <= np.array(page.shape[1::-1]) + 0.01).all()
        cells = flatten(page, corners, 256).reshape(8, 32, 8, 32, 3)[:, 4:28, :, 4:28].mean((1, 3, 4))
        good += np.median(cells[checks]) > np.median(cells[~checks]) + 8
    assert good >= 18  # a pop-up or deep shade may hide the pattern once in a while
