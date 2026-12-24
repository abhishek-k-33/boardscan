"""The scoring script must not let empty squares hide wrong pieces."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.score import Tally, flatten, tilt
from src.squares.labels import fen_to_grid

TWO_KINGS = fen_to_grid("4k3/8/8/8/8/8/8/4K3")


def test_all_empty_answer_scores_zero_pieces():
    t = Tally()
    t.add([["empty"] * 8 for _ in range(8)], TWO_KINGS)
    assert (t.squares_ok, t.pieces, t.pieces_ok, t.boards_ok) == (62, 2, 0, 0)


def test_perfect_answer_and_missing_board():
    t = Tally()
    t.add(TWO_KINGS, TWO_KINGS)
    t.add(None, TWO_KINGS)  # board not found: counts as fully wrong
    assert (t.boards, t.squares_ok, t.pieces, t.pieces_ok, t.boards_ok) == (2, 64, 4, 2, 1)


def test_tilt_then_flatten_gives_the_board_back():
    board = np.zeros((800, 800, 3), np.uint8)
    board[:400, :400] = 255
    photo, corners = tilt(board, seed=1)
    back = flatten(photo, corners)
    assert back[200, 200].min() > 240 and back[600, 600].max() < 15
