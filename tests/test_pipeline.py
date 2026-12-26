"""End-to-end smoke test (Modules 1-3 on synthetic data).

Composes a full 800x800 board from rendered piece squares, then runs the real
pipeline: slice (bias 0 to match classifier training) -> classify -> FEN.
Also covers the chess engine, and doing without it.
"""
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import config
from render_synthetic_squares import render_square
from src.squares.slicer import slice_board
from src.squares.classifier import PieceClassifier
from src.squares.labels import fen_to_grid
from src.notation.fen import grid_to_fen
from src.notation.engine import analyze

POSITIONS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",  # startpos
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R",  # open game
]


def compose_board(placement: str, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = fen_to_grid(placement)
    board = np.zeros((800, 800, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            dark = (r + c) % 2 == 1
            sq = render_square(grid[r][c], rng, dark)
            board[r * 100:(r + 1) * 100, c * 100:(c + 1) * 100] = sq
    return board


def pipe(placement: str, seed: int) -> str:
    board = compose_board(placement, seed)
    clf = PieceClassifier()
    crops = slice_board(board, vertical_bias_px=0)
    grid = clf.predict_grid(crops)
    res = grid_to_fen(grid)
    assert res.ok, res.error
    return res.placement


def test_end_to_end_exact_fen():
    for i, placement in enumerate(POSITIONS):
        assert pipe(placement, seed=i) == placement


START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
has_engine = pytest.mark.skipif(
    not (shutil.which("stockfish") or Path(config.STOCKFISH_PATH).is_file()) and "CI" not in os.environ,
    reason="Stockfish is not installed")  # on GitHub it must be there


def test_engine_degraded_without_binary(monkeypatch):
    monkeypatch.setenv("PATH", "")
    res = analyze(START, path="/nonexistent/stockfish")
    assert res.ok and res.degraded and res.score_cp is None
    assert "FEN-only" in res.error


@has_engine
def test_engine_finds_the_best_move():
    res = analyze(START)
    assert res.ok and not res.degraded and res.best_move and abs(res.score_cp) < 100
    white = analyze("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    assert white.pv_san == ["Ra8#"] and white.verdict == "White mates in 1"
    black = analyze("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1")
    assert black.pv_san == ["Ra1#"] and black.verdict == "Black mates in 1"
    assert analyze("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").verdict.startswith(("White is better", "White mates"))


@pytest.mark.parametrize("fen, reason", [
    ("4k3/4R3/8/8/8/8/8/4K3 w - - 0 1", "Is it Black's move?"),
    ("8/8/8/3Q4/8/8/8/8 w - - 0 1", "king is missing"),
    ("4k3/pppppppp/p7/8/8/8/8/4K3 w - - 0 1", "too many pieces or pawns"),
    ("8/8/8/3kK3/8/8/8/8 w - - 0 1", "in check"),
    ("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1", "checkmate"),
])
def test_impossible_or_finished_positions_get_a_reason(fen, reason):
    res = analyze(fen)
    assert not res.ok and reason in res.error
