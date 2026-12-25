"""The board generator and the screenshot reader. No downloaded artwork needed."""
import sys
from pathlib import Path

import chess
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.screenshots import styles
from src.screenshots.draw import ART_SIZE, draw_board, game_position
from src.screenshots.invent import invent_set
from src.screenshots.reader import ScreenshotReader, apply_rules
from src.squares.labels import fen_to_grid, grid_to_placement


def test_test_styles_never_appear_in_training():
    everything = styles.TRAIN + styles.TUNE + styles.TEST
    assert len(set(everything)) == len(everything)


def test_drawn_pieces_sit_where_the_label_says():
    art = np.zeros((12, ART_SIZE, ART_SIZE, 4), np.uint8)
    art[..., 3] = 255
    art[..., 2] = 255  # every piece is a pure red block
    grid = np.zeros((8, 8), np.int64)
    grid[0, 0], grid[2, 5], grid[7, 6] = 1, 8, 12
    for seed in range(20):
        board = draw_board(grid, art, np.random.default_rng(seed)).astype(int)
        cells = board.reshape(8, 64, 8, 64, 3)[:, 24:40, :, 24:40].mean((1, 3))
        red = cells[..., 2] - cells[..., :2].max(-1)
        assert set(map(tuple, np.argwhere(red >= np.sort(red.ravel())[-3]))) == {(0, 0), (2, 5), (7, 6)}


def test_game_positions_are_real_positions():
    for seed in range(10):
        grid = game_position(np.random.default_rng(seed))
        placement = grid_to_placement([[config.CLASS_LABELS[k] for k in row] for row in grid])
        board = chess.Board(f"{placement} w - - 0 1")
        assert board.king(chess.WHITE) is not None and board.king(chess.BLACK) is not None


def chances_for(placement: str) -> np.ndarray:
    """A model that is 90% sure of every square of this position."""
    chances = np.full((13, 8, 8), 0.1 / 12)
    for r, row in enumerate(fen_to_grid(placement)):
        for c, cell in enumerate(row):
            chances[config.CLASS_LABELS.index(cell), r, c] = 0.9
    return chances


def as_placement(best: np.ndarray) -> str:
    return grid_to_placement([[config.CLASS_LABELS[k] for k in row] for row in best])


def test_rules_leave_a_good_answer_alone():
    placement = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R"
    assert as_placement(apply_rules(chances_for(placement))) == placement


def test_rules_turn_the_weaker_second_king_into_a_queen():
    chances = chances_for("3qk3/8/8/8/8/8/8/3KK3")  # d1 is really a queen
    chances[:, 7, 3] = 0
    chances[[config.CLASS_LABELS.index("K"), config.CLASS_LABELS.index("Q")], 7, 3] = 0.6, 0.4
    assert as_placement(apply_rules(chances)) == "3qk3/8/8/8/8/8/8/3QK3"


def test_rules_no_pawn_on_the_last_rank():
    chances = chances_for("P3k3/8/8/8/8/8/8/4K3")
    chances[config.CLASS_LABELS.index("B"), 0, 0] = 0.05
    assert as_placement(apply_rules(chances)) == "B3k3/8/8/8/8/8/8/4K3"


def test_rules_accept_a_board_without_kings():
    chances = np.zeros((13, 8, 8))
    chances[0] = 1
    assert as_placement(apply_rules(chances)) == "8/8/8/8/8/8/8/8"


def test_invented_sets_have_twelve_visible_pieces():
    knights = np.full((2, ART_SIZE, ART_SIZE, 4), 200, np.uint8)
    for seed in range(20):
        pieces = invent_set(knights, np.random.default_rng(seed), ART_SIZE)
        assert pieces.shape == (12, ART_SIZE, ART_SIZE, 4)
        shapes = pieces[..., 3] > 128
        assert all(300 < shape.sum() < ART_SIZE ** 2 * 0.98 or shape.all() for shape in shapes)


def test_reader_doubts_pictures_that_are_not_a_cropped_board():
    reader = ScreenshotReader()
    board = cv2.imread(str(config.DATA_RAW_DIR / "002.jpg"))
    page = cv2.copyMakeBorder(board, 60, 200, 90, 400, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    assert not reader.read(board).doubtful
    assert reader.read(page).doubtful
    assert reader.read(np.zeros((400, 400, 3), np.uint8)).doubtful


def test_the_shipped_reader_reads_the_repo_boards():
    reader = ScreenshotReader()
    images = sorted(config.DATA_RAW_DIR.glob("*.jpg"))
    right = sum(reader.read(cv2.imread(str(p))).grid == fen_to_grid(p.with_suffix(".fen").read_text())
                for p in images)
    assert right >= 0.75 * len(images)
