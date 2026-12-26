"""From a whole picture to a grid, with the shipped models."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.finder.geometry import corner_error, move, unit_board
from src.finder.finder import BoardFinder, Found
from src.finder.rows import crossing_score, snap_rows
from src.finder.snap import snap
from src.read import PictureReader, to_check
from src.squares.labels import fen_to_grid


@pytest.fixture(scope="module")
def reader() -> PictureReader:
    return PictureReader()


def place(board: np.ndarray, corners: np.ndarray, size=(1400, 900)) -> np.ndarray:
    """Put a board into a bigger page."""
    page = np.full((size[1], size[0], 3), (52, 46, 44), np.uint8)
    cv2.rectangle(page, (1050, 100), (1330, 700), (70, 64, 60), -1)
    cv2.putText(page, "1. e4 e5  2. Nf3", (1070, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220,) * 3, 1)
    matrix = cv2.getPerspectiveTransform(unit_board(board.shape[0]), corners)
    cv2.warpPerspective(board, matrix, size, dst=page, borderMode=cv2.BORDER_TRANSPARENT)
    return page


STRAIGHT = unit_board(640) + np.float32([330, 120])
TILTED = np.float32([[380, 130], [900, 170], [980, 790], [290, 740]])


@pytest.mark.parametrize("corners", [STRAIGHT, TILTED])
def test_boards_inside_a_page_are_found_and_read(reader, corners):
    right, files = 0, sorted(config.DATA_RAW_DIR.glob("*.jpg"))[:12]
    for path in files:
        board = cv2.resize(cv2.imread(str(path)), (800, 800))
        reading = reader.read(place(board, corners))
        assert reading is not None and not reading.standing
        assert corner_error(reading.corners, corners) < 0.1
        right += reading.grid == fen_to_grid(path.with_suffix(".fen").read_text())
    assert right >= 0.7 * len(files)


def test_no_board_no_answer(reader):
    page = place(np.full((800, 800, 3), 90, np.uint8), STRAIGHT)
    assert reader.read(page) is None


def test_snap_repairs_small_mistakes_and_leaves_plain_pictures_alone():
    board = cv2.resize(cv2.imread(str(config.DATA_RAW_DIR / "003.jpg")), (800, 800))
    page = place(board, TILTED)
    rough = TILTED + np.float32([[9, -7], [-8, 6], [7, 9], [-9, -6]])
    assert corner_error(snap(page, rough), TILTED) < 0.03 < corner_error(rough, TILTED)
    assert np.allclose(snap(np.full_like(page, 99), rough), rough)


def test_snap_works_at_every_angle():
    board = cv2.resize(cv2.imread(str(config.DATA_RAW_DIR / "005.jpg")), (800, 800))
    for i, angle in enumerate(range(0, 90, 3)):
        rng, a = np.random.default_rng(i), np.deg2rad(angle)
        turned = (unit_board(560) - 280) @ np.float32([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        corners = np.float32(turned + (700, 450) + rng.uniform(-30, 30, (4, 2)))
        rough = np.float32(corners + rng.uniform(-7, 7, (4, 2)))
        assert corner_error(snap(place(board, corners), rough), corners) < 0.04, f"{angle} degrees"


@pytest.mark.parametrize("wrong", [
    [[0, 1], [8, 1], [8, 8], [0, 8]],    # a row missing at the top
    [[0, 0], [9, 0], [9, 8], [0, 8]],    # a column too many
    [[0, 0], [8, 1], [8, 8], [0, 8]],    # only one corner on the wrong row
    [[-1, 0], [8, 0], [8, 7], [-1, 7]],  # two sides wrong
])
def test_a_side_on_the_wrong_row_is_repaired(wrong):
    board = cv2.resize(cv2.imread(str(config.DATA_RAW_DIR / "003.jpg")), (800, 800))
    page = place(board, TILTED)
    rough = move(np.float32(wrong), cv2.getPerspectiveTransform(unit_board(), TILTED))
    assert corner_error(snap(page, rough), TILTED) > 0.5  # too far off for snap() alone
    assert corner_error(snap_rows(page, rough), TILTED) < 0.04


def test_a_plain_picture_keeps_its_corners():
    page = np.full((900, 1400, 3), 99, np.uint8)
    assert np.allclose(snap_rows(page, TILTED), TILTED)


def test_very_tilted_boards_and_noise_do_no_harm():
    noise = np.random.default_rng(0).integers(0, 256, (900, 1400, 3), np.uint8)
    for near in range(100, 1300, 25):  # the near edge gets up to 12 times as long as the far one
        steep = np.float32([[650, 200], [750, 200], [700 + near / 2, 700], [700 - near / 2, 700]])
        assert corner_error(snap_rows(noise, steep), steep) < 0.8  # snap() may move this far
        assert crossing_score(noise, steep) < 0.55
    for shape in ((3, 2000, 3), (2000, 3, 3), (1, 1, 3)):
        snap_rows(np.zeros(shape, np.uint8), unit_board(1))


@pytest.mark.parametrize("sure, board_there, accepted", [
    (0.9, False, True), (0.6, True, True), (0.6, False, False), (0.4, True, False)])
def test_a_half_sure_board_needs_matching_squares(monkeypatch, sure, board_there, accepted):
    board = cv2.resize(cv2.imread(str(config.DATA_RAW_DIR / "003.jpg")), (800, 800))
    page = place(board if board_there else np.full((800, 800, 3), 90, np.uint8), TILTED)
    monkeypatch.setattr(BoardFinder, "find", lambda self, image, **_: Found(TILTED, sure))
    assert (BoardFinder().find_board(page) is not None) == accepted


class Stub:
    """A reader that is always equally sure"""

    def __init__(self, sure: float):
        self.sure, self.calls = np.full((8, 8), sure), 0
        self.grid, self.corners, self.doubtful = [["empty"] * 8 for _ in range(8)], TILTED, False

    def read(self, *_):
        self.calls += 1
        return self


@pytest.mark.parametrize("flat, real, asked, standing, real_was_asked", [
    (0.98, 0.99, None, False, 0),  # clearly a screen: the other reader isn't needed
    (0.90, 0.80, None, False, 1),  # flat wins clearly
    (0.90, 0.88, None, True, 1),   # not clearly: real pieces, seen from above
    (0.90, 0.99, False, False, 0),  # the user said: a screen
    (0.90, 0.10, True, True, 1),   # the user said: real pieces
])
def test_both_readers_try_when_it_is_not_clear(monkeypatch, flat, real, asked, standing, real_was_asked):
    reader = PictureReader()
    monkeypatch.setattr(reader.finder, "find_board", lambda image: Found(TILTED, 0.9, False))
    reader.flat_reader = Stub(flat)
    reader.standing_reader = Stub(real)
    assert reader.read(np.zeros((900, 1400, 3), np.uint8), asked).standing == standing
    assert reader.standing_reader.calls == real_was_asked


def test_unsure_squares_are_marked_and_king_and_queen_go_together():
    grid, sure = [["empty"] * 8 for _ in range(8)], np.ones((8, 8))
    grid[0][3], grid[0][4], grid[7][3], grid[7][4] = "q", "k", "Q", "K"
    sure[4, 4] = 0.5
    assert np.argwhere(to_check(grid, sure)).tolist() == [[4, 4]]
    sure[7, 4] = 0.6  # the white king is doubtful: check the white queen too, not the black one
    assert np.argwhere(to_check(grid, sure)).tolist() == [[4, 4], [7, 3], [7, 4]]


def test_the_mark_is_drawn_on_its_own_square():
    from src.debug.overlay import draw_checks
    board = np.zeros((config.WARP_SIZE, config.WARP_SIZE, 3), np.uint8)
    check = np.zeros((8, 8), bool)
    check[2, 5] = True
    drawn = draw_checks(board, [["empty"] * 8 for _ in range(8)], check).any(2)
    side = config.WARP_SIZE // 8
    assert drawn[2 * side:3 * side, 5 * side:6 * side].any()
    drawn[2 * side:3 * side, 5 * side:6 * side] = False
    assert not drawn.any()


def test_marks_turn_with_the_board_when_it_was_seen_from_the_side():
    """Photo turned by a quarter: the same squares must be marked, seen from the same player"""
    picture = cv2.imread(str(sorted((ROOT / "tests" / "pictures").glob("*.jpg"))[0]))
    reader = PictureReader()
    reading = reader.read(picture, standing=True)
    sure = reader.standing_reader.read(picture, reader.finder.find_board(picture).corners)
    assert sure.grid == reading.grid and np.array_equal(reading.check, to_check(sure.grid, sure.sure))
    corners = np.roll(sure.corners, 1, axis=0)  # start at a side corner: the reader turns it back
    again = reader.standing_reader.read(picture, corners)
    assert np.allclose(again.corners, sure.corners) and again.grid == sure.grid
    assert np.allclose(again.sure, sure.sure, atol=1e-3)
