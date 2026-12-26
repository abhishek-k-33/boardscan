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
from src.finder.rows import snap_rows
from src.finder.snap import snap
from src.read import PictureReader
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
