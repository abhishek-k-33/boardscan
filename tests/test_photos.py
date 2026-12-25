"""Real (standing) pieces: camera geometry, upright cut-outs, and the shipped reader."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.finder.geometry import corner_error, move, unit_board
from src.photos.pieces import HEIGHT, SQUARES_BELOW, SQUARES_WIDE, WIDTH, camera, piece_views
from src.photos.reader import cut, quarter_turned
from src.photos.vary import new_colours, vary_light
from src.read import PictureReader
from src.squares.labels import fen_to_grid

PICTURES = json.loads((ROOT / "tests" / "pictures" / "list.json").read_text())
SIZE = (1536, 1152)


def true_camera(height: float, angle: float, focal: float = 1.1) -> np.ndarray:
    """Look at the middle of the board (4, 4, 0) from a distance of 14 squares."""
    place = np.array([4 + 14 * np.cos(height) * np.sin(angle), 4 + 14 * np.cos(height) * np.cos(angle),
                      14 * np.sin(height)])
    ahead = (np.array([4, 4, 0]) - place) / 14
    # the board's x points right and y points down, so with z up the axes are left-handed
    right = np.cross([0, 0, 1], ahead)
    right /= np.linalg.norm(right)
    down = np.cross(right, ahead)
    if (np.array([0, 0, 1]) @ down) > 0:
        down = -down
    turn = np.stack([right * np.sign(np.cos(0)), down, ahead])
    lens = np.array([[focal * SIZE[0], 0, SIZE[0] / 2], [0, focal * SIZE[0], SIZE[1] / 2], [0, 0, 1]])
    return lens @ np.column_stack([turn, -turn @ place])


def spot(matrix: np.ndarray, *point: float) -> np.ndarray:
    seen = matrix @ (*point, 1)
    return seen[:2] / seen[2]


@pytest.mark.parametrize("height", [0.5, 0.8, 1.2])
@pytest.mark.parametrize("angle", [0.0, 0.6, 2.5])
def test_camera_knows_where_the_tops_of_the_pieces_are(height, angle):
    truth = true_camera(height, angle)
    corners = np.float32([spot(truth, x, y, 0) for x, y in unit_board()])
    if cv2.contourArea(corners, oriented=True) < 0:  # seen in a mirror: not a real view
        truth[0] = SIZE[0] * truth[2] - truth[0]
        corners = np.float32([spot(truth, x, y, 0) for x, y in unit_board()])
    guess = camera(corners, SIZE)
    for x, y in ((0.5, 0.5), (7.5, 0.5), (3.5, 6.5)):
        assert np.linalg.norm(spot(guess, x, y, 1.8) - spot(truth, x, y, 1.8)) < 2


def test_views_put_every_foot_at_the_same_place():
    corners = np.float32([[520, 330], [1238, 499], [1069, 1061], [237, 915]])
    middles = move([[c + 0.5, r + 0.5] for r in range(8) for c in range(8)],
                   cv2.getPerspectiveTransform(unit_board(), corners))
    views = piece_views(corners, SIZE).reshape(64, 2, 3)
    feet = np.array([v @ (*m, 1) for v, m in zip(views, middles)])
    assert np.abs(feet - (WIDTH / 2, HEIGHT - SQUARES_BELOW * WIDTH / SQUARES_WIDE)).max() < 0.5


def test_quarter_turns_are_seen_by_the_colour_of_the_squares():
    for info in PICTURES:
        image = cv2.imread(str(ROOT / "tests" / "pictures" / f"{info['id']}.jpg"))
        corners = np.float32(list(info["corners"].values()))
        assert [quarter_turned(cut(image, np.roll(corners, k, axis=0))) for k in range(4)] == [
            False, True, False, True]


def test_variation_keeps_the_shape():
    image = cv2.imread(str(ROOT / "tests" / "pictures" / f"{PICTURES[0]['id']}.jpg"))
    corners = np.float32(list(PICTURES[0]["corners"].values()))
    for seed in range(5):
        rng = np.random.default_rng(seed)
        out = vary_light(new_colours(image, corners, rng)[None], rng)
        assert out.shape == (1, *image.shape) and out.dtype == np.uint8


@pytest.fixture(scope="module")
def reader() -> PictureReader:
    return PictureReader()


@pytest.mark.parametrize("info", PICTURES, ids=lambda p: p["id"])
@pytest.mark.parametrize("turns", range(4))
def test_whole_way_from_picture_to_grid(reader, info, turns):
    """Also with the photo turned: the grid must stay a proper view from a player's side."""
    image = cv2.imread(str(ROOT / "tests" / "pictures" / f"{info['id']}.jpg"))
    corners = np.float32(list(info["corners"].values()))
    middle = np.float32([image.shape[1], image.shape[0]]) / 2
    angle = np.deg2rad((0, 12, -12, 25)[turns])
    turn = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    matrix = np.column_stack([turn, np.max(middle) * 1.35 - turn @ middle])
    side = int(np.max(middle) * 2.7)
    image = cv2.warpAffine(image, matrix, (side, side), borderValue=(90, 90, 90))
    corners = np.float32(corners @ turn.T + matrix[:, 2])

    reading = reader.read(image)
    assert reading is not None and reading.standing
    assert corner_error(reading.corners, corners) < 0.25
    start = int(np.linalg.norm(corners - reading.corners[0], axis=1).argmin())
    assert start % 2 == 0  # a player's side, never from the side of the board
    truth = np.rot90(np.array(fen_to_grid(info["placement"]), dtype=object), start)
    assert (np.array(reading.grid, dtype=object) != truth).sum() <= 2
    assert reading.board.shape == (config.WARP_SIZE, config.WARP_SIZE, 3)
