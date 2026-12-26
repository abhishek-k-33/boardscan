"""From any picture to an 8x8 grid: find the board, cut it out, pick the right reader."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

import config
from src.finder.finder import BoardFinder
from src.finder.geometry import flatten
from src.photos.reader import PhotoReader
from src.screenshots.reader import DOUBT_MESSAGE, ScreenshotReader

# Photos from straight above look flat to the finder. When the flat reader isn't very sure,
# the reader for real pieces tries too, and "flat" has to win clearly. On screens and pages
# it does: by 0.16 on average, in 19 of 20 pictures by more than 0.08.
FLAT_IS_SURE, FLAT_WINS_BY = 0.95, 0.06
# Squares the reader is less sure about are marked for a check. Chosen on practice pictures:
# there, every board with a mistake got at least one mark.
CHECK_BELOW = 0.9
NO_BOARD = "No chessboard found. Is the whole board in the picture, with all four corners?"


@dataclass
class BoardReading:
    corners: np.ndarray    # 4x2, in pixels of the picture
    board: np.ndarray      # the board cut out, WARP_SIZE x WARP_SIZE
    grid: list[list[str]]  # row 0 = top of the cut-out board
    standing: bool         # real pieces, not a screen or a page
    warnings: list[str]
    check: np.ndarray      # 8x8, True = the reader may be wrong here


def to_check(grid: list[list[str]], sure: np.ndarray) -> np.ndarray:
    """-> 8x8, True where a person should look. There is one king per side, so when king and
    queen are mixed up both are wrong, but the reader is unsure about only one of them."""
    marked, labels = sure < CHECK_BELOW, np.array(grid)
    for pair in ("KQ", "kq"):
        both = np.isin(labels, list(pair))
        if (marked & both).any():
            marked = marked | both
    return marked


class PictureReader:
    def __init__(self):
        self.finder = BoardFinder()
        self.flat_reader = ScreenshotReader()

    @cached_property
    def standing_reader(self) -> PhotoReader:  # only loaded when used
        return PhotoReader()

    def read(self, image: np.ndarray, standing: bool | None = None) -> BoardReading | None:
        """image: BGR. standing: real pieces? None = let the finder decide.
        Returns None when there is no board."""
        found = self.finder.find_board(image)
        if found is None:
            return None
        corners, reading = found.corners, None
        if not (found.standing if standing is None else standing):
            reading = self.flat_reader.read(flatten(image, corners, config.SCREENSHOT_INPUT_SIZE))
        flat = reading is not None
        if reading is None or (standing is None and reading.sure.mean() < FLAT_IS_SURE):
            real = self.standing_reader.read(image, corners)
            if reading is None or reading.sure.mean() - real.sure.mean() < FLAT_WINS_BY:
                reading, flat = real, False
                corners = real.corners  # maybe a quarter turned, so that a player sits below
        board = flatten(image, corners, config.WARP_SIZE, sort=False)
        return BoardReading(corners, board, reading.grid, not flat,
                            [DOUBT_MESSAGE] if reading.doubtful else [],
                            to_check(reading.grid, reading.sure))
