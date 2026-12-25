"""From any picture to an 8x8 grid: find the board, cut it out, pick the right reader."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np

import config
from src.finder.finder import BoardFinder
from src.finder.geometry import flatten
from src.screenshots.reader import DOUBT_MESSAGE, ScreenshotReader
from src.squares.slicer import slice_board

# Chosen on the TUNE styles and validation photos: real boards score 0.82 or more.
SURE_ENOUGH = 0.78
NO_BOARD = "No chessboard found. Is the whole board in the picture, with all four corners?"
OLD_READER = "Real pieces are still read by the old reader, which is often wrong. Check every square."


@dataclass
class BoardReading:
    corners: np.ndarray    # 4x2, in pixels of the picture
    board: np.ndarray      # the board cut out, WARP_SIZE x WARP_SIZE
    grid: list[list[str]]  # row 0 = top of the cut-out board
    standing: bool         # real pieces, not a screen or a page
    warnings: list[str]


class PictureReader:
    def __init__(self):
        self.finder = BoardFinder()
        self.flat_reader = ScreenshotReader()

    @cached_property
    def standing_reader(self):
        from src.squares.classifier import PieceClassifier  # needs PyTorch: only when used
        return PieceClassifier()

    def read(self, image: np.ndarray, standing: bool | None = None) -> BoardReading | None:
        """image: BGR. standing: real pieces? None = let the finder decide.
        Returns None when there is no board."""
        found = self.finder.find(image)
        if found.corners is None or found.sure < SURE_ENOUGH:
            return None
        standing = found.standing if standing is None else standing
        board = flatten(image, found.corners, config.WARP_SIZE)
        if standing:
            grid, warnings = self.standing_reader.predict_grid(slice_board(board)), [OLD_READER]
        else:
            reading = self.flat_reader.read(
                flatten(image, found.corners, config.SCREENSHOT_INPUT_SIZE))
            grid, warnings = reading.grid, [DOUBT_MESSAGE] if reading.doubtful else []
        return BoardReading(found.corners, board, grid, standing, warnings)
