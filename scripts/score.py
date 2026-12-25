"""Honest scores for board finding and piece reading on data/raw (75 computer-drawn boards).

    python scripts/score.py

Most squares on a chessboard are empty, so "squares right" looks good even for a
program that sees nothing. Read "pieces right" (only squares that hold a piece)
and "whole boards right" (all 64 squares correct) instead.

Each set is scored twice: with the detector's own corners, and with the exact
corners, which shows how much of the error comes from the piece reader alone.
The table is scored before the board's direction is decided. The last line scores
that step alone, on positions reached by random legal moves (data/raw holds random
placements, which have no right direction to guess).

Note: the current model was trained on some of these boards, so its scores here
are, if anything, too kind.
"""
import argparse
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.detection.pipeline import detect_and_rectify_array
from src.detection.rectify import order_corners
from src.notation.fen import maybe_flip, rotate_180
from src.screenshots.draw import game_position
from src.squares.labels import fen_to_grid
from src.squares.slicer import slice_board

CORNER_OK_PX = 10
DIRECTION_BOARDS = 300  # each is tried from White's side and from Black's
PHOTO_W, PHOTO_H = 1000, 900


@dataclass
class Tally:
    boards: int = 0
    squares_ok: int = 0
    pieces: int = 0
    pieces_ok: int = 0
    boards_ok: int = 0

    def add(self, predicted: list[list[str]] | None, truth: list[list[str]]) -> None:
        """predicted=None means no board was found: every square counts as wrong."""
        want = [c for row in truth for c in row]
        got = [c for row in predicted for c in row] if predicted else [None] * 64
        hits = [g == w for g, w in zip(got, want)]
        self.boards += 1
        self.squares_ok += sum(hits)
        self.pieces += sum(w != "empty" for w in want)
        self.pieces_ok += sum(h for h, w in zip(hits, want) if w != "empty")
        self.boards_ok += all(hits)

    def merge(self, other: "Tally") -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))

    def row(self, name: str) -> str:
        return (f"{name:<28}{self.squares_ok / (64 * self.boards):>9.1%}"
                f"{self.pieces_ok / max(1, self.pieces):>9.1%}"
                f"{f'{self.boards_ok}/{self.boards}':>9}")


def square_corners(size: int) -> np.ndarray:
    return np.float32([[0, 0], [size, 0], [size, size], [0, size]])


def tilt(board: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Put a flat board on a noisy table seen at an angle -> (photo, true corners)."""
    rng = np.random.default_rng(seed)
    inset = rng.uniform(60, 170)
    corners = np.float32(
        np.array([[150 + inset, 170], [850 - inset, 170], [880, 780], [120, 780]])
        + rng.uniform(-30, 30, (4, 2)))
    table = cv2.GaussianBlur(rng.normal(120, 18, (PHOTO_H, PHOTO_W, 3)), (0, 0), 3)
    table = table.clip(0, 255).astype(np.uint8)
    matrix = cv2.getPerspectiveTransform(square_corners(board.shape[0]), corners)
    mask = cv2.warpPerspective(np.full(board.shape[:2], 255, np.uint8), matrix, (PHOTO_W, PHOTO_H))
    warped = cv2.warpPerspective(board, matrix, (PHOTO_W, PHOTO_H))
    return np.where(mask[..., None] > 127, warped, table), corners


def flatten(photo: np.ndarray, corners: np.ndarray) -> np.ndarray:
    size = config.WARP_SIZE
    matrix = cv2.getPerspectiveTransform(corners, square_corners(size))
    return cv2.warpPerspective(photo, matrix, (size, size))


SETS = ["always answer 'empty'", "flat, exact corners", "flat, own corners",
        "tilted, exact corners", "tilted, own corners"]


def score_boards(job: tuple[list[tuple[int, Path]], int]) -> tuple[dict[str, Tally], list[float]]:
    """Score some of the boards. Runs in its own process."""
    import torch

    from src.squares.classifier import PieceClassifier
    boards, threads = job
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    clf = PieceClassifier()
    tallies = {name: Tally() for name in SETS}
    corner_errors = []
    for seed, path in boards:
        truth = fen_to_grid(path.with_suffix(".fen").read_text())
        image = cv2.imread(str(path))
        board = cv2.resize(image, (config.WARP_SIZE, config.WARP_SIZE))
        photo, corners = tilt(board, seed)
        flat, tilted = detect_and_rectify_array(image), detect_and_rectify_array(photo)
        corner_errors.append(
            float(np.linalg.norm(order_corners(tilted.corners) - corners, axis=1).max())
            if tilted.ok else float("inf"))
        warps = [board, flat.warped if flat.ok else None,
                 flatten(photo, corners), tilted.warped if tilted.ok else None]
        tallies[SETS[0]].add([["empty"] * 8 for _ in range(8)], truth)
        for name, warp in zip(SETS[1:], warps):
            tallies[name].add(None if warp is None else clf.predict_grid(slice_board(warp)), truth)
    return tallies, corner_errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Score the pipeline on data/raw")
    ap.add_argument("--jobs", type=int, default=3, help="processes (about 0.4 GB of RAM each)")
    args = ap.parse_args()
    images = list(enumerate(sorted(config.DATA_RAW_DIR.glob("*.jpg"))))
    if not images:
        print(f"no boards in {config.DATA_RAW_DIR}", file=sys.stderr)
        return 1
    jobs = max(1, min(args.jobs, len(images)))
    threads = max(1, min(2, (os.cpu_count() or 1) // jobs))
    # "spawn" starts clean processes; forking after OpenCV/torch load can hang.
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = list(pool.map(score_boards, [(images[j::jobs], threads) for j in range(jobs)]))

    print(f"{'':<28}{'squares':>9}{'pieces':>9}{'boards':>9}")
    for name in SETS:
        total = Tally()
        for tallies, _ in parts:
            total.merge(tallies[name])
        print(total.row(name))
    errors = [e for _, part in parts for e in part]
    good = sum(e <= CORNER_OK_PX for e in errors)
    print(f"\ntilted boards with all corners within {CORNER_OK_PX}px: {good}/{len(errors)}")
    right = 0
    for i in range(DIRECTION_BOARDS):
        numbers = game_position(np.random.default_rng((9, i)))
        truth = [[config.CLASS_LABELS[k] for k in row] for row in numbers]
        right += maybe_flip(truth)[0] == truth
        right += maybe_flip(rotate_180(truth))[0] == truth
    print(f"board direction right, given perfect piece reading: {right}/{2 * DIRECTION_BOARDS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
