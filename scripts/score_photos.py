"""Score the reader for real pieces.

    python scripts/score_photos.py --set val      # may be looked at while tuning
    python scripts/score_photos.py --set test     # ChessReD test games: same chess set as in training
    python scripts/score_photos.py --set fenit    # other chess sets, see scripts/prepare_fenit.py

"Exact corners" shows the piece reader alone. "Whole app" also finds the board itself; a
board that isn't found counts as 64 wrong squares. Which side is White's is scored on its
own line, because a wrong guess there is fixed with one click. A board that is read from its
side (a quarter turn) counts as 64 wrong squares.
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from scripts.score import Tally
from src.finder.geometry import OK_PHOTO, corner_error
from src.notation.fen import maybe_flip
from src.photos.data import fenit_list, load_fenit, load_photo, photo_list, true_grid
from src.read import PictureReader


def starts_at(corners: np.ndarray, true_corners: np.ndarray) -> int:
    """At which true corner does the reader's grid start? 0 = a8, 2 = h1: a player's side.
    1 and 3: read from the side of the board, which gives a useless FEN."""
    return int(np.linalg.norm(true_corners - corners[0], axis=1).argmin())


def seen_from(turn: int, grid: np.ndarray) -> list[list[str]]:
    return [[config.CLASS_LABELS[k] for k in row] for row in np.rot90(grid, turn)]


def report(name: str, photos: list[dict], load, reader: PictureReader, know_a8: bool) -> None:
    def score(info: dict):
        (image, corners), grid = load(info), true_grid(info)
        return corners, grid, reader.standing_reader.read(image, corners), reader.read(image)

    exact, whole, empty = Tally(), Tally(), Tally()
    mistakes: Counter = Counter()
    found = standing = upright = doubts = fixed = silent = 0
    sideways = [0, 0]
    marks: list[int] = []
    with ThreadPoolExecutor(2) as pool:
        for corners, grid, alone, app in pool.map(score, photos):
            for k, (tally, reading) in enumerate(((exact, alone), (whole, app))):
                turn = starts_at(reading.corners, corners) if reading else 0
                truth = seen_from(turn, grid)
                wrong_side = know_a8 and turn % 2 == 1
                sideways[k] += wrong_side
                tally.add(reading.grid if reading and not wrong_side else None, truth)
                if k == 0:
                    empty.add([["empty"] * 8 for _ in range(8)], truth)
                    mistakes.update((w, g) for a, b in zip(truth, alone.grid) for w, g in zip(a, b) if w != g)
            if app is None:
                continue
            found += corner_error(app.corners, corners) <= OK_PHOTO
            standing += app.standing
            doubts += bool(app.warnings)
            turn = starts_at(app.corners, corners)  # the app turns the board when it guesses "White above"
            wrong = np.array(app.grid) != np.array(seen_from(turn, grid))
            fixed += not (wrong & ~app.check).any() and not (know_a8 and turn % 2)
            silent += wrong.any() and not app.check.any()
            marks.append(app.check.sum())
            upright += turn == (2 if maybe_flip(app.grid)[1] else 0)
    n = len(photos)
    print(f"{f'{name}, {n} photos':<28}{'squares':>9}{'pieces':>9}{'boards':>9}")
    print(empty.row("always answer 'empty'"))
    print(exact.row("reader, exact corners"))
    print(whole.row("whole app"))
    print(f"board found with usable corners: {found}/{n}; seen as real pieces: {standing}/{n}; "
          f"app warns: {doubts}/{n}")
    print(f"squares marked to check: {np.mean(marks or [0]):.1f} per board; whole boards right when a "
          f"person corrects only those: {fixed}/{n}; boards with a mistake but no mark: {silent}"
          + (f" ({n - len(marks)} boards not found)" if len(marks) < n else ""))
    if know_a8:
        print(f"read from the wrong side of the board (counted as all wrong): {sideways[0]} with exact "
              f"corners, {sideways[1]} whole app; White's side guessed right: {upright}/{n}")
    print("most common mistakes:", ", ".join(
        f"{w} read as {g} ({k}x)" for (w, g), k in mistakes.most_common(8)) or "none", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["val", "test", "fenit"], default="val")
    ap.add_argument("--every", type=int, default=1, help="use only every n-th photo")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    reader = PictureReader()
    reader.standing_reader  # load it before the threads start
    if args.set == "fenit":
        photos = fenit_list()[::args.every]
        report("fenit, labels checked twice", [p for p in photos if p["checked"]], load_fenit, reader, True)
        report("fenit, labels unchecked", [p for p in photos if not p["checked"]], load_fenit, reader, False)
    else:
        report(args.set, photo_list(args.set)[::args.every], load_photo, reader, True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
