"""Score the board finder.

    python scripts/score_finder.py             # needs the piece art and the ChessReD photos
    python scripts/score_finder.py --val       # validation photos + TUNE styles instead
    python scripts/score_finder.py --only real --old   # one row, next to the old edge finder

A result is usable when the worst corner is at most 0.10 squares off for flat boards
(screens, print) and 0.25 squares for real photos. As in the app, a finder that isn't
sure enough counts as "nothing found".

- Test photos: the ChessReD2k test split, three games that are never trained on. They
  show the same board, pieces and table as the training photos.
- Test pages: TEST piece styles on pages from the same drawing program as the training
  pages. The finder has never seen these styles (the screenshot reader was tested on them).
- Only the place of the board is scored, not which side is White's.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.detection.pipeline import detect_and_rectify_array
from src.finder.finder import BoardFinder
from src.finder.geometry import OK_PHOTO, OK_SCREEN, corner_error
from src.finder.page import draw_page, photograph
from src.finder.photos import load_photo, photo_list
from src.read import SURE_ENOUGH
from src.screenshots.draw import game_position, load_art
from src.screenshots.styles import TEST, TUNE

NOT_FOUND = 99.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", action="store_true", help="use the sets that may be looked at while tuning")
    ap.add_argument("--only", choices=["screenshots", "tilted", "real", "none"], help="score one row")
    ap.add_argument("--old", action="store_true", help="also score the old edge finder (slow)")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    styles, seed, split = (TUNE, 0, "val") if args.val else (TEST, 2, "test")
    finder, art = BoardFinder(), load_art(styles)

    # Pictures are made one by one inside the threads, so memory stays free.
    def page(i: int, tilted: bool):
        rng = np.random.default_rng((seed, int(tilted), i))
        image, corners = draw_page(game_position(rng), art[styles[i % len(styles)]], rng)
        return photograph(image, corners, rng) if tilted else (image, corners)

    def page_without_board(i: int):
        image, corners = page(i, tilted=i % 3 == 0)
        image = image.copy()
        cover = np.int32((corners - corners.mean(0)) * 1.05 + corners.mean(0))
        cv2.fillConvexPoly(image, cover, np.random.default_rng(i).integers(0, 256, 3).tolist())
        return image, None

    sets = {"screenshots": ("screenshots", range(300), lambda i: page(i, False), OK_SCREEN, False),
            "tilted": ("photos of a screen", range(100), lambda i: page(i, True), OK_SCREEN, False),
            "real": ("photos of a real board", photo_list(split), load_photo, OK_PHOTO, True)}
    if args.only != "none":
        print(f"{'':<25}{'usable':>12}{'typical error':>16}{'kind right':>12}"
              + (f"{'old finder':>12}" if args.old else ""))
    with ThreadPoolExecutor(3) as pool:
        for key, (name, items, load, limit, standing) in sets.items():
            if args.only not in (None, key):
                continue

            def score(item):
                image, truth = load(item)
                found = finder.find(image)
                seen = found.corners is not None and found.sure >= SURE_ENOUGH
                old = detect_and_rectify_array(image) if args.old else None
                return (corner_error(found.corners, truth) if seen else NOT_FOUND,
                        seen and found.standing == standing,
                        corner_error(old.corners, truth) if old and old.ok else NOT_FOUND)
            errors, kinds, old = map(np.array, zip(*pool.map(score, items)))
            n = len(errors)
            print(f"{name:<25}{f'{(errors <= limit).sum()}/{n}':>12}{f'{np.median(errors):.3f} squares':>16}"
                  f"{f'{kinds.sum()}/{n}':>12}"
                  + (f"{f'{(old <= limit).sum()}/{n}':>12}" if args.old else ""), flush=True)
        if args.only in (None, "none"):
            def fooled(i: int) -> bool:
                found = finder.find(page_without_board(i)[0])
                return found.corners is not None and found.sure >= SURE_ENOUGH
            print(f"pages whose board was painted over, still 'found' a board: "
                  f"{sum(pool.map(fooled, range(120)))}/120 (some show a tiny extra board)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
