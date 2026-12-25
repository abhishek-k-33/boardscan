"""Score the screenshot reader on boards it has never seen.

    python scripts/score_screenshots.py            # needs scripts/get_piece_art.py first
    python scripts/score_screenshots.py --repo-only

1. data/raw: 75 boards drawn by somebody else's program.
2. Boards drawn here in the ten TEST styles, which are never used in training. Half are
   seen from Black's side. Colours, crops and highlights come from the same generator
   as the training boards, so this measures unknown pieces, not real websites.

"Pieces" counts only squares that hold a piece; "boards" needs all 64 squares right.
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
from src.screenshots.draw import draw_board, game_position, load_art
from src.screenshots.reader import ScreenshotReader
from src.screenshots.styles import TEST
from src.squares.labels import fen_to_grid

TEST_SEED = 2  # training boards use 1 and tuning boards use 0


def repo_boards() -> list[tuple[np.ndarray, list[list[str]]]]:
    return [(cv2.imread(str(p)), fen_to_grid(p.with_suffix(".fen").read_text()))
            for p in sorted(config.DATA_RAW_DIR.glob("*.jpg"))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-only", action="store_true", help="skip the drawn test styles")
    ap.add_argument("--boards", type=int, default=100, help="boards per test style")
    args = ap.parse_args()
    reader = ScreenshotReader()
    mistakes: Counter = Counter()

    def tally(boards) -> Tally:
        result = Tally()
        for image, truth in boards:
            grid = reader.read(image).grid
            result.add(grid, truth)
            mistakes.update((w, g) for wr, gr in zip(truth, grid) for w, g in zip(wr, gr) if w != g)
        return result

    print(f"{'':<28}{'squares':>9}{'pieces':>9}{'boards':>9}")
    print(tally(repo_boards()).row("repo boards"))
    if not args.repo_only:
        art = load_art(TEST)

        def drawn(number: int, style: str):
            for i in range(args.boards):
                rng = np.random.default_rng((TEST_SEED, number, i))
                grid = game_position(rng)
                if i % 2:
                    grid = grid[::-1, ::-1]
                yield (draw_board(grid, art[style], rng),
                       [[config.CLASS_LABELS[k] for k in row] for row in grid])
        mistakes.clear()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda job: tally(drawn(*job)), enumerate(TEST)))
        total = Tally()
        for style, result in zip(TEST, results):
            print(result.row(f"  {style}"))
            total.merge(result)
        print(total.row("all unseen styles"))
        print("most common mistakes:", ", ".join(
            f"{w} read as {g} ({n}x)" for (w, g), n in mistakes.most_common(6)) or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
