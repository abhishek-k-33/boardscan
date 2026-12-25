"""Work out the labels of the Fenit photos. They are only used for testing.

"Annotated Image Dataset for Fenit" (Harjanto, Oei, Susanto, Binus University,
https://data.mendeley.com/datasets/wpp9xnbcp6/1, CC BY 4.0) shows other chess sets than the
training photos. Download it in a browser as data/fenit/fenit.zip, then run

    python scripts/prepare_fenit.py

Each label file marks the board's corners and a box around every piece. Where the file name
holds the position as well, both must agree. Photos with unclear labels are left out, and
counted: the choice depends only on the labels, never on what our reader answers.
"checked" photos are those confirmed by the file name. For the others we also don't know
which corner is a8.
"""
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.finder.geometry import clockwise, move, unit_board
from src.squares.labels import fen_to_grid, grid_to_placement

NAMES = ".KPpkQBNRbrnq"  # their class numbers; 0 is the board
FOOT = 0.2  # a piece touches the board a bit above the lower edge of its box (share of its width)


def turned(grid: list[list[str]], k: int) -> list[list[str]]:
    return [list(row) for row in np.rot90(np.array(grid, dtype=object), k)]


def read_labels(text: str) -> tuple[np.ndarray, list[list[str]]]:
    """-> corners as shares of the picture's width and height, grid seen as in the photo"""
    rows = [[float(v) for v in line.split()] for line in text.splitlines() if line.strip()]
    boards = [r for r in rows if r[0] == 0]
    if len(boards) != 1:
        raise ValueError("not exactly one board marked")
    marks = np.float32(boards[0][5:17]).reshape(4, 3)
    if (marks[:, 2] == 0).any():
        raise ValueError("a corner is not marked")
    corners = clockwise(marks[:, :2])
    if not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 0.01:
        raise ValueError("the corners make no board")
    matrix = cv2.getPerspectiveTransform(corners, unit_board())
    grid = [["empty"] * 8 for _ in range(8)]
    for number, x, y, w, h, *_ in (r for r in rows if r[0] != 0):
        col, row = np.floor(move([[x, y + h / 2 - FOOT * w]], matrix)[0]).astype(int)
        if not (0 <= row < 8 and 0 <= col < 8):
            raise ValueError("a piece box next to the board")
        if grid[row][col] != "empty":
            raise ValueError("two pieces on one square")
        grid[row][col] = NAMES[int(number)]
    cells = Counter(c for row in grid for c in row)
    if cells["K"] != 1 or cells["k"] != 1:
        raise ValueError("not one king each")
    return corners, grid


def main() -> int:
    kept, out, agree = [], Counter(), Counter()
    with zipfile.ZipFile(config.FENIT_DIR / "fenit.zip") as z:
        labels = {Path(n).stem: n for n in z.namelist() if "/labels/" in n and n.endswith(".txt")}
        for name in sorted(n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg"))):
            stem, checked = Path(name).stem, False
            try:
                corners, grid = read_labels(z.read(labels[stem]).decode())
            except (KeyError, ValueError) as e:
                out[str(e)] += 1
                continue
            if re.fullmatch(r"(?:[1-8pnbrqkPNBRQK]+_){7}[1-8pnbrqkPNBRQK]+(?: [wb])?", stem):
                try:
                    named = fen_to_grid(stem.split(" ")[0].replace("_", "/"))
                except ValueError:  # a typing mistake in the file name
                    named = None
                fits = [k for k in range(4) if turned(grid, k) == named]
                agree[bool(fits)] += 1
                if not fits:
                    out["file name and boxes disagree"] += 1
                    continue
                # start at a8, like the file name
                grid, corners, checked = named, np.roll(corners, -fits[0], axis=0), True
            kept.append({"name": name, "corners": corners.tolist(), "checked": checked,
                         "placement": grid_to_placement(grid)})
    (config.FENIT_DIR / "list.json").write_text(json.dumps(kept))
    print(f"{len(kept)} photos kept; left out: {dict(out)}")
    print(f"file names that hold the position: {agree[True]} agree with the boxes, {agree[False]} don't")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
