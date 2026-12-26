"""Score the finder and the reader on photos of chess sets that are not in the training data.

    python scripts/score_other_sets.py --get      # once: download the photos (about 111)
    python scripts/score_other_sets.py

The photos are listed in scripts/other_sets.json, with author and licence. They were looked
at while improving the program, so this is a check, not a hidden test. Never train on them.
"""
import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.finder.geometry import OK_PHOTO, corner_error
from src.photos.reader import PhotoReader
from src.read import PictureReader
from src.squares.labels import fen_to_grid

LIST = Path(__file__).with_name("other_sets.json")
FOLDERS = {"commons": config.BASE_DIR / "data" / "commons",
           "above": config.BASE_DIR / "data" / "othersets" / "above"}
ABOVE_URL = "https://raw.githubusercontent.com/samryan18/chess-dataset/master/"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def get(photos: dict[str, list[dict]]) -> None:
    for kind, folder in FOLDERS.items():
        folder.mkdir(parents=True, exist_ok=True)
        for info in photos[kind]:
            if (folder / info["file"]).exists():
                continue
            url = info["picture"] if kind == "commons" else ABOVE_URL + urllib.parse.quote(info["path"])
            ask = urllib.request.Request(url, headers={"User-Agent": "boardscan-check/1.0"})
            raw = urllib.request.urlopen(ask, timeout=60).read()
            if kind == "above":  # huge photos: the corners are marked on a smaller copy
                photo = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
                zoom = 1536 / max(photo.shape)
                photo = cv2.resize(photo, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)
                raw = cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            (folder / info["file"]).write_bytes(raw)
            time.sleep(1)  # be gentle with the servers


def pieces_right(grid: list[list[str]], corners: np.ndarray, truth: np.ndarray,
                 true_corners: np.ndarray) -> tuple[int, bool]:
    """The grid may start at any corner: turn it to where the truth starts."""
    turn = int(np.linalg.norm(true_corners - corners[0], axis=1).argmin())
    same = np.rot90(np.array(grid), -turn) == truth
    return int(same[truth != "empty"].sum()), bool(same.all())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--get", action="store_true", help="download the photos first")
    ap.add_argument("--only", choices=list(FOLDERS))
    args = ap.parse_args()
    photos = json.loads(LIST.read_text(encoding="utf-8"))
    if args.get:
        get(photos)
    cv2.setNumThreads(1)
    app, alone = PictureReader(), PhotoReader()

    def score(job: tuple[str, dict]):
        kind, info = job
        image = cv2.imread(str(FOLDERS[kind] / info["file"]))
        if image is None:
            raise FileNotFoundError(f"{info['file']}: run this script with --get first")
        corners = np.float32(info["corners"])
        reading = app.read(image)
        found = reading is not None and corner_error(reading.corners, corners) <= OK_PHOTO
        result = [found, reading is not None and reading.standing]
        fen = info.get("placement") or (START if info["start"] else None)
        if fen is None:  # a position we didn't write down: only the finder is checked
            return result, None
        truth = np.array(fen_to_grid(fen))
        exact = alone.read(image, corners)
        whole = pieces_right(reading.grid, reading.corners, truth, corners) if found else (0, False)
        return result, (int((truth != "empty").sum()), *pieces_right(exact.grid, exact.corners, truth, corners),
                        *whole)

    for kind in [args.only] if args.only else FOLDERS:
        with ThreadPoolExecutor(2) as pool:
            finds, reads = zip(*pool.map(score, [(kind, info) for info in photos[kind]]))
        found, real = np.array(finds).sum(0)
        read = np.array([r for r in reads if r])
        pieces, right, boards, app_right, app_boards = read.sum(0)
        print(f"{kind}: {len(finds)} photos, board found {found}, seen as real pieces {real}\n"
              f"  {len(read)} with a known position, exact corners: {right / pieces:.1%} of the pieces, "
              f"{boards} whole boards; whole app: {app_right / pieces:.1%}, {app_boards} boards", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
