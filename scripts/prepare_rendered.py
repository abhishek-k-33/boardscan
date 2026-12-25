"""Unpack the computer-made 3D chess pictures and work out their labels.

Put val.zip and test.zip of "Dataset of Rendered Chess Game State Images" (Georg
Woelflein and Ognjen Arandjelovic, https://osf.io/xf3ka/, CC BY 4.0) into data/rendered/
first (745 MB). They show another chess set than ChessReD. We use them only for training.

    python scripts/prepare_rendered.py
"""
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.finder.geometry import clockwise, move, unit_board
from src.photos.data import NAMES


def name_corners(corners: list, pieces: list[dict]) -> np.ndarray:
    """The list doesn't say which corner is a8. Try all four turns: in the right one every
    piece stands on its own square. -> corners of a8, h8, h1, a1"""
    corners = clockwise(corners)
    feet = np.float32([[x + w / 2, y + h - 0.2 * w] for x, y, w, h in (p["box"] for p in pieces)])
    squares = np.float32([[ord(p["square"][0]) - 97 + 0.5, 8.5 - int(p["square"][1])] for p in pieces])
    misses = []
    for turn in range(4):
        matrix = cv2.getPerspectiveTransform(np.roll(corners, turn, axis=0), unit_board())
        misses.append(float(np.median(np.linalg.norm(move(feet, matrix) - squares, axis=1))))
    best = int(np.argmin(misses))
    if misses[best] > 0.6:
        raise ValueError(f"no turn fits the pieces: {misses}")
    return np.roll(corners, best, axis=0)


def main() -> int:
    cv2.setNumThreads(1)
    small = config.RENDERED_DIR / "small"
    small.mkdir(parents=True, exist_ok=True)
    jobs = []
    for archive in ("val.zip", "test.zip"):
        with zipfile.ZipFile(config.RENDERED_DIR / archive) as z:
            jobs += [(archive, n) for n in sorted(z.namelist()) if n.endswith(".json")]

    def unpack(job: tuple[str, str]) -> dict:
        archive, name = job
        with zipfile.ZipFile(config.RENDERED_DIR / archive) as z:
            info, raw = json.loads(z.read(name)), z.read(name.replace(".json", ".png"))
        number = Path(name).stem
        target = small / f"{number}.jpg"
        if not target.exists():
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        corners = name_corners(info["corners"], info["pieces"])
        return {"id": number, "placement": info["fen"].split()[0],
                "corners": {n: c.tolist() for n, c in zip(NAMES, corners)}}

    with ThreadPoolExecutor(2) as pool:
        listed = list(pool.map(unpack, jobs))
    (config.RENDERED_DIR / "small.json").write_text(json.dumps(listed))
    print(f"{len(listed)} pictures in {small}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
