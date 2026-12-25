"""Make smaller copies of the ChessReD2k photos (3072 -> 1536 pixels) and list their corners
and pieces.

Put chessred2k.zip and annotations.json from
https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f into data/chessred/
first (4.7 GB, CC BY-NC-SA 4.0). Reads straight from the zip. Safe to stop and run again.

    python scripts/shrink_photos.py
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
from src.squares.labels import grid_to_placement

LONGEST = 1536


def main() -> int:
    cv2.setNumThreads(1)
    folder = config.CHESSRED_DIR
    data = json.loads((folder / "annotations.json").read_text())
    images = {i["id"]: i for i in data["images"]}
    corners = {c["image_id"]: c["corners"] for c in data["annotations"]["corners"]}
    letters = {c["id"]: c["name"] for c in data["categories"]}
    grids = {i: [["empty"] * 8 for _ in range(8)] for i in corners}
    for piece in data["annotations"]["pieces"]:
        if piece["image_id"] in grids and letters[piece["category_id"]] != "empty":
            colour, kind = letters[piece["category_id"]].split("-")
            letter = {"knight": "n"}.get(kind, kind[0])
            file, rank = piece["chessboard_position"]
            grids[piece["image_id"]][8 - int(rank)][ord(file) - ord("a")] = (
                letter.upper() if colour == "white" else letter)
    small = folder / "small"
    small.mkdir(exist_ok=True)
    jobs = [(split, i) for split, part in data["splits"]["chessred2k"].items() for i in part["image_ids"]]
    archive = zipfile.ZipFile(folder / "chessred2k.zip")
    names = {Path(n).name: n for n in archive.namelist() if n.endswith(".jpg")}

    def shrink(job: tuple[str, int]) -> dict:
        split, number = job
        info = images[number]
        target = small / f"{number}.jpg"
        scale = LONGEST / max(info["width"], info["height"])
        if not target.exists():
            with zipfile.ZipFile(folder / "chessred2k.zip") as own:  # one per thread is safe
                raw = np.frombuffer(own.read(names[info["file_name"]]), np.uint8)
            photo = cv2.imdecode(raw, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if photo.shape[:2] != (info["height"], info["width"]):
                raise ValueError(f"{info['file_name']}: size {photo.shape[:2]} is not as listed")
            photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            part = target.with_suffix(".part.jpg")
            cv2.imwrite(str(part), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
            part.replace(target)
        return {"id": number, "split": split, "game": info["game_id"], "camera": info["camera"],
                "placement": grid_to_placement(grids[number]),
                "corners": {name: [v * scale for v in spot] for name, spot in corners[number].items()}}

    with ThreadPoolExecutor(3) as pool:
        listed = list(pool.map(shrink, jobs))
    (folder / "small.json").write_text(json.dumps(listed))
    print(f"{len(listed)} photos in {small}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
