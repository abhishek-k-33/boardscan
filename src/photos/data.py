"""The photo sets, as prepared by scripts/shrink_photos.py and scripts/prepare_rendered.py."""
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

import config
from src.squares.labels import fen_to_grid

NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")


def photo_list(split: str) -> list[dict]:
    """split: train, val or test of ChessReD2k, as chosen by its makers (by game)."""
    listed = json.loads((config.CHESSRED_DIR / "small.json").read_text())
    return [p | {"path": str(config.CHESSRED_DIR / "small" / f"{p['id']}.jpg")}
            for p in listed if p["split"] == split]


RENDERED_KEPT_OUT = 88  # the board finder isn't trained on this many of the first ones


def rendered_list() -> list[dict]:
    """3D computer pictures of another chess set."""
    listed = json.loads((config.RENDERED_DIR / "small.json").read_text())
    return [p | {"path": str(config.RENDERED_DIR / "small" / f"{p['id']}.jpg")} for p in listed]


DRAWN_KEPT_OUT = 100  # the first ones, to check on made-up pictures not trained on (the same kinds of pieces)


def drawn_for_training() -> list[dict]:
    if not (found := drawn_list()[DRAWN_KEPT_OUT:]):
        raise FileNotFoundError("no made-up chess sets to train on: run scripts/draw_3d_boards.py first")
    return found


def drawn_list() -> list[dict]:
    """Made-up chess sets, drawn by scripts/draw_3d_boards.py. Numbers below 100 are not used:
    they come from a first version whose boards had no dark squares."""
    found = sorted((config.DRAWN3D_DIR / "labels").glob("*.json"))
    return [json.loads(f.read_text()) | {"path": str(config.DRAWN3D_DIR / "small" / f"{f.stem}.jpg")}
            for f in found if int(f.stem) >= 100]


def fenit_list() -> list[dict]:
    """Photos of other chess sets. Only for testing."""
    return json.loads((config.FENIT_DIR / "list.json").read_text())


def load_fenit(info: dict) -> tuple[np.ndarray, np.ndarray]:
    """-> (BGR photo, corners in the order that belongs to true_grid)"""
    with zipfile.ZipFile(config.FENIT_DIR / "fenit.zip") as z:
        raw = np.frombuffer(z.read(info["name"]), np.uint8)
    photo = cv2.imdecode(raw, cv2.IMREAD_REDUCED_COLOR_2)  # turned upright, as a viewer would
    return photo, np.float32(info["corners"]) * photo.shape[1::-1]


def load_photo(info: dict, half: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """-> (BGR photo, the corners of a8, h8, h1, a1)"""
    flag = cv2.IMREAD_REDUCED_COLOR_2 if half else cv2.IMREAD_COLOR
    photo = cv2.imread(info["path"], flag | cv2.IMREAD_IGNORE_ORIENTATION)
    if photo is None:
        raise FileNotFoundError(info["path"])
    return photo, np.float32([info["corners"][n] for n in NAMES]) / (2 if half else 1)


def true_grid(info: dict) -> np.ndarray:
    """8x8 class numbers, row 0 = rank 8, column 0 = file a"""
    return np.array([[config.CLASS_LABELS.index(c) for c in row] for row in fen_to_grid(info["placement"])])
