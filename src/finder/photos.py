"""The shrunken ChessReD photos made by scripts/shrink_photos.py."""
import json

import cv2
import numpy as np

import config

NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")


def photo_list(split: str) -> list[dict]:
    """split: train, val or test, as chosen by the makers of ChessReD (by game)."""
    listed = json.loads((config.CHESSRED_DIR / "small.json").read_text())
    return [p for p in listed if p["split"] == split]


def load_photo(info: dict, half: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """-> (BGR photo, the board's corners)"""
    flag = cv2.IMREAD_REDUCED_COLOR_2 if half else cv2.IMREAD_COLOR
    photo = cv2.imread(str(config.CHESSRED_DIR / "small" / f"{info['id']}.jpg"),
                       flag | cv2.IMREAD_IGNORE_ORIENTATION)
    return photo, np.float32([info["corners"][n] for n in NAMES]) / (2 if half else 1)
