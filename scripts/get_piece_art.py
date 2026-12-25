"""Download the piece styles and save them as data/pieces/<style>.npy
(12 pictures of 128x128 BGRA each). Needs git and requirements-train.txt.

    python scripts/get_piece_art.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import resvg_py

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.screenshots.draw import ART_SIZE, PIECES
from src.screenshots.styles import EXTRA_TRAIN, LILA, MONGE, MTC, PYCHESS, TEST, TRAIN, TUNE


def picture(folder: Path, piece: str) -> np.ndarray:
    name = ("w" if piece.isupper() else "b") + piece.upper()
    svg = next((f for f in folder.glob("*.svg") if f.stem.lower() == name.lower()), None)
    if svg:
        # dpi matters: some files give their size in mm, which fails at the default of 0
        png = resvg_py.svg_to_bytes(svg_path=str(svg),
                                    width=ART_SIZE, height=ART_SIZE, dpi=96)
        image = cv2.imdecode(np.frombuffer(bytes(png), np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        image = cv2.imread(str(folder / f"{name}.webp"), cv2.IMREAD_UNCHANGED)
    image = cv2.resize(image, (ART_SIZE, ART_SIZE), interpolation=cv2.INTER_AREA)
    if image.shape[2] != 4 or not image[..., 3].any():
        raise ValueError(f"{folder.name}/{name}: no visible picture")
    return image


def download(repo: tuple[str, str], folder: str, into: str) -> Path:
    """Fetch one folder of one commit."""
    url, commit = repo
    for args in (["init", "-q"], ["remote", "add", "origin", url], ["sparse-checkout", "set", folder],
                 ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit],
                 ["checkout", "-q", "FETCH_HEAD"]):
        subprocess.run(["git", "-C", into, *args], check=True)
    return Path(into) / folder


def main() -> int:
    config.PIECE_ART_DIR.mkdir(parents=True, exist_ok=True)
    lichess = [s for s in TRAIN + TUNE + TEST if s not in EXTRA_TRAIN]
    sources = ((LILA, "public/piece", lichess), (MTC, "svg", ["mindthecheck", "mindthecheck-staunton"]),
               (MONGE, "fancy", ["eyes"]), (PYCHESS, "pieces", ["metaltops"]))
    for repo, folder, styles in sources:
        with tempfile.TemporaryDirectory() as tmp:
            root = download(repo, folder, tmp)
            for style in styles:
                np.save(config.PIECE_ART_DIR / f"{style}.npy",
                        np.stack([picture(root / style, p) for p in PIECES]))
            print(f"{len(styles)} styles from {repo[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
