"""Choose the positions for scripts/draw_3d_boards.py: half from random games, half random.

    python scripts/draw_positions.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.notation.fen import grid_to_placement
from src.screenshots.draw import game_position, random_position


def main() -> int:
    rng, placements = np.random.default_rng(3), []
    for _ in range(6000):
        grid = game_position(rng) if rng.random() < 0.5 else random_position(rng)
        names = [[config.CLASS_LABELS[k] for k in row] for row in grid]
        placements.append(grid_to_placement(names))
    out = config.DRAWN3D_DIR / "positions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(placements))
    print(f"{len(placements)} positions in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
