"""BoardScan CLI — fully headless entry point (no GUI required).

Usage:
    python main.py --input data/raw/001.jpg --output debug/warped.png --debug
    python main.py --synthetic --output debug/synth_warped.png --debug
    python main.py --input data/raw/001.jpg --classify [--side-to-move b]   # any picture -> FEN

Without --classify only the old edge-and-line detector runs, and --debug shows its steps.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config
from src.detection.pipeline import detect_and_rectify_array
from scripts.synthetic_board import make_board, warped_photo


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BoardScan: photo -> rectified 800x800 board")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=str, help="path to board photo")
    src.add_argument("--synthetic", action="store_true", help="use a generated test board")
    p.add_argument("--output", type=str, default="debug/warped.png", help="where to save warped board")
    p.add_argument("--debug", action="store_true", help="dump every stage image to debug/")
    p.add_argument("--seed", type=int, default=0, help="synthetic board seed")
    p.add_argument("--classify", action="store_true",
                   help="find the board, read the pieces, print FEN and evaluation")
    p.add_argument("--screenshot", action="store_true",
                   help="like --classify, but always treat the pieces as flat (screen or print)")
    p.add_argument("--side-to-move", type=str, default="w", choices=["w", "b"])
    return p.parse_args()


def report(grid: list[list[str]], side_to_move: str) -> int:
    """Print the FEN and the engine's view of an 8x8 grid."""
    from src.notation.engine import analyze
    from src.notation.fen import grid_to_fen
    fr = grid_to_fen(grid, side_to_move=side_to_move)
    if not fr.ok:
        print(f"FEN FAILED: {fr.error}", file=sys.stderr)
        return 4
    print(f"FEN: {fr.fen}"
          + (f" [flipped]" if fr.flipped else "")
          + (f" [ambiguous orientation — verify]" if fr.ambiguous else ""))
    for w in fr.warnings:
        print(f"warn: {w}")
    er = analyze(fr.fen)
    if er.degraded:
        print(f"engine: {er.error}")
    elif not er.ok:
        print(f"engine FAILED: {er.error}", file=sys.stderr)
        return 5
    else:
        mate = f" mate {er.mate_in}" if er.mate_in else ""
        print(f"eval: {er.score_cp}cp{mate} best={er.best_move} pv={' '.join(er.pv[:5])}")
    return 0


def save(board, output: str) -> None:
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), board)
    print(f"warped board -> {out}")


def main() -> int:
    args = parse_args()
    if args.synthetic:
        photo, _ = warped_photo(make_board(), seed=args.seed, perturb=60)
    else:
        photo = cv2.imread(args.input)
        if photo is None:
            print(f"ERROR: cannot read image: {args.input}", file=sys.stderr)
            return 1
    if args.classify or args.screenshot:
        try:
            from src.read import NO_BOARD, PictureReader
            reading = PictureReader().read(photo, standing=False if args.screenshot else None)
        except Exception as e:
            print(f"READING FAILED: {e}", file=sys.stderr)
            return 3
        if reading is None:
            print(f"FAILED: {NO_BOARD}", file=sys.stderr)
            return 2
        save(reading.board, args.output)
        print(f"kind: {'real pieces' if reading.standing else 'screen or print'}")
        for warning in reading.warnings:
            print(f"warn: {warning}")
        if reading.check.any():
            print("please check (row from the top, column from the left): " + ", ".join(
                f"{r + 1}/{c + 1} read as {reading.grid[r][c]}" for r, c in np.argwhere(reading.check)))
        return report(reading.grid, args.side_to_move)
    t0 = time.time()
    res = detect_and_rectify_array(photo, debug=args.debug)
    dt = time.time() - t0
    if not res.ok:
        print(f"FAILED ({dt:.2f}s): {res.error}", file=sys.stderr)
        return 2
    save(res.warped, args.output)
    print(f"OK ({dt:.2f}s) method={res.method} corners={res.corners.reshape(-1).round(1).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
