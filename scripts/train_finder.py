"""Train the board finder on drawn pages and on real photos. Runs on a CPU.

    python scripts/get_piece_art.py      # once
    python scripts/shrink_photos.py      # once, needs the ChessReD photos
    python scripts/train_finder.py       # stop any time, run again to continue

Progress is saved in runs/finder/; the end result is models/board_finder.onnx. While it
trains, it is watched on the TUNE piece styles and on the validation photos (three games
that are not trained on). The test photos are only used by scripts/score_finder.py.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config
from src.finder.finder import FIRST_MARGIN, BoardFinder, square_view, view
from src.finder.geometry import OK_PHOTO, OK_SCREEN, corner_error, move, unit_board
from src.finder.model import FinderNet
from src.finder.page import draw_page, photograph
from src.finder.photos import load_photo, photo_list
from src.screenshots.draw import game_position, load_art, random_position
from src.screenshots.styles import TRAIN, TUNE

RUN = ROOT / "runs" / "finder"
SIZE, CELL = config.FINDER_INPUT_SIZE, config.FINDER_CELL
MAP = SIZE // CELL


def drawn(art: dict[str, np.ndarray], styles: tuple[str, ...], rng: np.random.Generator,
          training: bool) -> tuple[np.ndarray, np.ndarray]:
    grid = random_position(rng) if training and rng.random() < 0.3 else game_position(rng)
    page, corners = draw_page(grid, art[styles[rng.integers(len(styles))]], rng, training)
    return photograph(page, corners, rng) if rng.random() < 0.3 else (page, corners)


def random_view(image: np.ndarray, corners: np.ndarray, real: bool,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """What the finder would see: the whole picture, or a zoom on the board."""
    size = np.array(image.shape[1::-1], np.float64)
    if rng.random() < 0.5:
        matrix = square_view(np.zeros(2), size, FIRST_MARGIN)
        around = rng.uniform(0.9, 1.15)
    else:
        matrix = square_view(corners.min(0), corners.max(0), rng.uniform(0.04, 0.3))
        around = 1.0
    seen = unit_board(SIZE) - SIZE / 2
    if real:
        angle = np.deg2rad(rng.uniform(-180, 180) if rng.random() < 0.25 else rng.normal(0, 8))
        seen = seen @ np.float32([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        seen = seen + rng.uniform(-0.07, 0.07, (4, 2)) * SIZE
        if rng.random() < 0.5:
            seen = seen * (-1, 1)
    seen = np.float32(seen * around + SIZE / 2)
    matrix = cv2.getPerspectiveTransform(unit_board(SIZE), seen) @ matrix
    placed = move(corners, matrix)  # nudge the view until the whole board is in it
    low, high = placed.min(0), placed.max(0)
    fit = min(1.0, 0.96 * SIZE / float((high - low).max()))
    shift = np.clip(rng.uniform(-0.05, 0.05, 2) * SIZE, 0.02 * SIZE - low * fit, 0.98 * SIZE - high * fit)
    matrix = np.array([[fit, 0, shift[0]], [0, fit, shift[1]], [0, 0, 1]]) @ matrix
    return view(image, matrix), move(corners, matrix)


def new_background(photo: np.ndarray, corners: np.ndarray, other: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Swap the table: ChessReD has few tables, and the finder must not learn them."""
    height, width = photo.shape[:2]
    around = (corners - corners.mean(0)) * rng.uniform(1.25, 1.6) + corners.mean(0)
    keep = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(keep, np.int32(around), 255)
    keep = cv2.GaussianBlur(keep, (0, 0), rng.uniform(1, 6))[..., None].astype(np.float32) / 255
    if rng.random() < 0.5:
        other = rng.integers(0, 256, (int(rng.integers(2, 12)),) * 2 + (3,)).astype(np.uint8)
    other = cv2.resize(other, (width, height), interpolation=cv2.INTER_LINEAR)
    return (photo * keep + other * (1 - keep)).astype(np.uint8)


def new_colours(photo: np.ndarray, corners: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Paint the board: ChessReD has only one, black and white with a white border."""
    px, rim = 32, int(rng.uniform(0.3, 0.9) * 32)
    side = 8 * px
    small = cv2.warpPerspective(photo, cv2.getPerspectiveTransform(corners, unit_board(side)), (side, side))
    checks = np.indices((8, 8)).sum(0) % 2
    shades = np.median(small.reshape(8, px, 8, px, 3).mean(-1), axis=(1, 3))
    if np.median(shades[checks == 1]) > np.median(shades[checks == 0]):
        checks = 1 - checks  # now 1 = dark square
    dark = np.kron(checks, np.ones((px, px))).astype(np.float32)
    hue, light = rng.uniform(0.3, 1, 3), rng.uniform(0.65, 1)
    tint = np.ones((side + 2 * rim,) * 2 + (3,), np.float32) * rng.uniform(0.15, 1, 3).astype(np.float32)
    tint[rim:-rim, rim:-rim] = light * (0.6 + 0.4 * hue)
    glow = np.zeros_like(tint)
    glow[rim:-rim, rim:-rim] = dark[..., None] * hue * rng.uniform(20, 140)
    size = photo.shape[1::-1]
    matrix = cv2.getPerspectiveTransform(unit_board(side) + rim, corners)
    tint = cv2.warpPerspective(tint, matrix, size, borderValue=(1, 1, 1))
    glow = cv2.warpPerspective(glow, matrix, size)
    return np.clip(photo * tint + glow * (1 - photo / 255), 0, 255).astype(np.uint8)


class Views(Dataset):
    """View number i is always the same, so a stopped run can continue."""

    def __init__(self, first: int, count: int):
        self.first, self.count = first, count
        self.art, self.photos = load_art(TRAIN), photo_list("train")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int):
        cv2.setNumThreads(1)
        rng = np.random.default_rng((1, self.first + i))
        real, empty = rng.random() < 0.45, False
        if real:
            image, corners = load_photo(self.photos[rng.integers(len(self.photos))], half=True)
            if rng.random() < 0.5:
                image = new_colours(image, corners, rng)
            if rng.random() < 0.35:
                other = draw_page(np.zeros((8, 8), np.int64), self.art[TRAIN[0]], rng)[0]
                image = new_background(image, corners, cv2.GaussianBlur(other, (0, 0), 6), rng)
        else:
            image, corners = drawn(self.art, TRAIN, rng, True)
            if empty := rng.random() < 0.06:  # a page without a board
                image = image.copy()
                cv2.fillConvexPoly(image, np.int32((corners - corners.mean(0)) * 1.04 + corners.mean(0)),
                                   rng.integers(0, 256, 3).tolist())
        image, corners = random_view(image, corners, real, rng)
        if rng.random() < 0.5:
            gain = rng.uniform(0.6, 1.35) * rng.uniform(0.85, 1.15, 3)
            image = np.clip((image.astype(np.float32) - 128) * rng.uniform(0.7, 1.2) + 128, 0, 255) * gain
            image = np.clip(image, 0, 255).astype(np.uint8)

        maps = np.zeros((2, MAP, MAP), np.float32)
        if not empty:
            across = (np.arange(MAP) + 0.5) * CELL
            for x, y in corners:
                bump = np.exp(-((across[None] - x) ** 2 + (across[:, None] - y) ** 2) / (2 * CELL ** 2))
                maps[0] = np.maximum(maps[0], bump)
            fine = np.zeros((SIZE, SIZE), np.uint8)
            cv2.fillConvexPoly(fine, np.int32(np.round(cv2.convexHull(corners)[:, 0])), 1)
            maps[1] = cv2.resize(fine.astype(np.float32), (MAP, MAP), interpolation=cv2.INTER_AREA)
        return (torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(maps),
                torch.tensor(-1.0 if empty else float(real)))


def loss_of(answer, maps: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    seen, standing = answer
    each = nn.functional.binary_cross_entropy_with_logits(seen, maps, reduction="none")
    corner = (each[:, 0] * (1 + 30 * maps[:, 0])).mean()
    known = kind >= 0
    kinds = nn.functional.binary_cross_entropy_with_logits(standing[known], kind[known])
    return 4 * corner + each[:, 1].mean() + 0.1 * kinds


class LiveFinder(BoardFinder):
    """The finder, running on the network that is being trained."""

    def __init__(self, net: nn.Module):
        self.net = net

    def _run(self, pictures: np.ndarray):
        with torch.inference_mode():
            return [a.numpy() for a in self.net(torch.from_numpy(pictures))]


def check(net: nn.Module, pages: list, photos: list[dict]) -> str:
    net.eval()
    finder, words = LiveFinder(net), []
    for name, limit, real, items in (("screens", OK_SCREEN, False, pages),
                                     ("photos", OK_PHOTO, True, photos)):
        errors, kinds = [], 0
        for item in items:
            image, corners = load_photo(item) if real else item
            found = finder.find(image, exact=False)
            errors.append(9.0 if found.corners is None else corner_error(found.corners, corners))
            kinds += found.standing == real
        words.append(f"{name}: usable {np.mean(np.array(errors) <= limit):.1%}, "
                     f"typical error {np.median(errors):.3f} squares, kind {kinds / len(items):.1%}")
    net.train()
    return " | ".join(words)


def export(net: nn.Module, path: Path) -> None:
    net.eval().to(memory_format=torch.contiguous_format)
    torch.onnx.export(net, (torch.zeros(1, 3, SIZE, SIZE),), str(path), input_names=["pictures"],
                      output_names=["maps", "standing"], dynamo=True, external_data=False, verbose=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2, help="processes that prepare pictures")
    ap.add_argument("--start", type=Path, help="begin from the weights in this save")
    ap.add_argument("--check-every", type=int, default=250)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    RUN.mkdir(parents=True, exist_ok=True)
    saved = RUN / "last.pt"

    net = FinderNet().to(memory_format=torch.channels_last)
    if args.start:
        net.load_state_dict(torch.load(args.start, weights_only=True)["net"])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.15)
    recipe = {"steps": args.steps, "batch": args.batch, "lr": args.lr,
              "start": str(args.start or ""), "styles": list(TRAIN)}
    step = 0
    if saved.exists():
        state = torch.load(saved, weights_only=True)
        if state["recipe"] != recipe:
            print(f"{saved} is from a run with other settings; move it away first", file=sys.stderr)
            return 1
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        plan.load_state_dict(state["plan"])
        step = state["step"]
        print(f"continuing at step {step}")

    tune_art = load_art(TUNE)
    pages = [drawn(tune_art, TUNE, np.random.default_rng((0, i)), False) for i in range(100)]
    photos = photo_list("val")[::3]
    loader = DataLoader(Views(step * args.batch, (args.steps - step) * args.batch), args.batch,
                        num_workers=args.workers)
    started, total, seen = time.time(), 0.0, 0
    for x, maps, kind in loader:
        x = (x.float() / 255).contiguous(memory_format=torch.channels_last)
        loss = loss_of(net(x), maps, kind)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        plan.step()
        step, seen, total = step + 1, seen + 1, total + loss.item()
        if step % args.check_every == 0 or step == args.steps:
            print(f"step {step}/{args.steps} loss {total / seen:.4f} | {check(net, pages, photos)} | "
                  f"{time.time() - started:.0f}s", flush=True)
            total, seen = 0.0, 0
            part = saved.with_suffix(".part")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(),
                        "step": step, "recipe": recipe}, part)
            part.replace(saved)  # a crash while saving can't destroy the last good copy
    export(net, config.FINDER_MODEL)
    print(f"model -> {config.FINDER_MODEL} ({config.FINDER_MODEL.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
