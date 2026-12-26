"""Train the photo reader (real pieces). Runs on a CPU, in a few hours.

    python scripts/shrink_photos.py       # once, needs the ChessReD photos
    python scripts/prepare_rendered.py    # once, needs the 3D pictures
    # and once: draw_positions.py, get_3d_material.py, draw_3d_boards.py (made-up chess sets)
    python scripts/train_photos.py        # stop any time, run again to continue

Progress is saved in runs/photos/; the end result is models/photo_reader.onnx. While it
trains, it is watched on validation photos (three games that are not trained on). The test
photos are only used by scripts/score_photos.py.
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
from src.photos.data import (DRAWN_KEPT_OUT, drawn_for_training, drawn_list, load_photo, photo_list,
                             rendered_list, true_grid)
from src.photos.model import PieceNet
from src.photos.pieces import HEIGHT, WIDTH, cut_piece, piece_views
from src.photos.reader import PhotoReader
from src.photos.vary import new_colours, vary_light

RUN = ROOT / "runs" / "photos"
SHARES = (0.6, 0.1, 0.3)  # made-up sets, 3D pictures of one set, real photos
SLOWER = 0.4  # learning speed of the ImageNet part, compared to the new part
AT_ONCE = 32  # squares in memory at the same time
SQUARES = 16  # taken from each photo


class Squares(Dataset):
    """Item i is always the same, so a stopped run can continue: SQUARES squares of one photo."""

    def __init__(self, first: int, count: int):
        self.first, self.count = first, count
        self.sources = drawn_for_training(), rendered_list(), photo_list("train")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        cv2.setNumThreads(1)
        rng = np.random.default_rng((1, self.first + i))
        source = self.sources[rng.choice(3, p=SHARES)]
        info = source[rng.integers(len(source))]
        (image, corners), grid = load_photo(info), true_grid(info).ravel()
        if rng.random() < 0.3:
            image = new_colours(image, corners, rng)
        square = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).mean() / 8
        corners = np.float32(corners + rng.normal(0, 0.04, (4, 2)) * square)
        # about two thirds pieces, and rare kinds as often as pawns
        kinds = np.bincount(grid, minlength=13)
        chance = np.where(grid > 0, 1 / kinds[grid] ** 0.5, 0)
        chance = np.where(grid > 0, 0.68 * chance / chance.sum(), 0.32 / kinds[0])
        chosen = rng.choice(64, SQUARES, replace=False, p=chance / chance.sum())
        views = piece_views(corners, image.shape[1::-1], rng).reshape(64, 2, 3)
        pictures = vary_light(np.stack([cut_piece(image, views[k]) for k in chosen]), rng)
        if rng.random() < 0.5:
            pictures = pictures[:, :, ::-1]
        return (torch.from_numpy(pictures.copy()).permute(0, 3, 1, 2), torch.from_numpy(grid[chosen]))


class LiveReader(PhotoReader):
    """The reader, running on the network that is being trained."""

    def __init__(self, net: nn.Module):
        self.net = net

    def _run(self, pictures: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return self.net(torch.from_numpy(pictures.copy())).numpy()


def check(net: nn.Module, name: str, photos: list[dict]) -> str:
    net.eval()
    reader, pieces, right, boards = LiveReader(net), 0, 0, 0
    for info in photos:
        truth = true_grid(info)
        grid = np.array([[config.CLASS_LABELS.index(c) for c in row]
                         for row in reader.read(*load_photo(info)).grid])
        pieces, right = pieces + (truth > 0).sum(), right + (grid == truth)[truth > 0].sum()
        boards += (grid == truth).all()
    net.train()
    return f"{name}: pieces {right / pieces:.1%}, whole boards {boards / len(photos):.1%}"


def export(net: nn.Module, path: Path) -> None:
    net.eval().to(memory_format=torch.contiguous_format)
    torch.onnx.export(net, (torch.zeros(16, 3, HEIGHT, WIDTH),), str(path), input_names=["squares"],
                      output_names=["scores"], dynamo=True, external_data=False, verbose=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=8, help="photos per step")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1, help="processes that prepare pictures")
    ap.add_argument("--start", type=Path, help="begin from the weights in this save")
    ap.add_argument("--check-every", type=int, default=250)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    RUN.mkdir(parents=True, exist_ok=True)
    saved = RUN / "last.pt"

    net = PieceNet(pretrained=not (args.start or saved.exists())).to(memory_format=torch.channels_last)
    if args.start:
        net.load_state_dict(torch.load(args.start, weights_only=True)["net"])
    # the part that already learned from other photos changes more slowly than the new part
    speeds = [args.lr * SLOWER, args.lr]
    new = [*net.narrow.parameters(), *net.answer.parameters()]
    opt = torch.optim.AdamW([{"params": net.look.parameters()}, {"params": new}], lr=args.lr, weight_decay=0.03)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, speeds, total_steps=args.steps, pct_start=0.15)
    recipe = {"steps": args.steps, "batch": args.batch, "lr": args.lr, "start": str(args.start or "")}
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

    photos, made_up = photo_list("val")[::6], drawn_list()[:DRAWN_KEPT_OUT:2]
    loader = DataLoader(Squares(step * args.batch, (args.steps - step) * args.batch), args.batch,
                        num_workers=args.workers)
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.02)
    started, total, seen = time.time(), 0.0, 0
    for x, y in loader:
        x, y = x.flatten(0, 1), y.flatten()
        opt.zero_grad()
        for some, answers in zip(x.split(AT_ONCE), y.split(AT_ONCE)):
            some = (some.float() / 255).contiguous(memory_format=torch.channels_last)
            loss = loss_of(net(some), answers) * len(answers) / len(y)
            loss.backward()
            total += loss.item()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        plan.step()
        step, seen = step + 1, seen + 1
        if step % args.check_every == 0 or step == args.steps:
            print(f"step {step}/{args.steps} loss {total / seen:.3f} | {check(net, 'real photos', photos)} | "
                  f"{check(net, 'made-up sets', made_up)} | "
                  f"{time.time() - started:.0f}s", flush=True)
            total, seen = 0.0, 0
            part = saved.with_suffix(".part")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(),
                        "step": step, "recipe": recipe}, part)
            part.replace(saved)  # a crash while saving can't destroy the last good copy
    export(net, config.PHOTO_MODEL)
    print(f"model -> {config.PHOTO_MODEL} ({config.PHOTO_MODEL.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
