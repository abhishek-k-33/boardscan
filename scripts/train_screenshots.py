"""Train the screenshot reader on freshly drawn boards. Runs on a CPU.

    python scripts/get_piece_art.py          # once
    python scripts/train_screenshots.py      # stop any time, run again to continue

It saves progress in runs/screenshots/ and writes models/screenshot_reader.onnx at
the end. The TUNE styles are only watched, to see how training goes. The TEST styles
are not touched here: see scripts/score_screenshots.py. How the shipped model was
trained is in models/README.md.
"""
import argparse
import os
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
from src.screenshots.draw import ART_SIZE, draw_board, game_position, load_art, random_position
from src.screenshots.invent import invent_set
from src.screenshots.model import ScreenshotNet
from src.screenshots.styles import TRAIN, TUNE

RUN = ROOT / "runs" / "screenshots"


class DrawnBoards(Dataset):
    """Board number i is always the same board, so a stopped run can continue."""

    def __init__(self, styles: tuple[str, ...], first: int, count: int, training: bool):
        self.styles, self.first, self.count, self.training = styles, first, count, training
        self.art = load_art(styles)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        cv2.setNumThreads(1)
        rng = np.random.default_rng((int(self.training), self.first + i))
        grid = random_position(rng) if self.training and rng.random() < 0.6 else game_position(rng)
        style = self.styles[rng.integers(len(self.styles))]
        art = self.art[style]
        if self.training and rng.random() < 0.35:
            art = invent_set(art[[1, 7]], rng, ART_SIZE)
        board = draw_board(grid, art, rng, vary_pieces=self.training)
        return torch.from_numpy(board).permute(2, 0, 1), torch.from_numpy(grid)


def check(net: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """-> (share of pieces right, share of whole boards right)"""
    net.eval()
    pieces = pieces_ok = boards = boards_ok = 0
    with torch.inference_mode():
        for x, y in loader:
            hit = net(x.float() / 255).argmax(1) == y
            pieces += int((y > 0).sum())
            pieces_ok += int(hit[y > 0].sum())
            boards += len(y)
            boards_ok += int(hit.flatten(1).all(1).sum())
    net.train()
    return pieces_ok / pieces, boards_ok / boards


def export(net: nn.Module, path: Path) -> None:
    net.eval().to(memory_format=torch.contiguous_format)
    size = config.SCREENSHOT_INPUT_SIZE
    torch.onnx.export(net, (torch.zeros(1, 3, size, size),), str(path), input_names=["boards"],
                      output_names=["scores"], dynamo=True, external_data=False, verbose=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--workers", type=int, default=3, help="processes that draw boards")
    ap.add_argument("--start", type=Path, help="begin from the weights in this save")
    ap.add_argument("--check-every", type=int, default=250)
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    RUN.mkdir(parents=True, exist_ok=True)
    saved = RUN / "last.pt"

    net = ScreenshotNet().to(memory_format=torch.channels_last)  # faster on a CPU
    if args.start:
        net.load_state_dict(torch.load(args.start, weights_only=True)["net"])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.15)
    recipe = {"steps": args.steps, "batch": args.batch, "lr": args.lr,
              "start": str(args.start or ""), "styles": list(TRAIN)}
    step = 0
    if saved.exists():
        state = torch.load(saved, weights_only=True)
        if state.get("recipe") != recipe:
            print(f"{saved} is from a run with other settings; move it away first", file=sys.stderr)
            return 1
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        plan.load_state_dict(state["plan"])
        step = state["step"]
        print(f"continuing at step {step}")
    print(f"{sum(p.numel() for p in net.parameters()):,} numbers in the network", flush=True)

    boards = DrawnBoards(TRAIN, step * args.batch, (args.steps - step) * args.batch, True)
    loader = DataLoader(boards, args.batch, num_workers=args.workers)
    tune = DataLoader(DrawnBoards(TUNE, 0, 120, False), 12, num_workers=args.workers)
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.02)
    started, total, seen = time.time(), 0.0, 0
    for x, y in loader:
        loss = loss_of(net((x.float() / 255).contiguous(memory_format=torch.channels_last)), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        plan.step()
        step, seen, total = step + 1, seen + 1, total + loss.item()
        if step % args.check_every == 0 or step == args.steps:
            pieces, whole = check(net, tune)
            print(f"step {step}/{args.steps} loss {total / seen:.3f} | unseen tuning styles: "
                  f"pieces {pieces:.1%}, whole boards {whole:.1%} | {time.time() - started:.0f}s", flush=True)
            total, seen = 0.0, 0
            part = saved.with_suffix(".part")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(),
                        "step": step, "recipe": recipe}, part)
            part.replace(saved)  # a crash while saving can't destroy the last good copy
    export(net, config.SCREENSHOT_MODEL)
    print(f"model -> {config.SCREENSHOT_MODEL} ({config.SCREENSHOT_MODEL.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
