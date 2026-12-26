# BoardScan 2: Plan

Approved 2026-12-24.

## Goal
Give it a phone photo **or** a screenshot of a chessboard, and get the position
(FEN) and a Stockfish evaluation. Squares it is unsure about are highlighted so
you can fix them.

## Where it started (measured, `python scripts/score.py`)
75 flat, computer-drawn boards. Always answering "empty" already gets 82.2% of squares.

| Test | Squares | Pieces | Whole boards |
|---|---|---|---|
| Flat, exact corners given | 89.6% | 41.4% | 0/75 |
| Flat, own corners | 82.9% | 24.9% | 0/75 |
| Tilted, exact corners given | 86.4% | 23.1% | 0/75 |
| Tilted, own corners | 84.0% | 17.5% | 0/75 |

## How it will work
```
image -> find 4 corners + "photo or screenshot?" -> flatten the board
      -> photo reader OR screenshot reader (64 squares)
      -> apply chess rules -> FEN -> Stockfish
```
- One small trained board finder for both kinds of image.
- Two piece readers: real pieces stand up and lean into other squares, screenshot
  pieces are flat.
- Chess rules pick the most likely possible position (one king each, no pawns on
  the first or last rank).
- Board direction is a guess plus a "turn board around" button.

## Tools
PyTorch for training (board finder and screenshots on the laptop CPU; the photo reader maybe on Colab's free GPU), ONNX for running, our own generator for
screenshots, Streamlit for the app, pytest + GitHub Actions for checks.

## Milestones
| # | Work | Done when |
|---|---|---|
| M0 | Fix install, board turning, castling; honest scoring script | Fresh install works, one command prints real scores |
| M1 | Screenshot generator + reader | >=99% of pieces right on piece styles never seen in training. **Done 2026-12-25: 99.1%** (one-time test, 10 styles; range 95.6% to 100%) |
| M2 | Board finder for both kinds | Usable corners on >=95% of test images. **Done 2026-12-25: 699 of 706** (real photos 306/306, screenshots 300/300, tilted photos of a screen 93/100) |
| M3 | Photo reader, including boards seen from the side (quarter turns) | >=95% of pieces right on ChessReD test photos. **Reached 2026-12-25: 98.0%**, 235 of 306 whole boards. But on another chess set (Fenit) the whole app gets only 8.7%, because the finder fails there (77.9% with exact corners) |
| M3b | Real boards it has never seen (added after M3) | Clearly better on other chess sets, nothing else worse. **Done 2026-12-26:** Fenit whole app 8.7% -> 89.6% of pieces, 7 -> 97 of 226 boards (second use of that test); ChessReD 98.0% -> 99.7%. Unusual sets are still weak (about 50-60%) |
| M4 | Chess rules + "not sure" highlights | Whole-board score goes up, measured before and after. **Done 2026-12-27:** when a person corrects every marked square, right boards go from 293 to 306 of 306 (ChessReD) and from 97 to 208 of 226 (Fenit) |
| M5 | App, README, guide, portfolio text. **Done 2026-12-27** | Works from start to finish |
| M6 | Live demo in the browser. **Done 2026-12-27:** <https://boardscan.streamlit.app> | Works on a phone from a link |

Two parts of M4 were already done in M1: the basic chess rules, and a better guess of the
board direction (600 of 600 right on positions from randomly played games).

The percentages are targets, not promises. Each milestone is one branch and one PR.

## Photo data
[ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f):
10,800 real phone photos. We use the 2,078-photo part (4.7 GB) that also marks
corners and pieces, with its own train/validation/test split by game. Licence:
CC BY-NC-SA 4.0 (non-commercial), so we publish models trained on it under the
same terms. The code stays MIT.

## Risks
| Risk | What we do |
|---|---|
| ChessReD seems to use one physical chess set, so the model may fail on others | Vary the training images. The owner has no chess set, so at M3 look for public photos of a different set, used only for testing. If none are usable, say so in the README |
| Colab stops halfway | Save progress often so training can resume |
| 4.7 GB is heavy for the PC | The owner agreed to download it; training uses half-size copies in power-saver mode |
| Scores look better than they are | Keep test games separate; always report pieces and whole boards |
