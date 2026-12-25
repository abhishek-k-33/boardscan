# BoardScan — Chess Position Digitiser (Photo → FEN → Evaluation)

> **Status: being rebuilt.** Screenshots work. Photos of a real board work well for **the one
> chess set it learned from, and badly for others**: on photos of another set, the app got
> only 9% of the pieces right. That is the next thing to fix. The plan is in [PLAN.md](PLAN.md).

## How good is it?

"Pieces right" counts only squares that hold a piece. (Counting all squares flatters the
result: always answering "empty" already gets 82%.)

**Finding the board** (`python scripts/score_finder.py --old`)

| Test | Board found, corners usable | Old edge finder |
|---|---|---|
| Photos of a real board (ChessReD test photos) | **306 of 306** | 0 of 306 |
| Full screenshots, drawn by our program | **300 of 300** | 13 of 300 |
| Tilted photos of a screen, drawn by our program | 94 of 100 | 1 of 100 |
| Photos of **another** real board (Fenit, 226 photos) | **135 of 226** | not measured |

- "Usable" means that the worst corner is at most a tenth of a square off (a quarter of a
  square for real photos). These limits were set before training.
- The first three rows are the **second use** of this test: the finder was trained a bit
  more after the first one. The first time it was 306, 300 and 93.
- The 306 photos come from three games that were not trained on, but they show the **same
  board, pieces and table** as the training photos. The Fenit row shows how much that matters.
- On 120 practice pages whose board was painted over, it still found a "board" 2 times.

**Reading real pieces in photos** (`python scripts/score_photos.py --set test`, `--set fenit`)

| Test | | Pieces right | Whole boards right |
|---|---|---|---|
| Same set as in training, new games (ChessReD, 306 photos) | whole app | **98.0%** | **235 of 306** |
| Another set, never trained on (Fenit, 226 photos) | exact corners given | 77.9% | 33 of 226 |
| | whole app | **8.7%** | **7 of 226** |

- Both tests were run once, after all training was finished.
- Why the whole app fails on the other set: it finds the board in 135 of 226 photos, and
  sees real pieces in only 18. It takes most others for a screen or a print. Choosing "Real
  board" in the app avoids that second mistake, but not the wrong corners.
- With exact corners, the most common mistake there is a black pawn read as a rook.
- The app does not warn often enough: on the ChessReD photos it warned 10 times, but 71 boards
  had a mistake. Always check the board before you use the FEN.
- A board photographed from the side is turned the right way by the colours of its squares.
  No ChessReD photo was read from the wrong side.
- When the camera is almost straight above the board, its position is harder to work out.
- Fenit has 491 photos. We used the 306 that show exactly one board, one king per side and
  boxes that fit the board. For 226 of them the file name confirms the labels; those are in
  the table. The other 80, with unconfirmed labels: 66.7% with exact corners, 10.5% whole app.

**Reading flat pieces, board already cut out** (`python scripts/score_screenshots.py`)

| Test | Pieces right | Whole boards right |
|---|---|---|
| 10 piece styles never used in training or tuning, 1,000 boards | **99.1%** | **872 of 1,000** |
| 75 boards in `data/raw/`, drawn by another program | 98.0% | 64 of 75 |

- The 10 styles were kept hidden and scored once, after all training was finished.
- They are not equally easy: the best three were 100 of 100 boards, the worst (monarchy)
  54 of 100. Most mistakes mix up king and queen, or bishop and knight.
- The 1,000 boards come from our own drawing program, so they test unknown *pieces*, not
  real websites. It has not been measured on real website screenshots.
- The 75 boards helped us find weak spots during training, so they are not a fully
  independent test.

**The first version, no longer used by the app** (`python scripts/score.py`, on the same 75 drawn boards)

| Test | Pieces right | Whole boards right |
|---|---|---|
| Flat board, exact corners given | 41.4% | 0 of 75 |
| Flat board, finds corners itself | 24.9% | 0 of 75 |
| Tilted board, finds corners itself | 17.5% | 0 of 75 |

It has not been measured on real photos.

## Overview

BoardScan turns a picture of a chessboard into the position in Forsyth–Edwards Notation
(FEN), plus an engine evaluation. It started as a Computer Vision course project.

1. **Find the board.** A small neural network looks at the whole picture, then zooms in on
   the board. It marks the four corners and says whether the pieces are flat (screen, print)
   or real. Then the corners are snapped onto the points where four squares meet, which
   makes them exact.
2. **Read the pieces.** For flat pieces, a second network looks at the whole board at once
   and names all 64 squares. For real pieces, a third network looks at one square at a time.
   The app works out from the four corners where the camera was, and cuts out each piece
   standing upright, so a tall king is not cut off or laid flat. The colours of the squares
   say whether the board was photographed from the side. At the end, simple chess rules fix
   impossible answers: one king per side, no pawns on the first or last rank.
3. **FEN and evaluation** with Stockfish. The app warns you when it is unsure.

The first version of the board finder (grayscale → CLAHE → bilateral filter → Canny →
probabilistic Hough → line clustering → corners → homography) is still in `src/detection/`.

## Features

- **Board finder**: any picture → four corners (`src/finder/`).
- **Screenshot reader**: board picture → 8×8 label grid (`src/screenshots/`).
- **Photo reader**: photo + four corners → 8×8 label grid (`src/photos/`).
- **Module 1 (first version) — Board Detection & Rectification**: arbitrary-perspective photo →
  800×800 top-down warped board.
- **Module 2 (first version) — Square Segmentation & Piece Classification**: rectified board →
  8×8 label grid, 13 classes (6 white + 6 black + empty).
- **Module 3 — FEN Assembly & Engine Analysis**: label grid → FEN string,
  centipawn eval + best move via Stockfish, graceful degraded mode without it.
- **Module 4 — Debug/Visualisation Layer**: every stage dumps annotated
  intermediates to `debug/` via `--debug`; Streamlit demo with editable grid.
- Synthetic board generator + rendered-board dataset importer for testing
  without a physical board.

## Tech Stack

- Python 3.11 or newer, OpenCV, NumPy, ONNX Runtime (runs the three models),
  PyTorch (training and the first piece classifier), python-chess, Streamlit (demo UI), pytest. Versions are in `requirements.txt`.
- Stockfish binary (optional — app emits FEN-only mode if absent)

## Install

```bash
git clone https://github.com/abhishek-k-33/boardscan.git
cd boardscan
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
# Linux without a GPU: get the small CPU build of torch first (saves several GB)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run

Read any picture with a chessboard in it, and save the cut-out board:

```bash
python main.py --input my_screenshot.png --classify --output debug/board.png
```

Add `--screenshot` instead of `--classify` to always treat the pieces as flat.

(The positions in `data/raw/` are random, so the guess about which side is White's can be
wrong for them. On 600 positions from randomly played games it was always right.)

Run only the old edge finder and look at its steps:

```bash
python main.py --input data/raw/001.jpg --output debug/warped.png --debug
```

Generate 15 synthetic empty-board photos for testing:

```bash
python scripts/synthetic_board.py
```

Validate hand-typed ground-truth FEN sidecars (`data/raw/NNN.fen`):

```bash
python scripts/validate_fen.py
```

All CV parameters (Canny thresholds, Hough votes, kernel sizes, warp size) live
in `config.py` — no magic numbers in the pipeline code.

## Testing

```bash
pytest tests/ -v
```

- `test_rectify.py` — Phase-1 acceptance: ≥90% of empty-board photos rectify so
  inner grid lines land within 10px of the expected 100px spacing.
- `test_squares.py` — slicer determinism/bias, FEN label mapping, by-photo
  split integrity, CNN forward shape + 5MB budget.
- `test_fen.py` — FEN round-trip, orientation flip/tie, illegal-position errors.
- `test_score.py` — the scoring script cannot let empty squares hide wrong pieces.
- `test_screenshots.py` — board generator, chess rules, warning for bad crops, and the
  shipped screenshot reader on `data/raw/`.
- `test_finder.py`, `test_read.py` — finding boards inside pages, exact corners at every
  angle, "no board" answers.
- `test_photos.py` — camera position, upright cut-outs, boards seen from the side, and the
  shipped photo reader on three pictures in `tests/pictures/`.
- `test_app.py` — runs the Streamlit app, uploads a flat and a real board, expects a FEN.
- `test_pipeline.py` — end-to-end exact-FEN smoke test + engine degraded mode.

## Screenshots

Stage dumps from `python main.py --input <photo> --debug` land in `debug/`:

| File | Stage |
|---|---|
| `01_gray.png` | downscaled grayscale |
| `02_clahe.png` | contrast normalised (CLAHE) |
| `03_denoised.png` | edge-preserving denoise (bilateral) |
| `04_edges.png` | Canny edge map |
| `07_warped.png` | rectified 800×800 board |
| `08_overlay.png` | Hough lines + corners on original |

## Project Structure

```
boardscan/
├── README.md  statement.md  requirements.txt  config.py  main.py
├── src/
│   ├── detection/  preprocess.py lines.py corners.py rectify.py pipeline.py
│   ├── squares/    slicer.py labels.py classifier.py
│   ├── model/      architecture.py dataset.py train.py
│   ├── read.py     picture -> board -> pieces
│   ├── finder/     page.py model.py finder.py snap.py geometry.py
│   ├── photos/     data.py vary.py pieces.py model.py reader.py
│   ├── screenshots/  draw.py invent.py styles.py model.py reader.py
│   ├── notation/   fen.py engine.py
│   └── debug/      overlay.py
├── app/            streamlit_app.py
├── models/         the trained models, credits in README.md
├── tests/  scripts/  data/raw  data/squares  docs/  debug/
```

Training the board finder and both piece readers is described in [models/README.md](models/README.md).

Retrain the first piece classifier (the app no longer uses it):

```bash
python scripts/render_synthetic_squares.py --per-class 300
python src/model/train.py --epochs 20
```

## Demo UI

```bash
streamlit run app/streamlit_app.py
```

Upload a picture → see the board it found → fix any square in the editable 8×8 grid → copy
the final FEN + engine eval.

## Diagrams (`docs/`)

`architecture.png`, `usecase.png`, `sequence.png`, `class-diagram.png`
(regenerate with `python scripts/make_diagrams.py`), plus the trained
`confusion_matrix.png`.

## Status of the first version

This is the course project as it was handed in. The rebuild is in [PLAN.md](PLAN.md).

- [x] Phase 0 — 75 image/FEN pairs (`data/raw/`, validated with
  `scripts/validate_fen.py`; rendered-board dataset, see Data Sources below)
- [x] Phase 1 — detection & rectification (classical CV, tested: 15/15 synthetic boards)
- [x] Phase 2 — slicer + 13-class CNN (829 KB, runs on a CPU). It is weak: see
  the honest scores at the top.
- [x] Phase 3 — FEN assembly + Stockfish wrapper (orientation inference with
  user-flip fallback, illegal-position errors via king counts, degraded
  FEN-only mode without binary; `main.py --classify` end-to-end; e2e exact-FEN
  smoke test on synthetic positions).
- [x] Phase 4 — Streamlit UI (upload, stage views, editable grid, FEN+eval),
  UML/architecture diagrams in `docs/`, debug overlay layer.

## Data Sources

- `scripts/render_synthetic_squares.py` — stylised bootstrap silhouettes.
- `scripts/import_hf_sample.py` — 75 rendered boards from
  [honi05/chess-positions-cv](https://huggingface.co/datasets/honi05/chess-positions-cv)
  (FEN placement in filename); disclosed here and in the report.
- Piece artwork for the screenshot reader: 33 styles, mostly from
  [Lichess](https://github.com/lichess-org/lila). Authors and licences of those used for
  training are in [models/README.md](models/README.md).
- [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f)
  (Chess Recognition Dataset, CC BY-NC-SA 4.0): real phone photos with marked corners and
  pieces. The 2,078-photo part is used to train and test the board finder and the photo
  reader. Not in this repo.
- [3D pictures of chess boards](https://osf.io/xf3ka/) by Georg Wölflein and Ognjen
  Arandjelović (CC BY 4.0): 488 of them are used for training. Three are in
  `tests/pictures/`.
- [Fenit](https://data.mendeley.com/datasets/wpp9xnbcp6/1) by Harjanto, Oei and Susanto,
  Binus University (CC BY 4.0): photos of other chess boards, used **only for testing**. Not in this repo.

## License

The code is [MIT](LICENSE). The trained models have their own terms, see
[models/README.md](models/README.md). In particular, `models/board_finder.onnx` and
`models/photo_reader.onnx` learned from ChessReD photos and are **CC BY-NC-SA 4.0: no commercial use**. The sample boards in `data/raw/` come from
[honi05/chess-positions-cv](https://huggingface.co/datasets/honi05/chess-positions-cv), released under CC0 1.0.
