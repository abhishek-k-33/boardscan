# BoardScan — Chess Position Digitiser (Photo → FEN → Evaluation)

> **Status: being rebuilt.** Screenshots work. Photos of a real board work very well for the
> chess set it learned from (99.7% of the pieces right). On **other chess sets** it depends on
> the set and the photo: between 50% and 90%. Always check the board before you use the FEN.
> The plan is in [PLAN.md](PLAN.md).

## How good is it?

"Pieces right" counts only squares that hold a piece. (Counting all squares flatters the
result: always answering "empty" already gets 82%.)

**Finding the board** (`python scripts/score_finder.py --old`)

| Test | Board found, corners usable | Old edge finder |
|---|---|---|
| Photos of a real board (ChessReD test photos) | **306 of 306** | 0 of 306 |
| Full screenshots, drawn by our program | **300 of 300** | 13 of 300 |
| Tilted photos of a screen, drawn by our program | 97 of 100 | 1 of 100 |
| Photos of **another** real board (Fenit, 226 photos) | **225 of 226** (before: 135) | not measured |

- "Usable" means that the worst corner is at most a tenth of a square off (a quarter of a
  square for real photos). These limits were set before training.
- The first three rows are the **third use** of this test, and the Fenit row is the second:
  the finder was trained more in between. The first time it was 306, 300, 93 and 135.
- The 306 photos come from three games that were not trained on, but they show the **same
  board, pieces and table** as the training photos.
- On 120 pages whose board was painted over, it still found a "board" once. (Some of these pages
  also show a tiny second board, so that is not always a mistake.)

**Reading real pieces in photos** (`python scripts/score_photos.py --set test`, `--set fenit`)

| Test | | Pieces right | Whole boards right |
|---|---|---|---|
| Same set as in training, new games (ChessReD, 306 photos) | whole app | **99.7%** (before: 98.0%) | **293 of 306** (235) |
| Another set, never trained on (Fenit, 226 photos) | exact corners given | 90.1% (77.9%) | 96 of 226 (33) |
| | whole app | **89.6%** (8.7%) | **97 of 226** (7) |

- This is the **second use** of both tests, and the marks below were counted in a third run with the
  same models. "Before" is the first use. After it, we looked at 12
  Fenit photos to see what went wrong, then trained on pictures of many made-up chess sets and
  started the reader from a network that already knew everyday photos (transfer learning).
  Fenit was never used for training or for choosing settings.
- Fenit has 491 photos. We used the 306 that show exactly one board, one king per side and
  boxes that fit the board. For 226 of them the file name confirms the labels; those are in
  the table. The other 80, with unconfirmed labels, are much worse: **61.0%**, 1 whole board, and
  the board was found in 54. The most common mistake there is a white piece read as black.
- The most common mistake in the 226 is a white pawn read as a bishop.
- A board photographed from the side is turned the right way by the colours of its squares.
  No photo in these tests was read from the wrong side.

**Finding the mistakes.** The app marks every square it isn't sure about. This is what you get
when a person corrects only the marked squares:

| Test (same photos as above) | Whole boards right | After checking the marks | Marks per board |
|---|---|---|---|
| Same set as in training (ChessReD, 306 photos) | 293 | **306 of 306** | 0.7 |
| Another set (Fenit, 226 photos) | 97 | **208 of 226** | 5.7 |
| Fenit, unconfirmed labels (80 photos) | 1 | 22 of 80 | 10.5 |

- Every board with a mistake had at least one mark. But not every mistake is marked, so take a
  quick look at the other squares too.
- The limit (less than 90% sure) was chosen on practice pictures, not on these photos.
- This assumes that the person corrects every marked square without a mistake.
- On 200 practice screenshots, right boards went from 173 to 188 (measured once, without a script
  in this repo). There the marks catch only
  about half of the mistakes: pieces that are missed completely are usually not marked.

**Many different chess sets** (`python scripts/score_other_sets.py --get`)

| Practice photos | Board found | Pieces right, exact corners | Pieces right, whole app |
|---|---|---|---|
| 48 photos from Wikimedia Commons, nearly every one another set | 37 of 48 | 60.5% | 52.6% |
| 63 photos of one set from straight above | 63 of 63 | 77.1% | 77.0% |

- Only 1 board in each row was completely right. Unusual sets are still hard.
- The pieces were scored on the 22 Commons photos that show the starting position.
- We looked at these photos while improving the program, so this is not a hidden test. They
  were never used for training. Authors and licences are in `scripts/other_sets.json`.

**Reading flat pieces, board already cut out** (`python scripts/score_screenshots.py`)

| Test | Pieces right | Whole boards right |
|---|---|---|
| 10 piece styles never used in training or tuning, 1,000 boards | **99.1%** | **872 of 1,000** |
| 75 boards in `data/raw/`, drawn by another program | 98.0% | 64 of 75 |

- The 10 styles were kept hidden and scored once, after all training was finished.
- They are not equally easy: the best three were 100 of 100 boards, the worst (monarchy)
  54 of 100. Most mistakes mix up king and queen, or bishop and knight.
- The 1,000 boards come from our own drawing program, so they test unknown *pieces*, not
  real websites.
- **Real screenshots:** 16 of 16 from the Chess.com phone app were read completely right, six
  seen from White's side and ten from Black's. That is a small test: three games, one piece style
  and one board colour. The pictures show other players' names, so they are not in this repo.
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
   makes them exact. If a side seems to be a row off, other rows are tried too, and the board
   that matches the squares best wins.
2. **Read the pieces.** For flat pieces, a second network looks at the whole board at once
   and names all 64 squares. For real pieces, a third network looks at one square at a time.
   When it isn't clear which kind it is, both try, and the surer one counts.
   The app works out from the four corners where the camera was, and cuts out each piece
   standing upright, so a tall king is not cut off or laid flat. The colours of the squares
   say whether the board was photographed from the side. At the end, simple chess rules fix
   impossible answers: one king per side, no pawns on the first or last rank.
3. **FEN and evaluation** with Stockfish. The app marks the squares it is unsure about in orange.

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
  angle, sides that are a row off, "no board" answers, flat or real pieces.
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
│   ├── finder/     page.py model.py finder.py snap.py rows.py geometry.py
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

Upload a picture → see the board it found, with doubtful squares marked in orange → fix any
square with a drop-down list → copy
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
- Made-up chess sets, drawn by `scripts/draw_3d_boards.py` with surfaces, lights and one scanned
  chess set from [Poly Haven](https://polyhaven.com/) (CC0). Used for training. Not in this repo.
- [ImageNet](https://www.image-net.org/) weights of MobileNetV3 from
  [torchvision](https://github.com/pytorch/vision) (BSD 3-Clause): the photo reader starts from them.
- Practice photos of other sets: 48 from Wikimedia Commons (each with its own licence) and 63 from
  [samryan18/chess-dataset](https://github.com/samryan18/chess-dataset) (MIT). Only for checking.

## License

The code is [MIT](LICENSE). The trained models have their own terms, see
[models/README.md](models/README.md). In particular, `models/board_finder.onnx` and
`models/photo_reader.onnx` learned from ChessReD photos and are **CC BY-NC-SA 4.0: no commercial use**. The sample boards in `data/raw/` come from
[honi05/chess-positions-cv](https://huggingface.co/datasets/honi05/chess-positions-cv), released under CC0 1.0.
