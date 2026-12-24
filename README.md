# BoardScan — Chess Position Digitiser (Photo → FEN → Evaluation)

> **Status: being rebuilt.** The current version does not read boards reliably yet.
> An earlier version of this page said "89%". That counted empty squares, and always
> answering "empty" already scores 82%. The honest scores, on 75 computer-drawn boards
> (`python scripts/score.py`):
>
> | Test | Squares right | Pieces right | Whole boards right |
> |---|---|---|---|
> | Flat board, exact corners given | 89.6% | 41.4% | 0 of 75 |
> | Flat board, finds corners itself | 82.9% | 24.9% | 0 of 75 |
> | Tilted board, finds corners itself | 84.0% | 17.5% | 0 of 75 |
>
> Even with perfect piece reading, the guess about which way the board faces is right on
> only 26 of 75 boards; the app has a "Turn board around" box for that.
> It has not been measured on real photos. The rebuild is described in [PLAN.md](PLAN.md).

## Overview

BoardScan takes a single photograph of a physical chessboard from an arbitrary
angle and outputs the position in Forsyth–Edwards Notation (FEN), plus an engine
evaluation. It is a Computer Vision course project: board localisation uses
**classical CV only** (grayscale → CLAHE → bilateral filter → Canny →
probabilistic Hough → line clustering → corner estimation → homography). A small
CNN is used only for the 64-square piece-classification step.

## Features

- **Module 1 — Board Detection & Rectification**: arbitrary-perspective photo →
  800×800 top-down warped board.
- **Module 2 — Square Segmentation & Piece Classification**: rectified board →
  8×8 label grid, 13 classes (6 white + 6 black + empty).
- **Module 3 — FEN Assembly & Engine Analysis**: label grid → FEN string,
  centipawn eval + best move via Stockfish, graceful degraded mode without it.
- **Module 4 — Debug/Visualisation Layer**: every stage dumps annotated
  intermediates to `debug/` via `--debug`; Streamlit demo with editable grid.
- Synthetic board generator + rendered-board dataset importer for testing
  without a physical board.

## Tech Stack

- Python 3.11 or newer, OpenCV, NumPy, PyTorch (classifier only), python-chess,
  Streamlit (demo UI), pytest. Versions are in `requirements.txt`.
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

Rectify one board photo (headless, no GUI required):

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
- `test_app.py` — runs the Streamlit app, uploads a board, expects a FEN.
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
│   ├── notation/   fen.py engine.py
│   └── debug/      overlay.py
├── app/            streamlit_app.py
├── tests/  scripts/  data/raw  data/squares  docs/  debug/
```

Retrain the classifier any time (regenerates weights + confusion matrix):

```bash
python scripts/render_synthetic_squares.py --per-class 300
python src/model/train.py --epochs 20
```

## Demo UI

```bash
streamlit run app/streamlit_app.py
```

Upload a photo → inspect original / rectified / grid stages → fix any square in
the editable 8×8 grid → copy the final FEN + engine eval.

## Diagrams (`docs/`)

`architecture.png`, `usecase.png`, `sequence.png`, `class-diagram.png`
(regenerate with `python scripts/make_diagrams.py`), plus the trained
`confusion_matrix.png`.

## Status

- [x] Phase 0 — 75 image/FEN pairs (`data/raw/`, validated with
  `scripts/validate_fen.py`; rendered-board dataset, see Data Sources below)
- [x] Phase 1 — detection & rectification (classical CV, tested: 15/15 synthetic boards)
- [x] Phase 2 — slicer + 13-class CNN (829 KB, runs on a CPU). It is weak: see
  the honest scores at the top.
- [x] Phase 3 — FEN assembly + Stockfish wrapper (orientation inference with
  user-flip fallback, illegal-position errors via king counts, degraded
  FEN-only mode without binary; `main.py --classify` end-to-end; e2e exact-FEN
  smoke test on synthetic positions).
  Note: `--classify` on bare synthetic boards underperforms (train/serve
  background skew) — retraining on real sliced squares closes it.
- [x] Phase 4 — Streamlit UI (upload, stage views, editable grid, FEN+eval),
  UML/architecture diagrams in `docs/`, debug overlay layer.

## Data Sources

- `scripts/render_synthetic_squares.py` — stylised bootstrap silhouettes.
- `scripts/import_hf_sample.py` — 75 rendered boards from
  [honi05/chess-positions-cv](https://huggingface.co/datasets/honi05/chess-positions-cv)
  (FEN placement in filename); disclosed here and in the report.
- [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f)
  (10,800 real smartphone photos + FEN annotations) recommended for future
  real-photo retraining.

## License

[MIT](LICENSE). The sample boards in `data/raw/` come from
[honi05/chess-positions-cv](https://huggingface.co/datasets/honi05/chess-positions-cv), released under CC0 1.0.
