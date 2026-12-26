# Working on BoardScan

Back to the [README](../README.md). The plan and its milestones are in [PLAN.md](../PLAN.md).

## Where things are

| Folder | What is in it |
|---|---|
| `src/read.py` | The whole way from a picture to 64 squares. Start reading here. |
| `src/finder/` | Finds the board's four corners |
| `src/screenshots/` | Reads flat pieces: screens and printed diagrams |
| `src/photos/` | Reads real pieces |
| `src/notation/` | Squares to FEN, and Stockfish |
| `src/detection/`, `src/squares/`, `src/model/` | The first version (a course project). The app no longer uses it. |
| `app/` | The app. `position.py` decides what the page says, `board/` draws the clickable board, `static/` holds the fonts |
| `models/` | The trained models, with credits and training steps in [models/README.md](../models/README.md) |
| `scripts/` | Training, drawing pictures and measuring |
| `config.py` | All settings in one place |

## Tests

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux without a graphics card: saves several GB
pip install -r requirements.txt
pytest
```

Stockfish has to be installed, otherwise the tests that need it are skipped. GitHub runs all tests
for every pull request.

| Test file | What it checks |
|---|---|
| `test_app.py` | The real app: uploads, corrections, settings, error messages |
| `test_read.py`, `test_finder.py` | Finding boards, exact corners, "no board" answers, flat or real pieces |
| `test_photos.py`, `test_screenshots.py` | The two piece readers, chess rules, warnings |
| `test_fen.py`, `test_pipeline.py` | FEN, board direction, impossible positions, a real Stockfish |
| `test_score.py` | Empty squares can't hide wrong pieces in the scores |
| `test_rectify.py`, `test_squares.py` | The first version |

## Measuring

The scripts are named in [RESULTS.md](RESULTS.md) next to each result. The test photos are not in
this repo, because of their size and licences.

## The online demo

<https://boardscan.streamlit.app> runs for free on [Streamlit Community Cloud](https://share.streamlit.io/). To set
it up again, choose this repo, the branch
`master` and the file `app/streamlit_app.py`. The host installs `app/requirements.txt` (without PyTorch, which
the app doesn't need) and Stockfish from `packages.txt`. Every merge into `master` updates the demo.

## The first version

It found the board with classic computer vision (Canny edges, Hough lines, a homography) and read
each square with a small network. To see its steps as pictures in `debug/`:

```bash
python main.py --input data/raw/001.jpg --output debug/warped.png --debug
```

The report and diagrams of that version are in this folder: `BoardScan_Report.pdf`,
`architecture.png`, `usecase.png`, `sequence.png`, `class-diagram.png`. They don't describe the new one.

## Where the data comes from

- `scripts/render_synthetic_squares.py` — stylised bootstrap silhouettes.
- `scripts/import_hf_sample.py` — 75 rendered boards from
  [honi05/chess-positions-cv](https://huggingface.co/datasets/honi05/chess-positions-cv)
  (FEN placement in filename); disclosed here and in the report.
- Piece artwork for the screenshot reader: 33 styles, mostly from
  [Lichess](https://github.com/lichess-org/lila). Authors and licences of those used for
  training are in [models/README.md](../models/README.md).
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
