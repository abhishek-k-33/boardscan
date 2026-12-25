# Models

| File | Reads | Licence |
|---|---|---|
| `piece_cnn.pt` | the first version, weak; the app no longer uses it | MIT |
| `photo_reader.onnx` | real pieces in a photo, once the four corners are known | **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): no commercial use**, see below |
| `screenshot_reader.onnx` | flat pieces (screens, print) on a board that is cut out | trained on the artwork below, see the note |
| `board_finder.onnx` | nothing: it finds the board in any picture | **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): no commercial use**, see below |

## How `screenshot_reader.onnx` was trained

On boards drawn by `src/screenshots/draw.py`, on a laptop CPU, in three rounds. Each round
started from the weights of the one before. Between rounds the board generator was
improved, after looking at mistakes on the TUNE styles and on the boards in `data/raw/`.

| Round | Steps | `--lr` | New in this round |
|---|---|---|---|
| 1 | 1500 (stopped early, planned 3000) | 3e-3 | 14 Lichess styles |
| 2 | 2700 | 2e-3 | 4 more styles, invented piece sets |
| 3 | 2700 | 2e-3 | speckled squares, blocky knights, vivid "black" pieces |

The generator from rounds 1 and 2 was not kept, so this exact file can't be made again.
To train a new model with the current generator:

```bash
pip install -r requirements-train.txt
python scripts/get_piece_art.py
python scripts/train_screenshots.py                       # --start <old last.pt> continues from older weights
```

## How `board_finder.onnx` was trained

In two rounds on a laptop CPU: 3,000 steps (45 minutes), then 1,000 more steps that added the
3D pictures, because the finder took a wooden 3D board for a flat one. Three kinds of pictures:

- **Drawn web pages** and tilted "photos" of them (`src/finder/page.py`), with the piece
  artwork listed below.
- **1,442 real photos** from [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f)
  (Chess Recognition Dataset, 4TU.ResearchData), licence
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The photos were
  changed for training: shrunk, turned, recoloured, some with another background. Because of
  that licence this model is shared under the same terms.
- **400 3D pictures** (second round only) by Georg Wölflein and Ognjen Arandjelović,
  [osf.io/xf3ka](https://osf.io/xf3ka/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
  changed in the same way. 88 others were kept out, to check the result.

```bash
pip install -r requirements-train.txt
python scripts/get_piece_art.py
python scripts/shrink_photos.py     # says which files to download first (4.7 GB)
python scripts/prepare_rendered.py  # the 3D pictures; says which files to download first
python scripts/train_finder.py --steps 3000
python scripts/train_finder.py --start <last.pt of round 1> --steps 1000 --lr 1.5e-3
python scripts/score_finder.py --val
```

The script now always mixes in 3D pictures. Round 1 was trained before that, so this exact file
can't be made again.

## How `photo_reader.onnx` was trained

3,000 steps on a laptop CPU (51 minutes). Each step looks at 8 photos and 16 squares from
each. A quarter of the photos are the 3D pictures above, the rest are the 1,442 ChessReD
training photos. The photos were changed for training: other light, other colours, some
mirrored, corners moved a little.

```bash
pip install -r requirements-train.txt
python scripts/shrink_photos.py
python scripts/prepare_rendered.py
python scripts/train_photos.py --steps 3000
python scripts/score_photos.py --set val
```

## Piece artwork used for training

The artwork is not in this repo; `scripts/get_piece_art.py` downloads it from fixed
commits. For training the pieces were changed: recoloured, stretched, bent, mirrored.

| Style | Author | Licence |
|---|---|---|
| cburnett | Colin M.L. Burnett | GPLv2+ |
| merida | Armando Hernandez Marroquin | GPLv2+ |
| mpchess | Maxime Chupin | GPLv3+ |
| pirouetti | pirouetti | AGPLv3+ |
| pixel | therealqtpi | AGPLv3+ |
| chessnut | Alexis Luengas | Apache 2.0 |
| fantasy, spatial, celtic, eyes | [Maurizio Monge](https://github.com/maurimo/chess-art) | MIT |
| rhosgfx | [RhosGFX](https://rhosgfx.itch.io/) | CC0 1.0 |
| firi | [James Faure](https://github.com/jfaure/Firi-pieceset) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| totoy | Kosal Sen | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| papercut | [Nikolay Anzarov](https://nikoichu.itch.io/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| kiwen-suwi | [neverRare](https://github.com/neverRare) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| mindthecheck, mindthecheck-staunton | Massimo Quagliani ([MindTheCheck](https://www.mindthecheck.com)) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| metaltops | [PyChess](https://github.com/pychess/pychess) project | GPL |

**Note:** the code in this repo is MIT. Whether a trained model inherits the licences of
the pictures it learned from is not settled law, so we make no promise that this model
file is plain MIT.

The styles used for tuning and testing are CC BY-NC-SA. They were only used to measure,
never to train.
