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

In three rounds on a laptop CPU: 3,000 steps, then 1,000 more that added the 3D pictures
(the finder took a wooden 3D board for a flat one), then 2,000 more that added our own made-up
chess sets (it failed on real boards it didn't know). Four kinds of pictures:

- **Drawn web pages** and tilted "photos" of them (`src/finder/page.py`), with the piece
  artwork listed below.
- **1,442 real photos** from [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f)
  (Chess Recognition Dataset, 4TU.ResearchData), licence
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The photos were
  changed for training: shrunk, turned, recoloured, some with another background. Because of
  that licence this model is shared under the same terms.
- **400 3D pictures** (from the second round on) by Georg Wölflein and Ognjen Arandjelović,
  [osf.io/xf3ka](https://osf.io/xf3ka/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
  changed in the same way. 88 others were kept out, to check the result.
- **2,900 pictures of made-up chess sets** (third round), drawn by us, see below. 100 others
  were kept out, to check the result.

```bash
pip install -r requirements-train.txt
python scripts/get_piece_art.py
python scripts/shrink_photos.py     # says which files to download first (4.7 GB)
python scripts/prepare_rendered.py  # the 3D pictures; says which files to download first
python scripts/train_finder.py --steps 3000
python scripts/train_finder.py --start <last.pt of round 1> --steps 1000 --lr 1.5e-3
python scripts/train_finder.py --start <last.pt of round 2> --steps 2000 --lr 1.5e-3
python scripts/score_finder.py --val
```

The script now always mixes in all kinds of pictures. Rounds 1 and 2 were trained before that,
so this exact file can't be made again.

## How `photo_reader.onnx` was trained

With **transfer learning**: it starts from MobileNetV3-Large, a small network that was already
trained on more than a million everyday photos (ImageNet). The weights (`IMAGENET1K_V2`) come
from [torchvision](https://github.com/pytorch/vision) (BSD 3-Clause). Only the last layers are
new. Then we trained the whole network on chess pieces: 2,500 steps on a laptop CPU, about two
hours, the ImageNet part at a lower learning speed.

Each step looks at 8 photos and 16 squares from each: 60% of the photos show our made-up chess
sets, 30% are the 1,442 ChessReD training photos, and 10% are the 3D pictures above. They were
changed for training: other light, other colours, some mirrored, corners moved a little.

```bash
# take torchvision from the same place as torch, or the two may not fit together
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-train.txt
python scripts/shrink_photos.py
python scripts/prepare_rendered.py
python scripts/train_photos.py --steps 2500 --lr 1.5e-3
python scripts/score_photos.py --set val
```

## The made-up chess sets

`scripts/draw_3d_boards.py` draws them with [Blender](https://www.blender.org/). Every picture
has other pieces, another board, table, light and camera. The surfaces, the lights and one
scanned chess set are from [Poly Haven](https://polyhaven.com/) (CC0). The pictures are not in
this repo. To make them:

```bash
python scripts/draw_positions.py
python scripts/get_3d_material.py
# in an environment of its own, with Python 3.13 and: pip install bpy==5.3.1
python scripts/draw_3d_boards.py --first 100 --count 3000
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
