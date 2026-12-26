# BoardScan

BoardScan turns a picture of a chessboard into the position, and tells you who is winning. It reads
screenshots, chess diagrams and photos of a real board.

**[Try it online](https://boardscan.streamlit.app)**, nothing to install. If it is asleep, wake it with the button and wait a moment.

![The app: a photo of a chessboard on the left, the position it read on the right with two squares marked in orange](docs/app.png)

1. Give it a picture.
2. It finds the board and reads all 64 squares. Squares it isn't sure about are **orange**.
3. Click a square to fix it.
4. Copy the position as a FEN (the text that chess programs read), or look at Stockfish's best move.

## How good is it?

| Pictures never used for training | Pieces right | Whole boards right | Whole boards right after checking the orange squares |
|---|---|---|---|
| Real photos, the chess set it learned from (306) | **99.7%** | 293 of 306 | **306 of 306** |
| Real photos, another chess set (226) | 89.6% | 97 of 226 | **208 of 226** |
| Screenshots from the Chess.com phone app (16) | 100% | 16 of 16 | |
| Drawn boards, 10 unknown piece styles (1,000), board already cut out | 99.1% | 872 of 1,000 | not measured |

- **Other chess sets are harder.** In a third group of photos only 61% of the pieces were right. Unusual sets can be worse.
- The orange marks don't catch every mistake, so take a quick look at the other squares too.
- One picture can't show who moves next or whether castling is still allowed. You choose the first; check the second.
- The 16 screenshots are a small test: three games in one piece style.

All tests, how they were done and their weak spots are in [docs/RESULTS.md](docs/RESULTS.md).

## Run it on your computer

You need Python 3.11 or newer. [Stockfish](https://stockfishchess.org/download/) is optional: without it you get
the position but no evaluation.

```bash
git clone https://github.com/abhishek-k-33/boardscan.git
cd boardscan
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

No picture at hand? The start page has two examples. It also works without the app:

```bash
python main.py --input my_picture.png --classify --output board.png
```

## How it works

1. **Find the board.** A small neural network marks the four corners and says whether the pieces are flat or
   real. The corners are then moved onto the exact points where four squares meet.
2. **Read the pieces.** One network reads flat pieces and looks at the whole board at once. Another reads real
   pieces, one square at a time. It works out where the camera was, so a tall king isn't cut off.
3. **Use the rules of chess.** Each side has one king, and pawns can't stand on the first or last rank.
4. **Ask Stockfish** for the best move and who is better.

The three models run on a normal computer without a graphics card. They learned from real photos, from
boards drawn by a program, and from made-up 3D chess sets.

More for developers: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) (code, tests, data) and
[models/README.md](models/README.md) (training).

## Licence

The code is [MIT](LICENSE). The models have their own terms, see [models/README.md](models/README.md):
`board_finder.onnx` and `photo_reader.onnx` learned from ChessReD photos and are **CC BY-NC-SA 4.0, so no
commercial use**. The fonts in `app/static/` are under the SIL Open Font License. The chessboard in the picture above
is from a [dataset](https://osf.io/xf3ka/) by Georg Wölflein and Ognjen Arandjelović (CC BY 4.0).
