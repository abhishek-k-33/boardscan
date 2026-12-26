# How good is BoardScan?

Every number here comes from a script in this repo, unless the text says otherwise.
Back to the [README](../README.md).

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
