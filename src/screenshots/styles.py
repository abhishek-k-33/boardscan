"""Which piece styles we use, and for what.

Training uses only styles with an open licence (GPL/AGPL, MIT, Apache, CC0, CC BY, CC BY-SA).
Styles under non-commercial licences are used only to test. The model never sees
them, so the test shows how it copes with a style it doesn't know. TUNE and
TEST were fixed before the first training run. Most styles come from Lichess; authors
and licences are in its COPYING.md; those used for training are credited in
models/README.md.

Not used: letter, shapes, mono, disguised (not pictures of pieces), horsey and
anarcandy (jokes), and styles with no clear or a restrictive licence (alpha, chess7,
companion, governor, kosal, leipzig, reillycraig, riohacha, shahi-ivory-brown).
"""
LILA = ("https://github.com/lichess-org/lila.git", "f3f61203e7843c2c7ede71f48a130f0caa808b3c")
MTC = ("https://github.com/maxqua72/mtc-pieces.git", "0e94ea48db99012a4055a7c34b268e82d9df47aa")
MONGE = ("https://github.com/maurimo/chess-art.git", "18baed27e8a2a721f1d60e7e27452166b3e20c1b")
PYCHESS = ("https://github.com/pychess/pychess.git", "56ca197e217c9b5fcfc09a7fbf8713920c3b57a3")

# Added after the first run failed on side-view styles in TUNE (TEST was not looked at).
# Same rule: open licences only (CC BY-SA, CC BY-SA, MIT, GPL, in this order).
EXTRA_TRAIN = ("mindthecheck", "mindthecheck-staunton", "eyes", "metaltops")

TRAIN = ("cburnett", "merida", "pirouetti", "pixel", "mpchess", "chessnut", "fantasy",
         "spatial", "celtic", "rhosgfx", "firi", "totoy", "papercut", "kiwen-suwi") + EXTRA_TRAIN
TUNE = ("california", "fresca", "gioco", "cooke", "xkcd")
TEST = ("caliente", "maestro", "cardinal", "icpieces", "tatiana", "staunty",
        "dubrovny", "monarchy", "minimal-warmth", "chessboart")
