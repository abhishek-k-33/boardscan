"""Run the real Streamlit app: upload a board, get a FEN, no crash."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.position import corrected, describe, valid_pick, white_share
from src.notation.engine import EngineResult

ROOT = Path(__file__).resolve().parent.parent
START = [list("rnbqkbnr"), list("pppppppp"), *[["empty"] * 8 for _ in range(4)],
         list("PPPPPPPP"), list("RNBQKBNR")]


def open_app(name: str, data: bytes) -> AppTest:
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception and len(app.file_uploader) == 1
    app.file_uploader[0].set_value((name, data, "image/jpeg")).run()
    assert not app.exception
    return app


def shown(app: AppTest) -> dict:
    """What Python sent to the board on the page"""
    assert not app.exception and not app.error
    (board,) = app.get("bidi_component")
    return json.loads(board.proto.json)


def control(app: AppTest, label: str):
    return next(c for c in app.button_group if c.label == label)


@pytest.mark.parametrize("kind", ["Automatic", "Screen"])
def test_upload_gives_a_fen(kind):
    app = open_app("002.jpg", (ROOT / "data" / "raw" / "002.jpg").read_bytes())
    control(app, "Kind of picture").set_value(kind).run()
    before = shown(app)
    assert before["page"]["fen"].count("/") == 7

    # Changing the direction turns the position, and the picture on the page stays as it is
    direction = control(app, "Board direction")
    other = "Black below" if before["whiteBelow"] else "White below"
    direction.set_value(other).run()
    after = shown(app)
    assert after["grid"] == before["grid"] and after["whiteBelow"] != before["whiteBelow"]
    assert after["page"]["fen"].split()[0] == before["page"]["fen"].split()[0][::-1]

    control(app, "Who moves next?").set_value("Black").run()
    assert shown(app)["page"]["fen"].split()[1] == "b"


def test_real_pieces_give_a_fen_and_new_picture_starts_again():
    picture = sorted((ROOT / "tests" / "pictures").glob("*.jpg"))[0]
    app = open_app(picture.name, picture.read_bytes())
    assert shown(app)["page"]["fen"].count("/") == 7
    next(b for b in app.button if b.label == "New picture").click().run()
    assert not app.exception and len(app.file_uploader) == 1 and not app.get("bidi_component")


def test_a_correction_changes_the_position_and_removes_the_mark(monkeypatch):
    import src.read
    monkeypatch.setattr(src.read, "CHECK_BELOW", 1.1)  # marks every square
    app = open_app("002.jpg", (ROOT / "data" / "raw" / "002.jpg").read_bytes())
    before = shown(app)
    assert before["page"]["left"] == 64 and all(map(all, before["check"]))
    new = "empty" if before["grid"][3][4] != "empty" else "N"
    app.session_state["fixes"] = {"Automatic": {(3, 4): new}}
    app.run()
    after = shown(app)
    assert after["grid"][3][4] == new and not after["check"][3][4]
    assert after["page"]["left"] == 63 and after["page"]["fen"] != before["page"]["fen"]


@pytest.mark.parametrize("name,data", [
    ("grey.png", cv2.imencode(".png", np.full((300, 400, 3), 128, np.uint8))[1].tobytes()),
    ("broken.jpg", b"not a picture")])
def test_a_picture_that_cannot_be_used_gives_a_clear_message(name, data):
    app = open_app(name, data)
    assert not app.get("bidi_component") and len(app.file_uploader) == 1
    assert ("No chessboard found" if name == "grey.png" else "not a picture") in app.error[0].value


@pytest.mark.parametrize("label", ["Try a photo", "Try a screen picture"])
def test_the_examples_work(label):
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    next(b for b in app.button if b.label == label).click().run()
    assert shown(app)["page"]["fen"]


def test_the_page_says_what_to_check():
    good = lambda fen: EngineResult(ok=True, score_cp=80, pv=["e2e4"], pv_san=["e4", "e5"])
    page = lambda left, marked, hard=False: describe(START, left, marked, hard, True, "w", good)
    assert page(3, 5)["title"] == "Check the orange squares" and "still change" in page(3, 5)["hint"]
    assert page(0, 5)["title"] == "All orange squares are checked"
    assert "sure about every square" in page(0, 0)["note"]
    assert "hard to read" in page(0, 0, hard=True)["note"]
    assert (page(0, 0)["verdict"], page(0, 0)["best"], page(0, 0)["then"]) == (
        "White is better by 0.8 pawns", "e4", "e5")


def test_impossible_positions_are_explained():
    two = corrected(START, {(4, 4): "K"})
    assert "more than one king" in describe(two, 0, 0, False, True, "w")["hint"]
    none = describe(corrected(START, {(7, 4): "empty"}), 0, 0, False, True, "w")
    assert none["verdict"] == "This position is not possible" and "king is missing" in none["hint"]
    assert none["share"] is None and none["fen"]  # the FEN can still be copied


def test_without_stockfish_there_is_still_a_fen():
    absent = lambda fen: EngineResult(ok=True, degraded=True, error="Stockfish is not installed")
    page = describe(START, 0, 0, False, True, "w", absent)
    assert page["fen"] and page["verdict"] == "No evaluation" and page["share"] is None


def test_the_bar():
    assert white_share(EngineResult(ok=True, score_cp=0)) == 0.5
    assert 0.5 < white_share(EngineResult(ok=True, score_cp=100)) < white_share(EngineResult(ok=True, score_cp=900)) < 1
    assert white_share(EngineResult(ok=True, mate_in=3)) == 1 and white_share(EngineResult(ok=True, mate_in=-1)) == 0


def test_only_real_squares_and_pieces_are_accepted():
    assert valid_pick({"row": 0, "column": 7, "piece": "q"}) == ((0, 7), "q")
    for bad in (None, {}, {"row": 8, "column": 0, "piece": "q"}, {"row": 0, "column": 0, "piece": "x"},
                {"row": 0, "column": 0, "piece": ["q"]}, {"row": "0", "column": 0, "piece": "q"}):
        assert valid_pick(bad) is None
