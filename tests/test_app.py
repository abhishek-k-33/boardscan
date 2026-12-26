"""Run the real Streamlit app: upload a board, get a FEN, no crash."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.components.v2.bidi_component.main import _make_trigger_id
from streamlit.proto.WidgetStates_pb2 import WidgetState
from streamlit.testing.v1 import AppTest

from app.position import corrected, describe, valid_picks, white_share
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


def click(app: AppTest, *picks: tuple[int, int, int, str]) -> dict:
    """Send choices (id, row, column, piece) as the browser does. Streamlit has no public way."""
    (board,) = app.get("bidi_component")
    states = app._tree.get_widget_states()
    states.widgets.append(WidgetState(
        id=_make_trigger_id(board.proto.id, "events"),
        json_trigger_value=json.dumps({"event": "pick", "value": [
            {"id": i, "row": r, "column": c, "piece": piece} for i, r, c, piece in picks]})))
    app._run(states)
    return shown(app)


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


def test_corrections_change_the_position_and_remove_the_marks(monkeypatch):
    import src.read
    monkeypatch.setattr(src.read, "CHECK_BELOW", 1.1)  # marks every square
    app = open_app("002.jpg", (ROOT / "data" / "raw" / "002.jpg").read_bytes())
    before = shown(app)
    assert before["page"]["left"] == 64 and all(map(all, before["check"])) and before["done"] == 0
    # Two choices in one message: the second was made while the first was still being worked on
    after = click(app, (5, 3, 4, "N"), (6, 3, 5, "empty"))
    assert after["grid"][3][4:6] == ["N", "empty"] and not any(after["check"][3][4:6])
    assert after["page"]["left"] == 62 and after["done"] == 6
    assert after["page"]["fen"] != before["page"]["fen"]


def test_correcting_a_piece_never_turns_the_board():
    app = open_app("002.jpg", (ROOT / "data" / "raw" / "002.jpg").read_bytes())
    before = shown(app)["whiteBelow"]
    top, low = ("P", "p") if before else ("p", "P")  # makes it look like the other way round
    after = click(app, *[(i, r, i % 8, piece) for i, (r, piece) in
                         enumerate([(1, top)] * 8 + [(6, low)] * 8, start=1)])
    assert after["whiteBelow"] == before


def test_changing_the_kind_keeps_the_settings_and_corrections():
    app = open_app("002.jpg", (ROOT / "data" / "raw" / "002.jpg").read_bytes())
    turned = "Black below" if shown(app)["whiteBelow"] else "White below"
    control(app, "Board direction").set_value(turned).run()
    control(app, "Who moves next?").set_value("Black").run()
    before = click(app, (1, 3, 4, "N"))
    control(app, "Kind of picture").set_value("Screen").run()
    assert shown(app)["page"]["fen"].split()[1] == "b"
    control(app, "Kind of picture").set_value("Automatic").run()
    assert shown(app) == before


def test_a_kind_that_fails_does_not_throw_the_work_away(monkeypatch):
    import src.read
    app = open_app("002.jpg", (ROOT / "data" / "raw" / "002.jpg").read_bytes())
    before = click(app, (1, 3, 4, "N"))

    def broken(*args, **kwargs):
        raise RuntimeError("no model")
    monkeypatch.setattr(src.read.PictureReader, "read", broken)
    control(app, "Kind of picture").set_value("Real board").run()
    assert not app.exception and "Something went wrong" in app.error[0].value
    assert control(app, "Kind of picture").value == "Automatic"
    app.run()  # the message goes away, the work is still there
    assert shown(app) == before


@pytest.mark.parametrize("name,data", [
    ("grey.png", cv2.imencode(".png", np.full((300, 400, 3), 128, np.uint8))[1].tobytes()),
    ("broken.jpg", b"not a picture"), ("empty.jpg", b"")])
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


def test_a_question_does_not_get_a_full_stop():
    grid = [["empty"] * 8 for _ in range(8)]
    grid[0][4], grid[6][4], grid[7][4] = "k", "R", "K"
    assert describe(grid, 0, 0, False, True, "w")["hint"].endswith("Is it Black's move?")


def test_without_stockfish_there_is_still_a_fen():
    absent = lambda fen: EngineResult(ok=True, degraded=True, error="Stockfish is not installed")
    page = describe(START, 0, 0, False, True, "w", absent)
    assert page["fen"] and page["verdict"] == "No evaluation" and page["share"] is None


def test_the_bar():
    assert white_share(EngineResult(ok=True, score_cp=0)) == 0.5
    assert 0.5 < white_share(EngineResult(ok=True, score_cp=100)) < white_share(EngineResult(ok=True, score_cp=900)) < 1
    assert white_share(EngineResult(ok=True, mate_in=3)) == 1 and white_share(EngineResult(ok=True, mate_in=-1)) == 0


def test_only_real_squares_and_pieces_are_accepted():
    good = {"id": 3, "row": 0, "column": 7, "piece": "q"}
    bad = [None, {}, good | {"row": 8}, good | {"piece": "x"}, good | {"piece": ["q"]},
           good | {"row": "0"}, good | {"column": True}, good | {"id": None}]
    assert valid_picks([*bad, good]) == [(3, (0, 7), "q")]
    assert valid_picks(None) == valid_picks("abc") == []
