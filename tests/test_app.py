"""Run the real Streamlit app: upload a board, get a FEN, no crash."""
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("kind", ["Find out for me", "Screen or print"])
def test_upload_gives_a_fen(kind):
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception and len(app.file_uploader) == 1
    board = (ROOT / "data" / "raw" / "002.jpg").read_bytes()
    app.radio[0].set_value(kind)
    app.file_uploader[0].set_value(("002.jpg", board, "image/jpeg"))
    app.run()
    assert not app.exception
    assert app.code[0].value.count("/") == 7

    # The checkbox must turn the board even when auto-detect already turned it.
    before = app.code[0].value.split()[0]
    app.checkbox[0].check().run()
    assert not app.exception
    assert app.code[0].value.split()[0] == before[::-1]


def test_old_reader_for_real_boards_comes_with_a_warning():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    app.radio[0].set_value("Real board")
    app.file_uploader[0].set_value(("002.jpg", (ROOT / "data/raw/002.jpg").read_bytes(), "image/jpeg"))
    app.run()
    assert not app.exception
    assert any("often wrong" in w.value for w in app.warning)


def test_a_picture_without_a_board_gives_a_clear_message():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    grey = cv2.imencode(".png", np.full((300, 400, 3), 128, np.uint8))[1].tobytes()
    app.file_uploader[0].set_value(("grey.png", grey, "image/png"))
    app.run()
    assert not app.exception and not app.code
    assert "No chessboard found" in app.error[0].value
