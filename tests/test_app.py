"""Run the real Streamlit app: upload a board, get a FEN, no crash."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("kind", ["Screenshot", "Photo"])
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
