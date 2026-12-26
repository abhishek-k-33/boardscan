"""The clickable chessboard: a small web component. Its page parts are in app/board/."""
from pathlib import Path

import chess.svg
import streamlit as st

PARTS = Path(__file__).resolve().parent / "board"


def chess_board(grid: list[list[str]], check: list[list[bool]], white_below: bool, page: dict,
                done: int, key: str, on_pick) -> None:
    """Show the board. on_pick is called after a click on a piece; st.session_state[key].pick then
    lists every choice that isn't confirmed yet: {"id", "row", "column", "piece"}, counted as in
    the picture. done is the highest id that has been dealt with."""
    mount = st.components.v2.component(
        "boardscan_board", html='<div class="root"></div>',
        css=(PARTS / "board.css").read_text(), js=(PARTS / "board.js").read_text())
    mount(key=key, on_pick_change=on_pick,
          data={"grid": grid, "check": check, "whiteBelow": white_below, "page": page, "done": done,
                "pieces": chess.svg.PIECES})
