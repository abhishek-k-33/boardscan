"""The app: a picture of a chessboard -> a board to check and correct -> FEN + evaluation.
Run: streamlit run app/streamlit_app.py"""
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(64_000_000))  # read when cv2 loads
import chess.svg
import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.board_view import chess_board
from app.position import corrected, describe, valid_picks
from src.notation.engine import analyze
from src.notation.fen import maybe_flip
from src.read import NO_BOARD, PictureReader

KINDS = {"Automatic": None, "Screen": False, "Real board": True}
SIDES = {"White": "w", "Black": "b"}
BELOW = ["White below", "Black below"]
EXAMPLES = {"Try a photo": ROOT / "tests" / "pictures", "Try a screen picture": ROOT / "data" / "raw"}
WOOD = {"square light": "#e8d4b1", "square dark": "#a87850"}
SHOWN = 1000  # longest side of the picture on the page, in pixels

st.set_page_config(page_title="BoardScan", layout="wide")
st.html(f"<style>{(ROOT / 'app' / 'style.css').read_text()}</style>")
state = st.session_state
state.setdefault("picture", None)  # the picture file, as bytes
state.setdefault("problem", "")    # why the last picture could not be used
state.setdefault("uploads", 0)     # a new number gives an empty upload box


@st.cache_resource
def get_reader() -> PictureReader:
    # Errors are not caught here: Streamlit would remember them after the file is fixed.
    return PictureReader()


class UnusablePicture(Exception):
    """The message is for the person using the app"""


def use_picture(data: bytes | None, problem: str = "") -> None:
    state.update(picture=data, problem=problem, readings={}, fixes={}, below={}, done=0,
                 uploads=state.uploads + 1)


def read_picture(kind: str) -> dict:
    """Read the picture once for each kind, not again after every click"""
    if kind not in state.readings:
        try:
            photo = cv2.imdecode(np.frombuffer(state.picture, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:  # an empty file, or far too many pixels
            photo = None
        if photo is None:
            raise UnusablePicture("This file is not a picture the app can open.")
        reading = get_reader().read(photo, standing=KINDS[kind])
        if reading is None:
            raise UnusablePicture(NO_BOARD)
        state.readings[kind] = {"reading": reading, "shown": outlined(photo, reading.corners)}
    return state.readings[kind]


def try_to_read(kind: str) -> tuple[dict | None, str]:
    """-> the reading, or None and the reason in words"""
    try:
        with st.spinner("Finding and reading the board…"):
            return read_picture(kind), ""
    except UnusablePicture as error:
        return None, str(error)
    except Exception:
        logging.getLogger("boardscan").exception("Reading the picture failed")
        return None, "Something went wrong while reading the picture. The terminal shows the details."


def outlined(photo: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The part of the picture around the board, with the board marked, turned the same way as
    the board beside it"""
    low, high = corners.min(0), corners.max(0)
    around = 0.15 * (high - low).max()
    x0, y0 = np.maximum(low - around, 0).astype(int)
    x1, y1 = np.ceil(high + around).astype(int)
    part = photo[y0:y1, x0:x1]
    scale = min(1, SHOWN / max(part.shape))
    small = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.polylines(small, [np.int32(np.round((corners - (x0, y0)) * scale))], True, (44, 160, 245),
                  max(2, max(small.shape) // 200), cv2.LINE_AA)
    right = corners[1] - corners[0]  # along the board's top edge
    quarter_turns = round(np.degrees(np.arctan2(right[1], right[0])) / 90)
    return cv2.cvtColor(np.ascontiguousarray(np.rot90(small, quarter_turns)), cv2.COLOR_BGR2RGB)


def evaluate(fen: str):
    """Good results are remembered, so changing back and forth is quick"""
    known = state.setdefault("evaluations", {})
    if fen not in known:
        result = analyze(fen)
        if not result.ok or result.degraded:
            return result
        known[fen] = result
    return known[fen]


def start_page() -> None:
    with st.container(key="start"):
        with st.container(key="words"):
            st.header("Turn a picture of a chessboard into a position", anchor=False)
            st.write("Use a photo of a real board or a screenshot. You get the position as a FEN, "
                     "the text that chess programs read, and Stockfish's evaluation.")
            if state.problem:
                st.error(state.problem)
            file = st.file_uploader("Your picture, with the whole board in it", type=["jpg", "jpeg", "png"],
                                    key=f"upload-{state.uploads}")
            st.caption("Your picture is only used to read the board. The app doesn't save it.")
            with st.container(horizontal=True):
                for label, folder in EXAMPLES.items():
                    example = next(iter(sorted(folder.glob("*.jpg"))), None)
                    if example and st.button(label):
                        use_picture(example.read_bytes())
                        st.rerun()
        with st.container(key="cover"):  # only decoration, hidden on small screens
            st.image(chess.svg.board(chess.Board(), coordinates=False, colors=WOOD), width="stretch")
    if file is not None:
        use_picture(file.getvalue())
        st.rerun()


def result_page() -> None:
    # The settings stand below the board on a phone, but their values are needed first
    kind = state.get("kind") or "Automatic"
    found, problem = try_to_read(kind)
    if found is None:
        if not state.readings:
            use_picture(None, problem)
            st.rerun()
        # Another kind did work: go back to it, with all its corrections
        kind = state.kind = next(reversed(state.readings))
        found = state.readings[kind]
        st.error(problem)
    name = f"{state.uploads}-{kind}"
    reading, fixes = found["reading"], state.fixes.setdefault(kind, {})
    _, flipped, unsure_direction = maybe_flip(reading.grid)

    with st.container(key="desk"):
        with st.container(key="photo"):
            st.image(found["shown"], width="stretch")
            st.write("Real board, found in your photo" if reading.standing
                     else "Board from a screen or a page, found in your picture")
        with st.container(key="settings"):
            side = st.segmented_control("Who moves next?", list(SIDES), default="White", required=True,
                                        key=f"side-{state.uploads}")
            # Kept apart from the widget: Streamlit forgets a widget that isn't on the page
            state.setdefault(f"below-{name}", state.below.get(kind, BELOW[flipped]))
            below = st.segmented_control("Board direction", BELOW, required=True, key=f"below-{name}")
            state.below[kind] = below
            if unsure_direction:
                st.write("The app can't tell for sure who sits below. Please check the direction.")
            state.setdefault("kind", kind)
            st.segmented_control("Kind of picture", list(KINDS), required=True, key="kind")
        with st.container(key="board"):
            grid = corrected(reading.grid, fixes)
            check = [[bool(reading.check[r, c]) and (r, c) not in fixes for c in range(8)] for r in range(8)]
            white_below = below == BELOW[0]
            page = describe(grid, sum(map(sum, check)), int(reading.check.sum()), bool(reading.warnings),
                            white_below, SIDES[side], evaluate)

            def on_pick() -> None:
                for number, square, piece in valid_picks(state[f"board-{name}"].pick):
                    fixes[square] = piece
                    state.done = max(state.done, number)

            chess_board(grid, check, white_below, page, state.done, f"board-{name}", on_pick)


with st.container(key="top", horizontal=True, horizontal_alignment="distribute"):
    st.title("BoardScan", anchor=False)
    if state.picture is not None:
        st.button("New picture", type="primary", on_click=use_picture, args=(None,))
if state.picture is None:
    start_page()
else:
    result_page()
