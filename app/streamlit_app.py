"""Module 4 UI: upload -> the board found and cut out -> editable 8x8 grid ->
final FEN + eval. Run: streamlit run app/streamlit_app.py"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.debug.overlay import draw_checks, draw_grid
from src.notation.engine import analyze
from src.notation.fen import grid_to_fen, maybe_flip, rotate_180
from src.read import NO_BOARD, PictureReader
from src.squares.labels import CLASS_TO_IDX

st.set_page_config(page_title="BoardScan", layout="wide")
st.title("BoardScan — Picture → FEN → Eval")

KINDS = {"Find out for me": None, "Screen or print": False, "Real board": True}
kind = st.radio("What kind of picture?", list(KINDS), horizontal=True)
PIECES = {"empty": "·", "P": "♙ P", "N": "♘ N", "B": "♗ B", "R": "♖ R", "Q": "♕ Q", "K": "♔ K",
          "p": "♟ p", "n": "♞ n", "b": "♝ b", "r": "♜ r", "q": "♛ q", "k": "♚ k"}
uploaded = st.file_uploader("Board picture", type=["jpg", "jpeg", "png"])
side = st.radio("Side to move", ["w", "b"], horizontal=True)
force_flip = st.checkbox("Turn board around")

@st.cache_resource
def get_reader() -> PictureReader:
    # Errors are not caught here: Streamlit would remember them after the file is fixed.
    return PictureReader()


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


if uploaded is not None:
    data = np.frombuffer(uploaded.read(), np.uint8)
    photo = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if photo is None:
        st.error("Could not decode image.")
        st.stop()
    try:
        with st.spinner("Finding and reading the board…"):
            reading = get_reader().read(photo, standing=KINDS[kind])
    except Exception as e:
        st.error(f"Could not read the picture: {e}")
        st.stop()
    if reading is None:
        st.error(NO_BOARD)
        st.stop()
    outlined = photo.copy()
    cv2.polylines(outlined, [np.int32(np.round(reading.corners))], True, (60, 200, 60),
                  max(2, max(photo.shape) // 250), cv2.LINE_AA)

    c1, c2 = st.columns(2)
    c1.image(bgr_to_rgb(outlined), caption="Your picture, with the board found in it", width="stretch")
    to_check = int(reading.check.sum())
    c2.image(bgr_to_rgb(draw_checks(draw_grid(reading.board), reading.grid, reading.check)),
             caption="The board, cut out" + (". Orange: please check, the letter is what the app read"
                                             if to_check else ""), width="stretch")

    st.subheader("1. Check the position (double-click a square to change it)")
    if to_check:
        st.warning(f"Please check {to_check} square{'s' if to_check > 1 else ''}, marked orange in the "
                   "picture above. The app isn't sure about them."
                   + (" This picture is hard to read, so look at the other squares too."
                      if reading.warnings else ""))
    elif reading.warnings:
        st.warning(reading.warnings[0])
    else:
        st.success("The app is sure about every square. It can still be wrong, so take a quick look.")
    pred_grid = reading.grid
    files = [f"{chr(ord('a') + c)}" for c in range(8)]
    # same rows and columns as in the picture above
    df = pd.DataFrame(pred_grid, columns=files, index=[f"row {r + 1}" for r in range(8)])
    pick = st.column_config.SelectboxColumn(options=list(PIECES), format_func=PIECES.get, required=True)
    edited = st.data_editor(df, width="stretch", column_config={
        "_index": st.column_config.TextColumn("", disabled=True)} | {f: pick for f in files})
    # sanitise edits: unknown tokens revert to the prediction
    grid = []
    fixed = 0
    for r in range(8):
        row = []
        for c in range(8):
            cell = str(edited.iat[r, c]).strip()
            if cell not in CLASS_TO_IDX:
                cell = pred_grid[r][c]
                fixed += 1
            row.append(cell)
        grid.append(row)
    if fixed:
        st.warning(f"{fixed} invalid cell(s) reverted to predictions.")
    # Auto-detect guesses first; the checkbox always turns whatever it chose.
    grid, flipped, ambiguous = maybe_flip(grid)
    if force_flip:
        grid = rotate_180(grid)

    st.subheader("2. FEN + evaluation")
    fr = grid_to_fen(grid, side_to_move=side, auto_orient=False)
    if not fr.ok:
        st.error(f"Illegal position: {fr.error}")
        st.stop()
    if flipped and not force_flip:
        st.info("Orientation auto-flipped (white mass on rank 1).")
    if ambiguous and not force_flip:
        st.warning("Orientation ambiguous — check it, and tick the turn-board box if needed.")
    for w in fr.warnings:
        st.warning(w)
    st.code(fr.fen, language=None)  # code block ships a copy button
    er = analyze(fr.fen)
    if er.degraded:
        st.info(er.error)
    elif not er.ok:
        st.error(er.error)
    else:
        mate = f" (mate in {er.mate_in})" if er.mate_in else ""
        st.metric("Eval (White POV)", f"{er.score_cp} cp{mate}")
        st.write(f"Best move: `{er.best_move}` — PV: `{' '.join(er.pv[:6])}`")
else:
    st.info("Upload a picture of a chessboard to start. Nothing at hand? "
            "Try one of the boards in `data/raw/`. Their positions are random, so the app "
            "can't tell which side is White's: tick \"Turn board around\" if needed.")
