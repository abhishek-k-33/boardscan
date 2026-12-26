"""What the board on the page shows: the reading, the corrections and the evaluation"""
import math

from src.notation.engine import EngineResult, analyze
from src.notation.fen import grid_to_fen, rotate_180

LOOK_AGAIN = "The app is sure about every square. It can still be wrong, so take a quick look."
HARD = "This picture is hard to read, so look at the other squares too."
TWO_KINGS = "One side has more than one king. Click the wrong one to change it."


def corrected(read: list[list[str]], fixes: dict[tuple[int, int], str]) -> list[list[str]]:
    return [[fixes.get((r, c), piece) for c, piece in enumerate(row)] for r, row in enumerate(read)]


def valid_picks(sent) -> list[tuple[int, tuple[int, int], str]]:
    """What the browser sent, as (id, square, piece). Anything that isn't a choice is left out."""
    picks = []
    for pick in sent if isinstance(sent, list) else []:
        try:
            number, r, c, piece = pick["id"], pick["row"], pick["column"], pick["piece"]
        except (TypeError, KeyError):
            continue
        whole = all(type(n) is int for n in (number, r, c))
        if whole and 0 <= r < 8 and 0 <= c < 8 and piece in ["empty", *"PNBRQKpnbrqk"]:
            picks.append((number, (r, c), piece))
    return picks


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + ("" if text.endswith((".", "?", "!")) else ".")


def white_share(result: EngineResult) -> float | None:
    """How much of the bar is white, 0 to 1. The curve is the one Lichess uses."""
    if result.mate_in:
        return 1.0 if result.mate_in > 0 else 0.0
    if result.score_cp is None:
        return None
    return 1 / (1 + math.exp(-0.00368208 * max(-2000, min(2000, result.score_cp))))


def describe(grid: list[list[str]], left: int, marked: int, hard: bool, white_below: bool,
             side: str, evaluate=analyze) -> dict:
    """Everything the page writes around the board.

    grid: as seen in the picture. left: orange squares nobody has checked yet, out of marked."""
    if left:
        title, note = "Check the orange squares", HARD if hard else ""
    elif marked:
        title, note = "All orange squares are checked", HARD if hard else ""
    else:
        title, note = "Compare it with your picture", HARD if hard else LOOK_AGAIN
    page = {"title": title, "note": note, "left": left, "fen": "", "verdict": "", "best": "", "then": "",
            "hint": "This can still change while squares are orange." if left else "", "share": None}

    fen = grid_to_fen(grid if white_below else rotate_180(grid), side_to_move=side, auto_orient=False)
    if not fen.ok:
        kings = [sum(row.count(k) for row in grid) for k in "Kk"]
        return page | {"verdict": "This position is not possible",
                       "hint": TWO_KINGS if max(kings) > 1 else fen.error}
    page["fen"] = fen.fen
    result = evaluate(fen.fen)
    if not result.ok or result.degraded:
        headline, _, reason = result.error.partition(": ")
        return page | {"verdict": headline if reason else "No evaluation",
                       "hint": sentence(reason or result.error)}
    return page | {"verdict": result.verdict, "share": white_share(result),
                   "best": result.pv_san[0] if result.pv_san else "",
                   "then": " ".join(result.pv_san[1:6])}
