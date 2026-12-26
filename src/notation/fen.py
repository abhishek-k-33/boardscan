"""Phase 3a: 8x8 label grid -> validated FEN.

Orientation: a picture can show the board from White's or Black's side.
orientation_score() guesses which; weak guesses are reported as ambiguous so the
user can check and turn the board by hand.
"""
from dataclasses import dataclass, field

import chess

from src.squares.labels import grid_to_placement


@dataclass
class FenResult:
    ok: bool
    fen: str = ""
    placement: str = ""
    flipped: bool = False          # True if orientation inference flipped the grid
    ambiguous: bool = False        # True if orientation was a tie (user should check)
    warnings: list = field(default_factory=list)  # non-fatal, e.g. missing kings
    error: str = ""


ORIENTATION_UNSURE = 8  # weaker evidence than this is reported as ambiguous


def _is_white(cell: str) -> bool:
    return cell != "empty" and cell.isupper()


def _is_black(cell: str) -> bool:
    return cell != "empty" and cell.islower()


def orientation_score(grid: list[list[str]]) -> float:
    """Above 0: White plays from the bottom, as in a normal diagram. Below 0: from the
    top. White's pieces tend to stand low and Black's high; pawns count double
    because they can't go back."""
    score = 0.0
    for r, row in enumerate(grid):
        for cell in row:
            if cell != "empty":
                weight = 2 if cell in "Pp" else 1
                score += (r - 3.5) * weight * (1 if _is_white(cell) else -1)
    return score


def rotate_180(grid: list[list[str]]) -> list[list[str]]:
    """Turn the board around, as seen from the other player's chair. Reversing
    only the rows would give a mirror image and swap kings with queens."""
    return [row[::-1] for row in reversed(grid)]


def castling_rights(grid: list[list[str]]) -> str:
    """Castling that is still possible: king and rook on their home squares.
    One picture can't show whether they moved earlier, so this is an upper bound."""
    rights = ""
    for row, king, rook, letters in ((7, "K", "R", "KQ"), (0, "k", "r", "kq")):
        if grid[row][4] == king:
            rights += letters[0] if grid[row][7] == rook else ""
            rights += letters[1] if grid[row][0] == rook else ""
    return rights or "-"


def maybe_flip(grid: list[list[str]]) -> tuple[list[list[str]], bool, bool]:
    """Return (grid, flipped, ambiguous): turned around if White seems to play from the top."""
    score = orientation_score(grid)
    ambiguous = abs(score) < ORIENTATION_UNSURE
    if score < 0:
        return rotate_180(grid), True, ambiguous
    return grid, False, ambiguous


def turn_upright(read: list[list[str]], corrected: list[list[str]]) -> tuple[list[list[str]], bool, bool]:
    """Like maybe_flip() for a grid that a person corrected. The guess uses what was read
    in the picture, so correcting a piece never turns the whole board around."""
    _, flipped, ambiguous = maybe_flip(read)
    return (rotate_180(corrected) if flipped else corrected), flipped, ambiguous


def _king_errors(grid: list[list[str]]) -> tuple[str, list]:
    """Impossible king counts are errors; missing kings (e.g. empty-board
    calibration photos) are warnings only."""
    wk = sum(c == "K" for row in grid for c in row)
    bk = sum(c == "k" for row in grid for c in row)
    if wk > 1 or bk > 1:
        return f"illegal position: {wk} white kings, {bk} black kings", []
    warns = []
    if wk == 0 or bk == 0:
        warns.append(f"missing kings (white={wk}, black={bk}) — FEN still emitted")
    return "", warns


def grid_to_fen(grid: list[list[str]], side_to_move: str = "w",
                auto_orient: bool = True) -> FenResult:
    try:
        if len(grid) != 8 or any(len(r) != 8 for r in grid):
            return FenResult(ok=False, error="grid must be 8x8")
        if side_to_move not in ("w", "b"):
            return FenResult(ok=False, error="side_to_move must be 'w' or 'b'")
        g, flipped, ambiguous = maybe_flip(grid) if auto_orient else (grid, False, False)
        err, warns = _king_errors(g)
        if err:
            return FenResult(ok=False, error=err)
        placement = grid_to_placement(g)
        # En-passant and clocks are unknowable from one photo.
        fen = f"{placement} {side_to_move} {castling_rights(g)} - 0 1"
        try:
            board = chess.Board(fen)  # syntax validation; never throws out
        except ValueError as e:
            return FenResult(ok=False, error=f"python-chess rejected FEN: {e}")
        if not board.is_valid():
            warns.append("python-chess flags position as not fully legal")
        return FenResult(ok=True, fen=fen, placement=placement,
                         flipped=flipped, ambiguous=ambiguous, warnings=warns)
    except Exception as e:
        return FenResult(ok=False, error=f"FEN assembly failed: {e}")
