"""Phase 3b: Stockfish wrapper at fixed depth. Missing binary -> degraded
FEN-only mode (still ok, never raises to the UI)."""
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.engine

import config


@dataclass
class EngineResult:
    ok: bool
    score_cp: int | None = None     # centipawns from White's perspective
    mate_in: int | None = None      # mate distance if forced, else None
    best_move: str | None = None    # UCI, first move of the PV
    pv: list = field(default_factory=list)
    pv_san: list = field(default_factory=list)  # the same moves as people write them: Nf3
    degraded: bool = False          # True when Stockfish is absent
    error: str = ""

    @property
    def verdict(self) -> str:
        """The score in words"""
        if self.mate_in is not None and self.mate_in != 0:
            return f"{'White' if self.mate_in > 0 else 'Black'} mates in {abs(self.mate_in)}"
        if self.score_cp is None:
            return ""
        if abs(self.score_cp) < 30:
            return "About equal"
        return f"{'White' if self.score_cp > 0 else 'Black'} is better by {abs(self.score_cp) / 100:.1f} pawns"


# Stockfish crashes on positions that can't happen in a game. A misread board often is one.
IMPOSSIBLE = (
    (chess.STATUS_EMPTY_BOARD | chess.STATUS_MISSING_KING, "a king is missing"),
    (chess.STATUS_TOO_MANY_KINGS, "there are too many kings"),
    (chess.STATUS_PAWNS_ON_BACKRANK, "a pawn stands on the first or last rank"),
    (chess.STATUS_TOO_MUCH_MATERIAL, "one side has too many pieces or pawns"),
    (chess.STATUS_OPPOSITE_CHECK, "{mover} is to move, but {other} is in check. Is it {other}'s move?"),
)


def why_impossible(board: chess.Board) -> str:
    """The reason in words, or nothing when the position can happen in a game"""
    status = board.status()
    if status == chess.STATUS_VALID:
        return ""
    names = {"mover": chess.COLOR_NAMES[board.turn].capitalize(),
             "other": chess.COLOR_NAMES[not board.turn].capitalize()}
    return next((text.format(**names) for bits, text in IMPOSSIBLE if status & bits),
                "it can't be reached in a game")


def _resolve_binary(path: str | Path = config.STOCKFISH_PATH) -> str | None:
    p = str(path)
    if Path(p).is_file():
        return p
    found = shutil.which(p) or shutil.which("stockfish")
    return found


def analyze(fen: str, depth: int = config.STOCKFISH_DEPTH,
            path: str | Path = config.STOCKFISH_PATH,
            timeout: float = 30.0) -> EngineResult:
    try:
        board = chess.Board(fen)
    except ValueError as e:
        return EngineResult(ok=False, error=f"not a FEN: {e}")
    if reason := why_impossible(board):
        return EngineResult(ok=False, error=f"This position is not possible: {reason}")
    if board.is_game_over():
        end = "checkmate" if board.is_checkmate() else "a draw"
        return EngineResult(ok=False, error=f"The game is over: {end}")
    binary = _resolve_binary(path)
    if binary is None:
        return EngineResult(ok=True, degraded=True,
                            error="Stockfish is not installed, so there is no evaluation (FEN-only mode)")
    try:
        with chess.engine.SimpleEngine.popen_uci(binary, timeout=timeout) as engine:
            info = engine.analyse(board, chess.engine.Limit(depth=depth, time=timeout / 2))
        score, moves = info.get("score"), info.get("pv", [])
        if score is None:
            return EngineResult(ok=False, error="engine returned no score")
        white, pv_san = score.white(), []
        for move in moves:
            pv_san.append(board.san(move))
            board.push(move)
        pv = [m.uci() for m in moves]
        return EngineResult(ok=True, score_cp=white.score(), mate_in=white.mate(),
                            best_move=pv[0] if pv else None, pv=pv, pv_san=pv_san)
    except Exception as e:
        return EngineResult(ok=False, error=f"engine analysis failed: {e}")
