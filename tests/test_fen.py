"""Tests for Module 3a: grid -> FEN, orientation, validation."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.squares.labels import fen_to_grid
from src.notation.fen import castling_rights, grid_to_fen, maybe_flip, rotate_180

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_startpos_roundtrip():
    res = grid_to_fen(fen_to_grid(STARTPOS))
    assert res.ok, res.error
    assert res.placement == STARTPOS
    assert res.fen == f"{STARTPOS} w KQkq - 0 1"
    assert not res.flipped and not res.ambiguous


def test_empty_board_warns_but_ok():
    res = grid_to_fen([["empty"] * 8 for _ in range(8)])
    assert res.ok and res.placement == "8/8/8/8/8/8/8/8"
    assert any("kings" in w for w in res.warnings)


def test_two_white_kings_is_error_not_crash():
    grid = fen_to_grid("K6K/8/8/8/8/8/8/k7")
    res = grid_to_fen(grid)
    assert not res.ok and "kings" in res.error


def test_orientation_flips_rotated_board():
    grid = fen_to_grid(STARTPOS)
    # Startpos seen from Black's chair: h1 is top-left, so White's king comes
    # before the queen when reading left to right.
    upside_down = fen_to_grid("RNBKQBNR/PPPPPPPP/8/8/8/8/pppppppp/rnbkqbnr")
    fixed, flipped, ambiguous = maybe_flip(upside_down)
    assert flipped and not ambiguous
    assert fixed == grid


def test_orientation_tie_is_ambiguous():
    grid = [["empty"] * 8 for _ in range(8)]
    grid[0][0] = "K"
    grid[0][1] = "k"  # symmetric mass either way up -> tie
    _, flipped, ambiguous = maybe_flip(grid)
    assert ambiguous and not flipped


def test_bad_inputs_rejected():
    assert not grid_to_fen([["empty"] * 8] * 7).ok
    assert not grid_to_fen(fen_to_grid(STARTPOS), side_to_move="x").ok


def test_castling_uses_the_turned_board():
    res = grid_to_fen(fen_to_grid("RNBKQBNR/PPPPPPPP/8/8/8/8/pppppppp/rnbkqbnr"))
    assert res.flipped and res.fen == f"{STARTPOS} w KQkq - 0 1"


def test_endgame_direction_is_guessed_from_pawns():
    endgame = fen_to_grid("8/5kpp/8/8/8/8/PPK5/8")
    assert maybe_flip(endgame)[0] == endgame
    assert maybe_flip(rotate_180(endgame))[0] == endgame


def test_rotate_180_moves_a1_to_h8():
    grid = [["empty"] * 8 for _ in range(8)]
    grid[7][0] = "R"  # a1
    turned = rotate_180(grid)
    assert turned[0][7] == "R"
    assert rotate_180(turned) == grid


def test_castling_only_when_king_and_rook_are_home():
    cases = {
        STARTPOS: "KQkq",
        "4k3/8/8/8/8/8/8/4K3": "-",          # no rooks
        "r3k3/8/8/8/8/8/8/4K2R": "Kq",       # one side each
        "r2k3r/8/8/8/8/8/8/R4K1R": "-",      # kings moved
    }
    for placement, expected in cases.items():
        assert castling_rights(fen_to_grid(placement)) == expected
        assert grid_to_fen(fen_to_grid(placement), auto_orient=False).fen.split()[2] == expected


def test_correcting_a_piece_never_turns_the_board():
    from src.notation.fen import maybe_flip, turn_upright
    read = [["empty"] * 8 for _ in range(8)]
    read[0][4], read[2][0], read[6][4] = "k", "P", "K"
    corrected = [row[:] for row in read]
    corrected[0][0] = "Q"  # the reader missed a white queen at the top
    assert maybe_flip(corrected)[1] and not maybe_flip(read)[1]  # guessing again would turn it
    assert turn_upright(read, corrected)[:2] == (corrected, False)
    read, corrected = [r[::-1] for r in read[::-1]], [r[::-1] for r in corrected[::-1]]
    grid, flipped, _ = turn_upright(read, corrected)
    assert flipped and grid[0][0] == "Q"
