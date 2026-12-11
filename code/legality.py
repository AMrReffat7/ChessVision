"""Legality checks, FEN and SVG board for ChessVision (12 piece classes)."""
import json
import re
from collections import Counter
from pathlib import Path

import chess
import chess.svg

# ---- classes -------------------------------------------------------------
_TYPES = {'pawn': chess.PAWN, 'rook': chess.ROOK, 'knight': chess.KNIGHT,
          'bishop': chess.BISHOP, 'queen': chess.QUEEN, 'king': chess.KING}
PIECE = {f'{c}_{t}': chess.Piece(tt, col)
         for c, col in (('white', chess.WHITE), ('black', chess.BLACK))
         for t, tt in _TYPES.items()}


def _load_names():
    here = Path(__file__).resolve().parent
    for cfg in (here / 'configs', here.parent / 'configs'):
        if (cfg / 'classes.json').exists():
            return json.load(open(cfg / 'classes.json'))['names']
    return list(PIECE)


CLASS_NAMES = _load_names()
_SQ = re.compile(r'\b([a-h][1-8])\b')


def _board(squares, turn=chess.WHITE):
    """{'e1': 'white_king', ...} -> python-chess Board."""
    board = chess.Board(None)
    board.turn = turn
    for sq, cls in squares.items():
        if cls not in PIECE:
            raise ValueError(f"unknown class '{cls}' at {sq}")
        board.set_piece_at(chess.parse_square(sq), PIECE[cls])
    return board


def squares_to_fen(squares):
    """Placement-only FEN. Side, castling, en passant are unknown -> placeholders."""
    fen = f'{_board(squares).board_fen()} w - - 0 1'
    chess.Board(fen)                      # make sure python-chess accepts it
    return fen


def check_legality(squares):
    """Return {'valid': bool, 'errors': [...], 'warnings': [...]}."""
    errors, warnings = [], []
    try:
        board = _board(squares)
    except ValueError as e:
        return {'valid': False, 'errors': [str(e)], 'warnings': []}

    for color, side in ((chess.WHITE, 'white'), (chess.BLACK, 'black')):
        sets = {t: board.pieces(t, color) for t in _TYPES.values()}
        n = {t: len(s) for t, s in sets.items()}
        total = sum(n.values())

        if n[chess.KING] != 1:
            errors.append(f'{side}: needs exactly 1 king, found {n[chess.KING]}')
        back = sorted(chess.square_name(s) for s in sets[chess.PAWN]
                      if chess.square_rank(s) in (0, 7))
        if back:
            errors.append(f'{side}: pawn on rank 1 or 8 at {", ".join(back)}')
        if n[chess.PAWN] > 8:
            errors.append(f'{side}: {n[chess.PAWN]} pawns (max 8)')
        if total > 16:
            errors.append(f'{side}: {total} pieces (max 16)')

        # every extra piece must come from a missing pawn (promotion)
        extra = (max(0, n[chess.QUEEN] - 1) + max(0, n[chess.ROOK] - 2)
                 + max(0, n[chess.BISHOP] - 2) + max(0, n[chess.KNIGHT] - 2))
        spare = 8 - n[chess.PAWN]
        if spare >= 0 and extra > spare:
            errors.append(f'{side}: {extra} promoted pieces but only {spare} missing pawns')

        # bishops on the same square colour: possible only after promotion
        shade = Counter((chess.square_file(s) + chess.square_rank(s)) % 2
                        for s in sets[chess.BISHOP])
        for k, v in shade.items():
            if v >= 2:
                warnings.append(f'{side}: {v} bishops on {"light" if k else "dark"} squares')

    wk, bk = list(board.pieces(chess.KING, chess.WHITE)), list(board.pieces(chess.KING, chess.BLACK))
    if len(wk) == 1 and len(bk) == 1 and chess.square_distance(wk[0], bk[0]) <= 1:
        errors.append(f'kings adjacent at {chess.square_name(wk[0])} and {chess.square_name(bk[0])}')

    # side to move is unknown: illegal only if illegal for both
    if not errors and not _board(squares, chess.WHITE).is_valid() \
            and not _board(squares, chess.BLACK).is_valid():
        errors.append('illegal for both sides to move (e.g. both kings in check)')

    return {'valid': not errors, 'errors': errors, 'warnings': warnings}


def render_board_svg(squares_or_fen, orientation='white', last_errors=None, size=400):
    """SVG string. Squares named in last_errors are highlighted red."""
    board = (_board(squares_or_fen) if isinstance(squares_or_fen, dict)
             else chess.Board(squares_or_fen))
    fill = {chess.parse_square(m): '#e53935'
            for e in (last_errors or []) for m in _SQ.findall(str(e))}
    side = chess.BLACK if str(orientation).lower() == 'black' else chess.WHITE
    return chess.svg.board(board, orientation=side, fill=fill, size=size)
