"""Unit tests for legality.py"""
import unittest

from legality import CLASS_NAMES, PIECE, check_legality, render_board_svg, squares_to_fen


def start():
    sq = {}
    back = ['rook', 'knight', 'bishop', 'queen', 'king', 'bishop', 'knight', 'rook']
    for f, p in zip('abcdefgh', back):
        sq[f'{f}1'], sq[f'{f}8'] = f'white_{p}', f'black_{p}'
        sq[f'{f}2'], sq[f'{f}7'] = 'white_pawn', 'black_pawn'
    return sq


class T(unittest.TestCase):
    def bad(self, sq, word):
        r = check_legality(sq)
        self.assertFalse(r['valid'])
        self.assertTrue(any(word in e.lower() for e in r['errors']), r['errors'])

    def ok(self, sq):
        r = check_legality(sq)
        self.assertTrue(r['valid'], r['errors'])
        return r

    # ---- legal positions ----
    def test_01_classes(self):
        self.assertEqual(len(CLASS_NAMES), 12)
        self.assertEqual(set(CLASS_NAMES), set(PIECE))

    def test_02_start(self):
        self.ok(start())
        self.assertEqual(squares_to_fen(start()),
                         'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1')

    def test_03_middlegame(self):
        self.ok({'g1': 'white_king', 'f1': 'white_rook', 'd4': 'white_queen', 'c4': 'white_bishop',
                 'f3': 'white_knight', 'g2': 'white_pawn', 'h2': 'white_pawn',
                 'g8': 'black_king', 'f8': 'black_rook', 'c7': 'black_queen', 'b7': 'black_bishop',
                 'f6': 'black_knight', 'g7': 'black_pawn', 'h7': 'black_pawn'})

    def test_04_white_in_check(self):
        self.ok({'e1': 'white_king', 'e8': 'black_rook', 'h8': 'black_king'})

    def test_05_black_in_check(self):
        self.ok({'e1': 'white_king', 'e7': 'white_rook', 'h8': 'black_king'})

    def test_06_promotion(self):
        sq = {'e1': 'white_king', 'd1': 'white_queen', 'a8': 'white_queen', 'e8': 'black_king'}
        for f in 'abcdfgh':
            sq[f'{f}2'] = 'white_pawn'      # 7 pawns -> 1 promotion allowed
        self.ok(sq)

    # ---- one failing case per rule ----
    def test_07_no_white_king(self):
        self.bad({'e8': 'black_king', 'd1': 'white_queen'}, 'king')

    def test_08_two_black_kings(self):
        self.bad({'e1': 'white_king', 'e8': 'black_king', 'a8': 'black_king'}, 'king')

    def test_09_pawn_rank_1(self):
        self.bad({'e1': 'white_king', 'e8': 'black_king', 'a1': 'white_pawn'}, 'rank')

    def test_10_pawn_rank_8(self):
        self.bad({'e1': 'white_king', 'e8': 'black_king', 'h8': 'black_pawn'}, 'rank')

    def test_11_nine_pawns(self):
        sq = {'e1': 'white_king', 'e8': 'black_king', 'a3': 'white_pawn'}
        sq.update({f'{f}2': 'white_pawn' for f in 'abcdefgh'})
        self.bad(sq, 'pawns')

    def test_12_seventeen_pieces(self):
        sq = start()
        sq['a3'] = 'white_knight'
        self.bad(sq, 'max 16')

    def test_13_promotion_count(self):
        sq = {'e1': 'white_king', 'd1': 'white_queen', 'd4': 'white_queen', 'e8': 'black_king'}
        sq.update({f'{f}2': 'white_pawn' for f in 'abcdefgh'})
        self.bad(sq, 'promoted')

    def test_14_adjacent_kings(self):
        self.bad({'e4': 'white_king', 'e5': 'black_king'}, 'adjacent')

    def test_15_both_in_check(self):
        self.bad({'e1': 'white_king', 'a8': 'white_rook',
                  'e8': 'black_king', 'a1': 'black_rook'}, 'both')

    def test_16_unknown_class(self):
        self.bad({'e1': 'white_king', 'e8': 'black_wizard'}, 'unknown')

    # ---- warning + render ----
    def test_17_same_colour_bishops_warn(self):
        r = self.ok({'e1': 'white_king', 'f1': 'white_bishop', 'c4': 'white_bishop',
                     'e8': 'black_king', 'a2': 'white_pawn'})
        self.assertTrue(any('light' in w for w in r['warnings']))

    def test_18_svg(self):
        sq = {'e1': 'white_king', 'e8': 'black_king', 'a1': 'white_pawn'}
        svg = render_board_svg(sq, last_errors=check_legality(sq)['errors'])
        self.assertIn('<svg', svg)
        self.assertIn('#e53935', svg)                       # a1 highlighted
        self.assertIn('<svg', render_board_svg(squares_to_fen(sq), 'black'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
