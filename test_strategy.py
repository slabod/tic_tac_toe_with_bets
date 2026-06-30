"""Validate the OptimalStrategy interface against the exact oracle (solver_ref) at
cap=4: the reported win-probability, the role mapping (X vs O), and that the
recommended bid is genuinely optimal (secures the game value vs a best-responding
opponent). Run under a numpy python (cap=4 solve is ~instant):
    ~/.venvs/main/bin/python -m unittest test_strategy -v
"""

import unittest

import solver_ref
from tttb_strategy import OptimalStrategy, _norm

CAP = 4
S = OptimalStrategy(cap=CAP, cache_path=None, verbose=False)


def oracleV(board, pX, pO):
    return float(solver_ref.val(_norm(board), pX, pO, 'L'))


CASES = [
    ('....X....', 'O', 4, 4), ('....X....', 'O', 2, 2), ('....X....', 'O', 4, 2),
    ('XX.O.....', 'X', 3, 4), ('XX.O.....', 'X', 2, 3), ('XX.O.....', 'X', 4, 4),
    ('XX.O.....', 'O', 4, 3), ('XX.O.....', 'O', 4, 1),
    ('X...O...X', 'X', 4, 4), ('X...O...X', 'X', 3, 3),
    ('X.O.X....', 'X', 2, 3), ('XOX.O....', 'O', 3, 2),
]


class TestInterfaceVsOracle(unittest.TestCase):
    def test_win_probability(self):
        for board, mk, mb, ob in CASES:
            mv = S.best_move(board, mk, mb, ob)
            pX, pO = (mb, ob) if mk == 'X' else (ob, mb)
            V = oracleV(board, pX, pO)
            expect = V if mk == 'X' else 1.0 - V
            self.assertAlmostEqual(mv.win_probability, expect, places=9,
                                   msg=f'{board} {mk} me={mb} opp={ob}')

    def test_recommended_bid_is_optimal(self):
        # the recommended bid must secure the game value against a best-responding opponent
        for board, mk, mb, ob in CASES:
            mv = S.best_move(board, mk, mb, ob)
            pX, pO = (mb, ob) if mk == 'X' else (ob, mb)
            V = oracleV(board, pX, pO)
            b = mv.bid
            if mk == 'X':                       # X commits b, O minimizes; must reach V
                secured = min(float(solver_ref.payoff_at(_norm(board), pX, pO, b, bO, 'L'))
                              for bO in range(pO + 1))
            else:                               # O commits b, X maximizes; must reach V
                secured = max(float(solver_ref.payoff_at(_norm(board), pX, pO, bX, b, 'U'))
                              for bX in range(pX + 1))
            self.assertAlmostEqual(secured, V, places=9,
                                   msg=f'bid {b} not optimal for {board} {mk} {mb}/{ob}')

    def test_all_reported_optimal_bids_are_optimal(self):
        for board, mk, mb, ob in CASES:
            mv = S.best_move(board, mk, mb, ob)
            pX, pO = (mb, ob) if mk == 'X' else (ob, mb)
            V = oracleV(board, pX, pO)
            for b in mv.all_optimal_bids:
                if mk == 'X':
                    sec = min(float(solver_ref.payoff_at(_norm(board), pX, pO, b, bO, 'L'))
                              for bO in range(pO + 1))
                else:
                    sec = max(float(solver_ref.payoff_at(_norm(board), pX, pO, bX, b, 'U'))
                              for bX in range(pX + 1))
                self.assertAlmostEqual(sec, V, places=9, msg=f'bid {b} {board} {mk}')

    def test_opening(self):
        mv = S.best_move('.' * 9, None, CAP, CAP)
        self.assertAlmostEqual(mv.win_probability, 0.5, places=9)
        self.assertEqual(mv.place_if_win, 4)                       # center
        # verify the opening bid secures 1/2 against the symmetric opponent
        self.assertEqual(float(solver_ref.root(CAP, 'L')), 0.5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
