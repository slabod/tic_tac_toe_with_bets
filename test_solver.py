"""Correctness tests for the TTTB solver.

Run:  python3 -m unittest test_solver -v

Strategy:
  * PER-STATE agreement with the exact brute-force oracle (solver_ref, Fraction):
    exhaustive at cap=2, random sample at cap=4, plus root L/U at cap 2..4.
  * COLLAPSE self-check: recompute each sampled state by the FULL bid matrix over
    the solver's own WX/WO and compare to the O(p) guarded collapse (validates the
    underbid/tie/overbid case analysis incl. the b_X=0 / (0,0) edges) — no oracle.
  * SOLVER-ONLY invariants over the whole table: L<=U, range [0,1], terminals in
    {0,1/2,1}, monotonicity M1 (nondecr in own budget) / M2 (nonincr in opp budget).
  * EDGE cases compared exactly to the oracle.
"""

import random
import unittest

import solver
import solver_ref
from solver import (solve_all, solve_root, build_WX, build_WO, terminal_value,
                    enumerate_boards_by_k, vget, _place)

# solved tables cached per cap (cheap: cap=6 ~1.3s)
SOLVED = {cap: solve_all(cap) for cap in (2, 5, 6)}
LAYERS = enumerate_boards_by_k()
NONTERM = [b for k in range(1, 9) for b in LAYERS[k] if terminal_value(b) is None]


def sval(value, board, pX, pO):
    return vget(value, board, pX, pO)


def L_fullmatrix(WX, WO, pX, pO):
    def payoff(bX, bO):
        if bX > bO:
            return WX[pX - bX][pO]
        if bX < bO:
            return WO[pX][pO - bO]
        return 0.5 * (WX[pX - bX][pO] + WO[pX][pO - bX])
    return max(min(payoff(bX, bO) for bO in range(pO + 1))
               for bX in range(pX + 1))


def U_fullmatrix(WX, WO, pX, pO):
    def payoff(bX, bO):
        if bX > bO:
            return WX[pX - bX][pO]
        if bX < bO:
            return WO[pX][pO - bO]
        return 0.5 * (WX[pX - bX][pO] + WO[pX][pO - bX])
    return min(max(payoff(bX, bO) for bX in range(pX + 1))
               for bO in range(pO + 1))


class TestRootVsReference(unittest.TestCase):
    def test_root_matches_oracle(self):
        for cap in (2, 3, 4):
            vL, vU = solve_all(cap)
            Lr, Ur = solve_root(vL, vU, cap)
            self.assertAlmostEqual(Lr, float(solver_ref.root(cap, 'L')), places=9)
            self.assertAlmostEqual(Ur, float(solver_ref.root(cap, 'U')), places=9)
            self.assertLessEqual(Lr, 0.5 + 1e-12)
            self.assertGreaterEqual(Ur, 0.5 - 1e-12)


class TestPerStateVsReference(unittest.TestCase):
    def test_exhaustive_cap2(self):
        cap = 2
        vL, vU = SOLVED[cap]
        for board in NONTERM:
            for pX in range(cap + 1):
                for pO in range(cap + 1):
                    self.assertAlmostEqual(
                        sval(vL, board, pX, pO),
                        float(solver_ref.val(board, pX, pO, 'L')), places=9,
                        msg=f'L {board} {pX} {pO}')
                    self.assertAlmostEqual(
                        sval(vU, board, pX, pO),
                        float(solver_ref.val(board, pX, pO, 'U')), places=9,
                        msg=f'U {board} {pX} {pO}')

    def test_random_sample_cap4(self):
        cap = 4
        vL, vU = solve_all(cap)
        rng = random.Random(20260629)
        for _ in range(1500):
            board = rng.choice(NONTERM)
            pX, pO = rng.randint(0, cap), rng.randint(0, cap)
            self.assertAlmostEqual(sval(vL, board, pX, pO),
                                   float(solver_ref.val(board, pX, pO, 'L')),
                                   places=9, msg=f'L {board} {pX} {pO}')
            self.assertAlmostEqual(sval(vU, board, pX, pO),
                                   float(solver_ref.val(board, pX, pO, 'U')),
                                   places=9, msg=f'U {board} {pX} {pO}')


class TestCollapseVsFullMatrix(unittest.TestCase):
    """The O(p) guarded collapse must equal the full bid matrix over the SAME
    WX/WO (tests the underbid/tie/overbid case logic, no oracle needed)."""

    def test_collapse(self):
        cap = 5
        vL, vU = SOLVED[cap]
        rng = random.Random(7)
        sample = rng.sample(NONTERM, 400)
        for board in sample:
            WXL, WOL = build_WX(board, vL, cap), build_WO(board, vL, cap)
            WXU, WOU = build_WX(board, vU, cap), build_WO(board, vU, cap)
            for _ in range(6):
                pX, pO = rng.randint(0, cap), rng.randint(0, cap)
                self.assertAlmostEqual(vL[board][pX][pO],
                                       L_fullmatrix(WXL, WOL, pX, pO), places=12)
                self.assertAlmostEqual(vU[board][pX][pO],
                                       U_fullmatrix(WXU, WOU, pX, pO), places=12)


class TestSolverInvariants(unittest.TestCase):
    def test_bracket_range_monotonicity(self):
        cap = 6
        vL, vU = SOLVED[cap]
        for board in NONTERM:
            L, U = vL[board], vU[board]
            for pX in range(cap + 1):
                for pO in range(cap + 1):
                    lv, uv = L[pX][pO], U[pX][pO]
                    self.assertLessEqual(lv, uv + 1e-12, f'L<=U {board} {pX} {pO}')
                    self.assertGreaterEqual(lv, -1e-12)
                    self.assertLessEqual(uv, 1.0 + 1e-12)
                    # M1: nondecreasing in own budget pX
                    if pX > 0:
                        self.assertGreaterEqual(L[pX][pO], L[pX - 1][pO] - 1e-12)
                        self.assertGreaterEqual(U[pX][pO], U[pX - 1][pO] - 1e-12)
                    # M2: nonincreasing in opponent budget pO
                    if pO > 0:
                        self.assertLessEqual(L[pX][pO], L[pX][pO - 1] + 1e-12)
                        self.assertLessEqual(U[pX][pO], U[pX][pO - 1] + 1e-12)

    def test_terminals(self):
        for k in range(1, 10):
            for board in LAYERS[k]:
                tv = terminal_value(board)
                if tv is not None:
                    self.assertIn(tv, (0.0, 0.5, 1.0))


class TestEdgeCasesVsReference(unittest.TestCase):
    def _cmp(self, board, pX, pO, cap=4):
        vL, vU = solve_all(cap)
        self.assertAlmostEqual(sval(vL, board, pX, pO),
                               float(solver_ref.val(board, pX, pO, 'L')), places=9)
        self.assertAlmostEqual(sval(vU, board, pX, pO),
                               float(solver_ref.val(board, pX, pO, 'U')), places=9)

    def test_both_broke_is_coin(self):
        # X has an open two-in-a-row; both budgets 0 -> forced coin, NOT a free X win.
        # value must be strictly between 0 and 1 (a coin), not 1.
        board = ('X', 'X', '.', 'O', 'O', '.', '.', '.', '.')
        vL, vU = solve_all(2)
        self.assertLess(sval(vL, board, 0, 0), 1.0 - 1e-9)
        self.assertGreater(sval(vL, board, 0, 0), 0.0 + 1e-9)
        self._cmp(board, 0, 0, cap=2)

    def test_bX_zero_and_pO_zero_edges(self):
        board = ('X', 'X', '.', 'O', '.', '.', '.', '.', '.')
        for pX, pO in [(0, 0), (0, 3), (3, 0), (2, 2), (4, 1), (1, 4)]:
            self._cmp(board, pX, pO, cap=4)

    def test_last_cell_decisive(self):
        # one empty cell; whoever wins the auction wins the partia (X completes col0).
        # X-line completion: cell 6 completes (0,3,6). O would complete... none here.
        board = ('X', 'O', 'O', 'X', 'O', 'X', '.', 'X', 'O')  # 4X,4O, cell6 empty
        # cell6 -> X gives col0 (0,3,6)=X,X,X win. So X-win-if-X-moves.
        self._cmp(board, 3, 3, cap=4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
