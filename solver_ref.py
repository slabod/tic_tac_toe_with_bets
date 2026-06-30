"""Brute-force REFERENCE solver for TTTB — the correctness oracle.

Dead-simple and exact, with NO structural shortcuts: the full (b_X, b_O) bid
matrix, explicit coin averaging on ties, explicit placement min/max by the
auction winner, memoized on the full state, in exact arithmetic
(fractions.Fraction). Used to cross-validate the optimized solver.py on small
budget caps. NOT meant for cap=100 (too slow) — that is solver.py's job.

Value convention = expected score of the X-player: win=1, draw=1/2, loss=0
(a tie-coin and a draw both contribute 1/2). State = (board, p_X, p_O) with
roles fixed (X = winner of the first auction).

`want` selects the pure-strategy security channel:
  'L' = lower value (X commits its bid, adversarial O best-responds): max_bX min_bO
  'U' = upper value (O commits its bid, adversarial X best-responds): min_bO max_bX

Why this is a faithful oracle: the full bid loop naturally handles every edge
the optimized solver must guard by hand — e.g. at b_X=0 the "X wins outright"
branch is simply never taken (no b_O < 0), so a zero bid can only tie (coin) or
be overbid; and (p_X=0, p_O=0) resolves to a forced coin, not a free win.
"""

from fractions import Fraction
from functools import lru_cache

from engine import is_win, empties

ONE, ZERO, HALF = Fraction(1), Fraction(0), Fraction(1, 2)


def _place(board, c, mark):
    b = list(board)
    b[c] = mark
    return tuple(b)


def terminal_value(board):
    """1 if X has a line, 0 if O has a line, 1/2 if full & no line, else None."""
    if is_win(board, 'X'):
        return ONE
    if is_win(board, 'O'):
        return ZERO
    if '.' not in board:
        return HALF
    return None


@lru_cache(maxsize=None)
def val(board, p_X, p_O, want):
    """Security value (X-perspective) of state (board, p_X, p_O)."""
    t = terminal_value(board)
    if t is not None:
        return t
    es = empties(board)

    # continuation after the auction WINNER places its own best cell
    def after_X(j, q):                       # X won; X budget j, O budget q
        return max(val(_place(board, c, 'X'), j, q, want) for c in es)

    def after_O(p, j):                       # O won; X budget p, O budget j
        return min(val(_place(board, c, 'O'), p, j, want) for c in es)

    def payoff(b_X, b_O):                     # full bid-matrix entry
        if b_X > b_O:
            return after_X(p_X - b_X, p_O)    # X wins, pays its own bid
        if b_X < b_O:
            return after_O(p_X, p_O - b_O)    # O wins, pays its own bid
        return HALF * after_X(p_X - b_X, p_O) + HALF * after_O(p_X, p_O - b_X)  # tie -> coin

    if want == 'L':                           # X commits, O best-responds
        return max(min(payoff(bx, bo) for bo in range(p_O + 1))
                   for bx in range(p_X + 1))
    else:                                     # 'U': O commits, X best-responds
        return min(max(payoff(bx, bo) for bx in range(p_X + 1))
                   for bo in range(p_O + 1))


def payoff_at(board, p_X, p_O, b_X, b_O, want):
    """Full-matrix payoff for a single bid pair — exposed for policy validation."""
    es = empties(board)
    if b_X > b_O:
        return max(val(_place(board, c, 'X'), p_X - b_X, p_O, want) for c in es)
    if b_X < b_O:
        return min(val(_place(board, c, 'O'), p_X, p_O - b_O, want) for c in es)
    ax = max(val(_place(board, c, 'X'), p_X - b_X, p_O, want) for c in es)
    ao = min(val(_place(board, c, 'O'), p_X, p_O - b_X, want) for c in es)
    return HALF * ax + HALF * ao


def root(cap, want):
    """Value of the initial position: empty board, both budgets `cap`, roles
    UNassigned. The first auction's winner pays its bid and becomes X; the loser
    keeps full budget and becomes O. By player-swap symmetry the true value is
    1/2, so we expect L_root <= 1/2 <= U_root."""
    empty = ('.',) * 9

    def WXroot(j):                            # X-player value after placing first X (X budget j, O budget cap)
        return max(val(_place(empty, c, 'X'), j, cap, want) for c in range(9))

    def g(b1, b2):                            # payoff to player 1
        if b1 > b2:
            return WXroot(cap - b1)           # p1 wins -> p1 is X
        if b1 < b2:
            return ONE - WXroot(cap - b2)     # p1 loses -> p1 is O; constant-sum-1
        return HALF                           # tie: coin, both branches share split -> 1/2

    if want == 'L':
        return max(min(g(b1, b2) for b2 in range(cap + 1)) for b1 in range(cap + 1))
    else:
        return min(max(g(b1, b2) for b1 in range(cap + 1)) for b2 in range(cap + 1))


if __name__ == '__main__':
    # quick self-signal: the security bracket must contain 1/2 at the root
    for cap in (2, 3, 4):
        L, U = root(cap, 'L'), root(cap, 'U')
        ok = '(L<=1/2<=U OK)' if L <= HALF <= U else '(!!! bracket excludes 1/2)'
        print(f'cap={cap}: L_root={L}={float(L):.4f}  U_root={U}={float(U):.4f}  {ok}')
