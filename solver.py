"""Optimized solver for TTTB: layered backward induction over (board, p_X, p_O),
computing the pure-strategy security bracket — lower value L and upper value U.

Design (see plan): topological order by mark-count k = 9..1 (every move adds a
mark); per board precompute the move-continuation arrays once
  WX[j][q] = max over empty c of value[B+X@c][j][q]   (X just moved)
  WO[p][j] = min over empty c of value[B+O@c][p][j]   (O just moved)
then collapse the simultaneous first-price auction (loser pays nothing, so the
matrix depends on bids only through (who is higher, winner's payment)) into an
O(p_X) per-state max-min (L) / min-max (U), with the guarded three cases
underbid / tie / overbid. TWO independent channels (L and U) — they coincide
only at terminals. Monotonicity-free: the overbid extremum uses a prefix
min/max, not the monotonicity assumption (which is asserted separately in tests).

Value = expected score of the X-player (win=1, draw=1/2, loss=0).
Reuses engine semantics (is_win/empties) as the single source of truth.
"""

from itertools import product

from engine import is_win, empties

CAP = 100


def _place(board, c, mark):
    b = list(board)
    b[c] = mark
    return tuple(b)


def terminal_value(board):
    """1.0 if X has a line, 0.0 if O has a line, 0.5 if full & no line, else None.
    Channel-independent (L == U at terminals). Uses engine.is_win."""
    if is_win(board, 'X'):
        return 1.0
    if is_win(board, 'O'):
        return 0.0
    if '.' not in board:
        return 0.5
    return None


def enumerate_boards_by_k():
    """k -> list of boards with k marks. All 3^9 boards minus the impossible
    double-line ones. (Children of any non-terminal board are never double-line,
    so this superset contains every needed child.)"""
    layers = {k: [] for k in range(10)}
    for cells in product('.XO', repeat=9):
        board = cells  # product yields a tuple
        if is_win(board, 'X') and is_win(board, 'O'):
            continue
        layers[9 - board.count('.')].append(board)
    return layers


def vget(value, board, j, q):
    """Lookup value[board][j][q]; terminal boards are stored as a float constant."""
    v = value[board]
    return v if type(v) is float else v[j][q]


def build_WX(board, value, cap):
    """WX[j][q] = max over empty cell c of value[B+X@c][j][q]."""
    children = [_place(board, c, 'X') for c in empties(board)]
    return [[max(vget(value, ch, j, q) for ch in children)
             for q in range(cap + 1)] for j in range(cap + 1)]


def build_WO(board, value, cap):
    """WO[p][j] = min over empty cell c of value[B+O@c][p][j]."""
    children = [_place(board, c, 'O') for c in empties(board)]
    return [[min(vget(value, ch, p, j) for ch in children)
             for j in range(cap + 1)] for p in range(cap + 1)]


def solve_board_L(WX, WO, cap):
    """Lower value: V[pX][pO] = max_{bX<=pX} min over O's response.
    O's responses for a fixed bX: underbid (bX>=1 -> X wins, A(bX)=WX[pX-bX][pO]),
    tie (bX<=pO -> 1/2(A + WO[pX][pO-bX])), overbid (bX+1<=pO -> min_{m<=pO-bX-1} WO[pX][m])."""
    V = [[0.0] * (cap + 1) for _ in range(cap + 1)]
    for pX in range(cap + 1):
        rowO = WO[pX]
        # prefix-min over O's post-payment budget index m
        pmin = [0.0] * (cap + 1)
        run = rowO[0]
        pmin[0] = run
        for m in range(1, cap + 1):
            if rowO[m] < run:
                run = rowO[m]
            pmin[m] = run
        Vrow = V[pX]
        for pO in range(cap + 1):
            best = -1.0
            for bX in range(pX + 1):
                jx = pX - bX
                if bX > pO:                          # O cannot match -> X wins outright
                    inner = WX[jx][pO]
                else:
                    inner = 0.5 * (WX[jx][pO] + rowO[pO - bX])      # tie (always available here)
                    if bX >= 1:                                      # underbid -> X wins
                        a = WX[jx][pO]
                        if a < inner:
                            inner = a
                    if bX + 1 <= pO:                                 # O overbids minimally..maximally
                        ov = pmin[pO - bX - 1]
                        if ov < inner:
                            inner = ov
                if inner > best:
                    best = inner
            Vrow[pO] = best
    return V


def solve_board_U(WX, WO, cap):
    """Upper value: V[pX][pO] = min_{bO<=pO} max over X's response.
    Symmetric to L: X-underbid (bO>=1 -> O wins, WO[pX][pO-bO]), tie (bO<=pX),
    X-overbid (bO+1<=pX -> max_{j<=pX-bO-1} WX[j][pO])."""
    V = [[0.0] * (cap + 1) for _ in range(cap + 1)]
    for pO in range(cap + 1):
        # prefix-max over X's post-payment budget j, for this column pO
        pmaxcol = [0.0] * (cap + 1)
        run = WX[0][pO]
        pmaxcol[0] = run
        for m in range(1, cap + 1):
            if WX[m][pO] > run:
                run = WX[m][pO]
            pmaxcol[m] = run
        for pX in range(cap + 1):
            rowO = WO[pX]
            best = 2.0
            for bO in range(pO + 1):
                if bO > pX:                          # X cannot match -> O wins outright
                    inner = rowO[pO - bO]
                else:
                    inner = 0.5 * (WX[pX - bO][pO] + rowO[pO - bO])  # tie
                    if bO >= 1:                                      # X underbids -> O wins
                        u = rowO[pO - bO]
                        if u > inner:
                            inner = u
                    if bO + 1 <= pX:                                 # X overbids -> X wins
                        ov = pmaxcol[pX - bO - 1]
                        if ov > inner:
                            inner = ov
                if inner < best:
                    best = inner
            V[pX][pO] = best
    return V


def solve_all(cap=CAP):
    """Backward induction over layers k=9..1. Returns (value_L, value_U) dicts
    mapping board -> float (terminal) or (cap+1)x(cap+1) list (non-terminal).
    The empty board (k=0) is handled by solve_root."""
    layers = enumerate_boards_by_k()
    value_L, value_U = {}, {}
    for k in range(9, 0, -1):
        for board in layers[k]:
            tv = terminal_value(board)
            if tv is not None:
                value_L[board] = tv
                value_U[board] = tv
            else:
                value_L[board] = solve_board_L(build_WX(board, value_L, cap),
                                               build_WO(board, value_L, cap), cap)
                value_U[board] = solve_board_U(build_WX(board, value_U, cap),
                                               build_WO(board, value_U, cap), cap)
    return value_L, value_U


def solve_root(value_L, value_U, cap=CAP):
    """Root (empty board, both budgets cap, roles unassigned): symmetric first
    auction. Returns (L_root, U_root). Full O(cap^2) bid loop (cheap, mirrors the
    reference exactly)."""
    empty = ('.',) * 9
    xcells = [_place(empty, c, 'X') for c in range(9)]

    def root_value(value, mode):
        WXr = [max(vget(value, ch, j, cap) for ch in xcells) for j in range(cap + 1)]

        def g(b1, b2):
            if b1 > b2:
                return WXr[cap - b1]            # p1 wins -> p1 is X
            if b1 < b2:
                return 1.0 - WXr[cap - b2]       # p1 loses -> p1 is O
            return 0.5                           # tie -> coin

        if mode == 'L':
            return max(min(g(b1, b2) for b2 in range(cap + 1)) for b1 in range(cap + 1))
        return min(max(g(b1, b2) for b1 in range(cap + 1)) for b2 in range(cap + 1))

    return root_value(value_L, 'L'), root_value(value_U, 'U')


if __name__ == '__main__':
    import time
    for cap in (2, 4, 6):
        t0 = time.time()
        vL, vU = solve_all(cap)
        Lr, Ur = solve_root(vL, vU, cap)
        ok = '(L<=1/2<=U OK)' if Lr <= 0.5 <= Ur else '(!!! bracket excludes 1/2)'
        print(f'cap={cap}: L_root={Lr:.6f}  U_root={Ur:.6f}  {ok}  '
              f'[{time.time() - t0:.2f}s, {len(vL)} boards]')
