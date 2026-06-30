"""Game engine (referee) for Tic-Tac-Toe with Bets (TTTB).

Rules
-----
- 3x3 board, two players ('P' = Petya, 'V' = Vasya), each starts with budget 100.
- Every round both players SIMULTANEOUSLY submit a sealed integer bid in [0, budget].
- The higher bid wins the right to move and PAYS its own bid; the loser pays nothing.
  Equal bids are broken by a fair coin (the winner still pays its bid).
- The winner of the FIRST auction plays X for the whole game, the other plays O.
  From round 2 on, each auction winner places its own fixed mark.
- A player may win several auctions in a row (i.e. move several times in a row).
- First to make 3-in-a-row of its own mark wins the game immediately.
- Board full with no line -> draw.
- Leftover money is worthless. Payoff: win = 1, draw = 1/2, loss = 0.

A *strategy* is an object exposing
    bid(view, rng)   -> int            (sealed bid for this round)
    place(view, rng) -> int (0..8)      (empty cell to place its mark, after winning)
where `view` is a View namedtuple giving the public state from the actor's side.
"""

from collections import namedtuple

CELLS = tuple(range(9))
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8),      # rows
         (0, 3, 6), (1, 4, 7), (2, 5, 8),      # cols
         (0, 4, 8), (2, 4, 6)]                 # diagonals
EMPTY = '.'

# Public state as seen by the actor whose turn it is to bid / place.
#   board       : tuple of 9 chars in {'.','X','O'}
#   me, opp     : 'P' / 'V'
#   my_mark     : 'X' / 'O' / None   (None only in round 1, before assignment)
#   opp_mark    : 'X' / 'O' / None
#   my_budget   : int   (remaining tugriks)
#   opp_budget  : int
#   round_no    : int   (1-based)
View = namedtuple('View',
                  'board me opp my_mark opp_mark my_budget opp_budget round_no')


def empties(board):
    return [i for i in CELLS if board[i] == EMPTY]


def is_win(board, mark):
    return any(all(board[i] == mark for i in line) for line in LINES)


def winning_cell(board, mark):
    """An empty cell completing a line for `mark` (two of `mark` + one empty), else None."""
    for line in LINES:
        cells = [board[i] for i in line]
        if cells.count(mark) == 2 and cells.count(EMPTY) == 1:
            for i in line:
                if board[i] == EMPTY:
                    return i
    return None


def _other(p):
    return 'V' if p == 'P' else 'P'


def _opp_mark(m):
    if m is None:
        return None
    return 'O' if m == 'X' else 'X'


def _clamp_bid(b, budget):
    try:
        b = int(b)
    except (TypeError, ValueError):
        b = 0
    return max(0, min(b, budget))


def play_game(strat_P, strat_V, rng):
    """Play one game. Returns a JSON-friendly dict record."""
    board = [EMPTY] * 9
    budget = {'P': 100, 'V': 100}
    mark = {'P': None, 'V': None}
    strat = {'P': strat_P, 'V': strat_V}

    rec = {
        'name_P': strat_P.name, 'name_V': strat_V.name,
        'x_player': None, 'o_player': None,
        'result': None, 'rounds': [], 'final_budget': None,
    }

    round_no = 0
    while True:
        round_no += 1
        view_P = View(tuple(board), 'P', 'V', mark['P'], mark['V'],
                      budget['P'], budget['V'], round_no)
        view_V = View(tuple(board), 'V', 'P', mark['V'], mark['P'],
                      budget['V'], budget['P'], round_no)
        bP = _clamp_bid(strat_P.bid(view_P, rng), budget['P'])
        bV = _clamp_bid(strat_V.bid(view_V, rng), budget['V'])

        if bP > bV:
            winner, tie = 'P', False
        elif bV > bP:
            winner, tie = 'V', False
        else:
            tie = True
            winner = 'P' if rng.random() < 0.5 else 'V'

        budget[winner] -= (bP if winner == 'P' else bV)

        if round_no == 1:
            mark[winner] = 'X'
            mark[_other(winner)] = 'O'
            rec['x_player'] = winner
            rec['o_player'] = _other(winner)

        m = mark[winner]
        place_view = View(tuple(board), winner, _other(winner), m, _opp_mark(m),
                          budget[winner], budget[_other(winner)], round_no)
        cell = strat[winner].place(place_view, rng)
        if board[cell] != EMPTY:
            raise ValueError(f"strategy {strat[winner].name} placed on a busy cell {cell}")
        board[cell] = m

        rec['rounds'].append({
            'round': round_no, 'bid_P': bP, 'bid_V': bV,
            'winner': winner, 'tie': tie, 'mark': m, 'cell': cell,
            'board': ''.join(board), 'budget_P': budget['P'], 'budget_V': budget['V'],
        })

        if is_win(board, m):
            rec['result'] = winner
            break
        if not empties(board):
            rec['result'] = 'draw'
            break

    rec['final_budget'] = dict(budget)
    return rec
