"""Optimal-play interface for Tic-Tac-Toe with Bets.

The game is fully pure-strategy solvable (verified: lower value L = upper value U
at every reachable state), so each state has a single game value V and a pure
security-optimal move. This module solves the game once (cap=100, ~80s, needs
numpy) and then answers, for any state you give it, YOUR optimal sealed bid this
round and where to place your mark IF you win the auction.

Run under a python with numpy (e.g. ~/.venvs/main/bin/python):

    from tttb_strategy import OptimalStrategy
    s = OptimalStrategy()                                  # solve once (~80s)

    # Opening (empty board, you have no mark yet — you bid for the first move):
    print(s.best_move('.........', my_mark=None, my_budget=100, opp_budget=100))

    # Mid-game: you are O with 60 tugriks; opponent (X) has 30; board:
    #   X X .
    #   O . .
    #   . . .
    print(s.best_move('XX.O.....', my_mark='O', my_budget=60, opp_budget=30))

Board format: 9 chars 'X'/'O'/'.' (or '_'/' '), cells indexed
    0 1 2
    3 4 5
    6 7 8
"""

import os
from dataclasses import dataclass
from typing import List

import numpy as np

from engine import empties, EMPTY
from solver import terminal_value, _place
from solver_np import solve_all_np

EPS = 1e-12
CACHE_VERSION = 1


@dataclass
class Move:
    bid: int                         # recommended sealed bid this round
    all_optimal_bids: List[int]      # every equally-optimal bid (any one is fine)
    win_probability: float           # YOUR expected score (win=1, draw=1/2, loss=0) under optimal play
    place_if_win: int                # cell (0..8) to place YOUR mark if you win the auction
    note: str = ''

    def __str__(self):
        r, c = self.place_if_win // 3, self.place_if_win % 3
        band = (f'{self.all_optimal_bids[0]}..{self.all_optimal_bids[-1]}'
                if len(self.all_optimal_bids) > 1 else str(self.bid))
        s = (f'bid {band}  (win prob {self.win_probability:.4f});  '
             f'if you win, place at cell {self.place_if_win} (row {r}, col {c})')
        return s + (f'  [{self.note}]' if self.note else '')


def _norm(board):
    if isinstance(board, str):
        board = board.replace('_', '.').replace(' ', '.')
        if len(board) != 9:
            raise ValueError('board string must be 9 chars of X/O/.')
        return tuple(board)
    board = tuple(board)
    if len(board) != 9:
        raise ValueError('board must have 9 cells')
    return board


def _prefix_min(xs):
    out, run = [0.0] * len(xs), xs[0]
    out[0] = run
    for i in range(1, len(xs)):
        run = xs[i] if xs[i] < run else run
        out[i] = run
    return out


def _prefix_max(xs):
    out, run = [0.0] * len(xs), xs[0]
    out[0] = run
    for i in range(1, len(xs)):
        run = xs[i] if xs[i] > run else run
        out[i] = run
    return out


def _save_cache(V, cap, path):
    """Persist the non-terminal value table as a compressed npz (float32 — exact
    for these dyadic values). Terminal planes are constant and recomputed on load."""
    boards = [''.join(b) for b in V]
    arrs = [np.asarray(V[b], dtype=np.float32) for b in V]
    stacked = np.stack(arrs) if arrs else np.zeros((0, cap + 1, cap + 1), np.float32)
    np.savez_compressed(path, version=CACHE_VERSION, cap=cap,
                        boards=np.array(boards, dtype='<U9'), values=stacked)


def _load_cache(path, cap):
    z = np.load(path, allow_pickle=False)
    if int(z['version']) != CACHE_VERSION or int(z['cap']) != cap:
        return None
    boards, values = z['boards'], z['values']
    return {tuple(str(b)): values[i] for i, b in enumerate(boards)}


class OptimalStrategy:
    def __init__(self, cap=100, cache_path='AUTO', verbose=True):
        self.cap = cap
        if cache_path == 'AUTO':
            cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      f'tttb_cache_cap{cap}.npz')
        self.V = None
        if cache_path and os.path.exists(cache_path):
            if verbose:
                print(f'[OptimalStrategy] loading cache {cache_path} ...', flush=True)
            self.V = _load_cache(cache_path, cap)
            if self.V is None and verbose:
                print('[OptimalStrategy] cache cap/version mismatch; re-solving', flush=True)
        if self.V is None:
            if verbose:
                print(f'[OptimalStrategy] solving cap={cap} (no usable cache) ...', flush=True)
            vL, _ = solve_all_np(cap)
            # L == U everywhere (verified); keep the single value table and drop the
            # constant terminal planes (recomputed lazily by _vat).
            self.V = {b: a for b, a in vL.items() if isinstance(a, np.ndarray)}
            if cache_path:
                _save_cache(self.V, cap, cache_path)
                if verbose:
                    print(f'[OptimalStrategy] cached to {cache_path}', flush=True)
        if verbose:
            print(f'[OptimalStrategy] ready ({len(self.V)} non-terminal boards).', flush=True)

    def _vat(self, board, j, q):
        """V[board][j][q]; terminal boards (not stored) return their constant value."""
        a = self.V.get(board)
        if a is None:
            tv = terminal_value(board)
            if tv is None:
                raise KeyError(f'state not solved and not terminal: {board}')
            return tv
        return a[j][q]

    # ---- per-state slices of the move-continuation arrays -----------------
    def _slices(self, board, pX, pO):
        es = empties(board)
        xch = [_place(board, c, 'X') for c in es]
        och = [_place(board, c, 'O') for c in es]
        WXcol = [max(self._vat(ch, j, pO) for ch in xch) for j in range(pX + 1)]
        WOrow = [min(self._vat(ch, pX, m) for ch in och) for m in range(pO + 1)]
        return es, xch, och, WXcol, WOrow

    def _best_bid_X(self, WXcol, WOrow, pX, pO):
        """X is the maximizer: bid = argmax_{bX} min over O's guarded response."""
        pmin = _prefix_min(WOrow)
        vals = []
        for bX in range(pX + 1):
            a = WXcol[pX - bX]
            if bX > pO:
                inner = a
            else:
                inner = 0.5 * (a + WOrow[pO - bX])     # tie
                if bX >= 1:
                    inner = min(inner, a)               # O underbids -> X wins
                if bX + 1 <= pO:
                    inner = min(inner, pmin[pO - bX - 1])  # O overbids minimally
            vals.append(inner)
        best = max(vals)
        bids = [b for b, v in enumerate(vals) if abs(v - best) < EPS]
        return bids, best

    def _best_bid_O(self, WXcol, WOrow, pX, pO):
        """O is the minimizer: bid = argmin_{bO} max over X's guarded response."""
        pmax = _prefix_max(WXcol)
        vals = []
        for bO in range(pO + 1):
            if bO > pX:
                inner = WOrow[pO - bO]
            else:
                inner = 0.5 * (WXcol[pX - bO] + WOrow[pO - bO])    # tie
                if bO >= 1:
                    inner = max(inner, WOrow[pO - bO])             # X underbids -> O wins
                if bO + 1 <= pX:
                    inner = max(inner, pmax[pX - bO - 1])          # X overbids -> X wins
            vals.append(inner)
        best = min(vals)
        bids = [b for b, v in enumerate(vals) if abs(v - best) < EPS]
        return bids, best

    # ---- public API -------------------------------------------------------
    def best_move(self, board, my_mark, my_budget, opp_budget) -> Move:
        board = _norm(board)
        empty = (EMPTY,) * 9

        if board == empty or my_mark is None:
            if board != empty:
                raise ValueError('my_mark=None is only for the empty board (opening)')
            return self._opening(my_budget, opp_budget)

        if terminal_value(board) is not None:
            raise ValueError('game is already over on this board')
        if my_mark == 'X':
            pX, pO = my_budget, opp_budget
        elif my_mark == 'O':
            pX, pO = opp_budget, my_budget
        else:
            raise ValueError("my_mark must be 'X', 'O', or None")
        if not (0 <= pX <= self.cap and 0 <= pO <= self.cap):
            raise ValueError(f'budgets must be in [0, {self.cap}]')

        es, xch, och, WXcol, WOrow = self._slices(board, pX, pO)

        if my_mark == 'X':
            bids, val = self._best_bid_X(WXcol, WOrow, pX, pO)
            win_prob = val
            jx = pX - bids[0]
            place = max(range(len(es)), key=lambda i: float(self._vat(xch[i], jx, pO)))
        else:
            bids, val = self._best_bid_O(WXcol, WOrow, pX, pO)
            win_prob = 1.0 - val
            jo = pO - bids[0]
            place = min(range(len(es)), key=lambda i: float(self._vat(och[i], pX, jo)))

        return Move(bid=bids[0], all_optimal_bids=bids, win_probability=win_prob,
                    place_if_win=es[place])

    def _opening(self, my_budget, opp_budget) -> Move:
        if my_budget != opp_budget:
            raise ValueError('opening (empty board) must have equal budgets')
        cap, oppB = my_budget, opp_budget
        empty = (EMPTY,) * 9
        xcells = [_place(empty, c, 'X') for c in range(9)]
        # WXr[j] = value of being X with budget j vs O with full budget; best first cell
        WXr, best_cell = [], []
        for j in range(cap + 1):
            i = max(range(9), key=lambda c: float(self._vat(xcells[c], j, oppB)))
            WXr.append(float(self._vat(xcells[i], j, oppB)))
            best_cell.append(i)

        def g(b1, b2):
            if b1 > b2:
                return WXr[cap - b1]
            if b1 < b2:
                return 1.0 - WXr[cap - b2]
            return 0.5

        vals = [min(g(b1, b2) for b2 in range(cap + 1)) for b1 in range(cap + 1)]
        best = max(vals)
        bids = [b for b, v in enumerate(vals) if abs(v - best) < EPS]
        place = best_cell[cap - bids[0]]
        return Move(bid=bids[0], all_optimal_bids=bids, win_probability=best,
                    place_if_win=place, note='opening: win the auction -> you become X')


# ---- drop-in engine strategy (for the tournament sanity check) ------------
try:
    import strategies

    class SolvedStrategy(strategies.Strategy):
        name = 'Solved'

        def __init__(self, opt):
            self.opt = opt
            self._stash = {}   # board -> Move, set at bid() and read at place() (same round)

        def bid(self, view, rng):
            m = self.opt.best_move(view.board, view.my_mark,
                                   view.my_budget, view.opp_budget)
            self._stash[view.board] = m
            return m.bid

        def place(self, view, rng):
            # the engine builds the place-view with the SAME board as this round's bid
            return self._stash[view.board].place_if_win
except ImportError:
    pass


if __name__ == '__main__':
    import random
    from engine import play_game
    from strategies import big_roster

    s = OptimalStrategy(cap=100)

    print('\n--- Goal 1: opening ---')
    print(s.best_move('.........', None, 100, 100))

    print('\n--- example mid-game queries (Goal 2) ---')
    examples = [
        ('....X....', 'O', 100, 100, 'opp played X@center; you are O, equal budgets'),
        ('XX.O.....', 'X', 80, 100, 'you are X with an open two-in-a-row, but poorer'),
        ('XX.O.....', 'O', 100, 80, 'you are O facing X two-in-a-row, richer'),
        ('X...O...X', 'X', 50, 50, 'you are X, fork available, equal budgets'),
    ]
    for b, mk, mb, ob, desc in examples:
        print(f'  [{mk}] {b}  me={mb} opp={ob}  ({desc})')
        print('       ->', s.best_move(b, mk, mb, ob))

    print('\n--- tournament sanity: Solved vs heuristic bots (40 games each) ---')
    solved = SolvedStrategy(s)
    for bot in big_roster():
        score = 0.0
        for seed in range(40):
            rec = play_game(solved, bot, random.Random(7000 + seed))
            score += 1.0 if rec['result'] == 'P' else (0.5 if rec['result'] == 'draw' else 0.0)
        print(f'  Solved vs {bot.name:12s}: {score / 40:.3f} score/game')
