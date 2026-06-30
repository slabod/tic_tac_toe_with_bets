"""Exhaustive tests for the TTTB engine and strategies.

Run:  python3 -m unittest test_ttt -v      (or: python3 test_ttt.py)

Covers every rule/mechanism:
  - win detection on all 8 lines; winning_cell; empties
  - auction resolution: first-price (winner pays OWN bid), loser pays nothing,
    tie -> fair coin, bid clamping to current budget
  - mark assignment fixed by the first auction; winner places its own mark
  - moving several times in a row; immediate win ends the game; draw on full board
  - placement legality enforcement
  - tactical_place priority ladder; _threats_after
  - per-strategy bid formulas and bid bounds
  - reproducibility (same seed -> same game)
  - statistical: coin fairness, self-play seat symmetry
  - fuzz: full invariant check over many random games
"""

import random
import unittest

import engine
from engine import (View, EMPTY, LINES, empties, is_win, winning_cell,
                    play_game)
import strategies
from strategies import (tactical_place, _threats_after,
                        RandomBot, AllInBot, ZeroBot, FracBot, TacticalBot,
                        BudgetAwareBot, ThreatBot, GuaranteeBot, JitterFracBot,
                        UniformFracBot, MixedBot, RandThreatBot, ConstBot,
                        big_roster)

RNG = random.Random(12345)


def b(s):
    """Board tuple from a 9-char string, '.' = empty."""
    assert len(s) == 9
    return tuple(s)


def mkview(board, my_mark='X', opp_mark='O', my_budget=100, opp_budget=100,
           me='P', opp='V', round_no=1):
    return View(b(board) if isinstance(board, str) else board,
                me, opp, my_mark, opp_mark, my_budget, opp_budget, round_no)


# --------------------------------------------------------------------------- #
# test-only strategies
# --------------------------------------------------------------------------- #
class ScriptedBot(strategies.Strategy):
    """Wins exactly the rounds in `win_rounds` (bids 1 vs the opponent's 0) and
    places into `cells` in win order. Lets a test drive a fully deterministic game."""

    def __init__(self, win_rounds, cells, name='Scripted'):
        self.win_rounds = set(win_rounds)
        self.cells = list(cells)
        self._i = 0
        self.name = name

    def bid(self, view, rng):
        return 1 if view.round_no in self.win_rounds else 0

    def place(self, view, rng):
        c = self.cells[self._i]
        self._i += 1
        return c


class CheatOverbidBot(strategies.Strategy):
    name = 'CheatOverbid'

    def bid(self, view, rng):
        return 10 ** 9           # absurd; must be clamped to current budget


class FixedCellBot(strategies.Strategy):
    """Always bids `k`, always tries to place `cell` (to provoke illegal placement)."""

    def __init__(self, cell, k):
        self.cell, self.k, self.name = cell, k, f'Fixed{cell}'

    def bid(self, view, rng):
        return self.k

    def place(self, view, rng):
        return self.cell


class BidScriptBot(strategies.Strategy):
    """Bids a scripted amount per round (default 0); always places into the lowest
    empty cell, so placement stays legal no matter who wins later rounds."""

    def __init__(self, plan, name='BidScript'):
        self.plan, self.name = plan, name

    def bid(self, view, rng):
        return self.plan.get(view.round_no, 0)

    def place(self, view, rng):
        return empties(view.board)[0]


# --------------------------------------------------------------------------- #
class TestWinDetection(unittest.TestCase):
    def test_all_lines(self):
        for line in LINES:
            board = ['.'] * 9
            for i in line:
                board[i] = 'X'
            self.assertTrue(is_win(tuple(board), 'X'), line)
            self.assertFalse(is_win(tuple(board), 'O'), line)

    def test_no_false_positive(self):
        self.assertFalse(is_win(b('XX.......'), 'X'))
        self.assertFalse(is_win(b('XXO......'), 'X'))   # blocked row
        self.assertFalse(is_win(b('.' * 9), 'X'))
        self.assertFalse(is_win(b('XOXOXOXOX'), 'O'))   # checkerboard, no O line
        self.assertTrue(is_win(b('XOXOXOXOX'), 'X'))    # X has both diagonals here


class TestWinningCell(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(winning_cell(b('XX.......'), 'X'), 2)
        self.assertEqual(winning_cell(b('X.X......'), 'X'), 1)
        self.assertEqual(winning_cell(b('O..O.....'), 'O'), 6)   # col 0
        self.assertEqual(winning_cell(b('X...X....'), 'X'), 8)   # main diag

    def test_none_when_blocked_or_absent(self):
        self.assertIsNone(winning_cell(b('XXO......'), 'X'))     # third is O
        self.assertIsNone(winning_cell(b('.' * 9), 'X'))
        self.assertIsNone(winning_cell(b('X........'), 'X'))     # only one mark
        self.assertIsNone(winning_cell(b('XXX......'), 'X'))     # already 3, no empty

    def test_empties(self):
        self.assertEqual(empties(b('X.O.X.O.X')), [1, 3, 5, 7])
        self.assertEqual(empties(b('XXXXXXXXX')), [])


class TestAuctionResolution(unittest.TestCase):
    def test_first_price_and_loser_pays_zero(self):
        # R1: P 30 > V 10 -> P wins, pays its OWN 30; V (loser) pays nothing.
        # R2: V 50 > P 0  -> V wins, pays 50; P (loser) pays nothing.
        P = BidScriptBot({1: 30}, 'P')
        V = BidScriptBot({1: 10, 2: 50}, 'V')
        rec = play_game(P, V, random.Random(1))
        r1, r2 = rec['rounds'][0], rec['rounds'][1]
        self.assertEqual(r1['winner'], 'P')
        self.assertEqual((r1['budget_P'], r1['budget_V']), (70, 100))  # only P paid 30
        self.assertEqual(r2['winner'], 'V')
        self.assertEqual((r2['budget_P'], r2['budget_V']), (70, 50))   # only V paid 50

    def test_higher_bid_wins(self):
        P = BidScriptBot({1: 1}, 'P')
        V = BidScriptBot({2: 1}, 'V')
        rec = play_game(P, V, random.Random(1))
        self.assertEqual(rec['rounds'][0]['winner'], 'P')   # 1 > 0
        self.assertEqual(rec['rounds'][1]['winner'], 'V')   # 0 < 1

    def test_bid_clamped_to_budget(self):
        rec = play_game(CheatOverbidBot(), ZeroBot(), random.Random(2))
        for r in rec['rounds']:
            self.assertLessEqual(r['bid_P'], 100)
            self.assertGreaterEqual(r['budget_P'], 0)
            self.assertGreaterEqual(r['budget_V'], 0)
        # R1: overbid clamped to 100, P pays everything
        self.assertEqual(rec['rounds'][0]['bid_P'], 100)
        self.assertEqual(rec['rounds'][0]['budget_P'], 0)

    def test_negative_and_garbage_bid_become_zero(self):
        self.assertEqual(engine._clamp_bid(-5, 100), 0)
        self.assertEqual(engine._clamp_bid(None, 100), 0)
        self.assertEqual(engine._clamp_bid(3.9, 100), 3)
        self.assertEqual(engine._clamp_bid(999, 100), 100)


class TestMarkAssignment(unittest.TestCase):
    def test_first_auction_winner_is_X_forever(self):
        # V wins the first auction -> V is X for the whole game.
        P = ScriptedBot({2, 3}, [3, 6], 'P')          # wins R2,R3 -> places O
        V = ScriptedBot({1, 4, 5, 6, 7, 8, 9}, [0, 1, 2], 'V')  # wins R1 -> X
        rec = play_game(P, V, random.Random(3))
        self.assertEqual(rec['x_player'], 'V')
        self.assertEqual(rec['o_player'], 'P')
        for r in rec['rounds']:
            expected = 'X' if r['winner'] == 'V' else 'O'
            self.assertEqual(r['mark'], expected)


class TestSequencingTerminal(unittest.TestCase):
    def test_move_many_times_in_a_row_and_immediate_win(self):
        # P outbids 0 every round -> wins R1,R2,R3 in a row, completes top row at R3.
        P = ScriptedBot({1, 2, 3}, [0, 1, 2], 'P')
        V = ScriptedBot(set(), [], 'V')
        rec = play_game(P, V, random.Random(4))
        self.assertEqual(rec['result'], 'P')
        self.assertEqual(len(rec['rounds']), 3)          # game stopped at the win
        self.assertTrue(all(r['winner'] == 'P' for r in rec['rounds']))
        self.assertEqual(rec['rounds'][-1]['board'], 'XXX......')

    def test_draw_fills_board(self):
        # Final board (no line):  X O X / O O X / X X O
        #   X at 0,2,5,6,7   O at 1,3,4,8 ; round-1 winner = P = X.
        P = ScriptedBot({1, 3, 6, 7, 8}, [0, 2, 5, 6, 7], 'P')
        V = ScriptedBot({2, 4, 5, 9}, [1, 3, 4, 8], 'V')
        rec = play_game(P, V, random.Random(5))
        self.assertEqual(rec['result'], 'draw')
        self.assertEqual(len(rec['rounds']), 9)
        final = rec['rounds'][-1]['board']
        self.assertEqual(final, 'XOXOOXXXO')
        self.assertFalse(is_win(tuple(final), 'X'))
        self.assertFalse(is_win(tuple(final), 'O'))

    def test_zero_vs_zero_terminates(self):
        for seed in range(20):
            rec = play_game(ZeroBot(), ZeroBot(), random.Random(seed))
            self.assertIn(rec['result'], ('P', 'V', 'draw'))
            self.assertLessEqual(len(rec['rounds']), 9)
            self.assertTrue(all(r['tie'] for r in rec['rounds']))   # all 0 == 0


class TestPlacementLegality(unittest.TestCase):
    def test_illegal_placement_raises(self):
        # FixedCellBot bids 1 (> Zero's 0), wins every round, keeps trying cell 0.
        with self.assertRaises(ValueError):
            play_game(FixedCellBot(0, 1), ZeroBot(), random.Random(6))


class TestThreatsAfter(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(_threats_after(b('.' * 9), 0, 'X'), 0)
        self.assertEqual(_threats_after(b('X........'), 1, 'X'), 1)     # makes (0,1,2)
        self.assertEqual(_threats_after(b('.X.X.....'), 0, 'X'), 2)     # fork at 0


class TestTacticalPlace(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(0)

    def test_take_the_win(self):
        self.assertEqual(tactical_place(mkview('XX.......', 'X', 'O'), self.rng), 2)

    def test_win_beats_block(self):
        # X can win at 2; O could win at 5. Must take the win (2).
        self.assertEqual(tactical_place(mkview('XX.OO....', 'X', 'O'), self.rng), 2)

    def test_block_opponent(self):
        # X cannot win; O threatens at 2 -> block at 2.
        self.assertEqual(tactical_place(mkview('OO.X.....', 'X', 'O'), self.rng), 2)

    def test_center_on_empty(self):
        self.assertEqual(tactical_place(mkview('.' * 9, 'X', 'O'), self.rng), 4)

    def test_make_fork(self):
        # X at 0 and 8, O at center. X to move -> fork at corner 2 or 6.
        out = {tactical_place(mkview('X...O...X', 'X', 'O'), random.Random(s))
               for s in range(30)}
        self.assertTrue(out <= {2, 6} and out, out)

    def test_block_fork(self):
        # O at 0 and 8, X at center. No immediate win/block; X must occupy O's
        # fork cell (corner 2 or 6).
        out = {tactical_place(mkview('O...X...O', 'X', 'O'), random.Random(s))
               for s in range(30)}
        self.assertTrue(out <= {2, 6} and out, out)


class TestStrategyBids(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(0)

    def test_frac(self):
        self.assertEqual(FracBot(0.25).bid(mkview('.' * 9, my_budget=100), self.rng), 25)
        self.assertEqual(FracBot(0.25).bid(mkview('.' * 9, my_budget=37), self.rng), 9)
        self.assertEqual(FracBot(1 / 3).bid(mkview('.' * 9, my_budget=99), self.rng), 33)

    def test_allin_zero(self):
        self.assertEqual(AllInBot().bid(mkview('.' * 9, my_budget=80), self.rng), 80)
        self.assertEqual(ZeroBot().bid(mkview('.' * 9, my_budget=80), self.rng), 0)

    def test_tactical(self):
        t = TacticalBot()
        # round 1 (no mark yet): budget // 5
        self.assertEqual(t.bid(mkview('.' * 9, None, None, my_budget=100), self.rng), 20)
        # I can win -> all in
        self.assertEqual(t.bid(mkview('XX.......', 'X', 'O', my_budget=60), self.rng), 60)
        # must block -> all in
        self.assertEqual(t.bid(mkview('OO.......', 'X', 'O', my_budget=60), self.rng), 60)
        # quiet -> budget // 10
        self.assertEqual(t.bid(mkview('X........', 'X', 'O', my_budget=60), self.rng), 6)

    def test_guarantee(self):
        g = GuaranteeBot()
        # decisive: opp_budget + 1, capped at my_budget
        self.assertEqual(g.bid(mkview('XX.......', 'X', 'O', my_budget=50, opp_budget=30),
                               self.rng), 31)
        self.assertEqual(g.bid(mkview('XX.......', 'X', 'O', my_budget=20, opp_budget=80),
                               self.rng), 20)
        # round 1: opp_budget // 3 + 1
        self.assertEqual(g.bid(mkview('.' * 9, None, None, my_budget=100, opp_budget=100),
                               self.rng), 34)

    def test_const_bid_value(self):
        self.assertEqual(ConstBot(7).bid(mkview('.' * 9, my_budget=3), self.rng), 7)  # pre-clamp

    def test_randomized_bids_in_range(self):
        bots = [RandomBot(), JitterFracBot(1 / 3, 0.15), UniformFracBot(0.1, 0.5),
                MixedBot(0.3, 1.0, 0.1), RandThreatBot(), BudgetAwareBot(),
                ThreatBot(0.5, 0.1), GuaranteeBot()]
        rng = random.Random(7)
        for bot in bots:
            for budget in (0, 1, 5, 37, 100):
                for mark in (('X', 'O'), (None, None)):
                    v = mkview('X.O......', mark[0], mark[1], my_budget=budget,
                               opp_budget=50)
                    for _ in range(50):
                        bid = bot.bid(v, rng)
                        self.assertTrue(0 <= bid <= budget,
                                        f'{bot.name} bid {bid} out of [0,{budget}]')


class TestReproducibility(unittest.TestCase):
    def test_same_seed_same_game(self):
        a, c = TacticalBot(), RandomBot()
        r1 = play_game(a, c, random.Random(999))
        r2 = play_game(a, c, random.Random(999))
        self.assertEqual(r1, r2)


class TestStatistical(unittest.TestCase):
    def test_coin_is_fair(self):
        # Const5 vs Const5: round 1 is always a tie -> coin decides X.
        n, xp = 4000, 0
        for s in range(n):
            rec = play_game(ConstBot(5), ConstBot(5), random.Random(10_000 + s))
            xp += (rec['x_player'] == 'P')
        self.assertAlmostEqual(xp / n, 0.5, delta=0.03)

    def test_self_play_no_seat_bias(self):
        # Identical strategy on both seats -> symmetric -> P wins ~50% (draws = 0.5).
        n, sc = 3000, 0.0
        for s in range(n):
            rec = play_game(FracBot(0.25), FracBot(0.25), random.Random(50_000 + s))
            sc += 1.0 if rec['result'] == 'P' else (0.5 if rec['result'] == 'draw' else 0)
        self.assertAlmostEqual(sc / n, 0.5, delta=0.03)


class TestFuzzInvariants(unittest.TestCase):
    def test_invariants_over_many_games(self):
        roster = big_roster()
        rng = random.Random(2024)
        for g in range(2000):
            a = rng.choice(roster)
            c = rng.choice(roster)
            rec = play_game(a, c, random.Random(g))
            self._check(rec)

    def _check(self, rec):
        self.assertIn(rec['result'], ('P', 'V', 'draw'))
        n = len(rec['rounds'])
        self.assertTrue(1 <= n <= 9)
        self.assertEqual({rec['x_player'], rec['o_player']}, {'P', 'V'})
        xp = rec['x_player']

        board = ['.'] * 9
        bud = {'P': 100, 'V': 100}
        for idx, r in enumerate(rec['rounds'], 1):
            self.assertEqual(r['round'], idx)
            w = r['winner']
            self.assertIn(w, ('P', 'V'))
            # tie flag consistent with bids
            self.assertEqual(r['tie'], r['bid_P'] == r['bid_V'])
            # winner is the strict higher bidder when not a tie
            if not r['tie']:
                self.assertEqual(r['bid_P'] > r['bid_V'], w == 'P')
            # bids within budget BEFORE paying
            self.assertTrue(0 <= r['bid_P'] <= bud['P'])
            self.assertTrue(0 <= r['bid_V'] <= bud['V'])
            # winner pays its OWN bid; loser pays nothing
            paid = r['bid_P'] if w == 'P' else r['bid_V']
            bud[w] -= paid
            self.assertEqual((bud['P'], bud['V']), (r['budget_P'], r['budget_V']))
            self.assertTrue(bud['P'] >= 0 and bud['V'] >= 0)
            # mark is the winner's fixed mark
            self.assertEqual(r['mark'], 'X' if w == xp else 'O')
            # placement legal
            c = r['cell']
            self.assertTrue(0 <= c <= 8 and board[c] == '.')
            board[c] = r['mark']
            self.assertEqual(''.join(board), r['board'])
            # no premature termination: a win may appear ONLY on the last round
            won = is_win(tuple(board), 'X') or is_win(tuple(board), 'O')
            if idx < n:
                self.assertFalse(won, f'win at round {idx} but game continued')

        # terminal correctness
        if rec['result'] == 'draw':
            self.assertEqual(n, 9)
            self.assertFalse(is_win(tuple(board), 'X'))
            self.assertFalse(is_win(tuple(board), 'O'))
        else:
            wmark = 'X' if rec['result'] == xp else 'O'
            self.assertTrue(is_win(tuple(board), wmark))
        # final budgets recorded correctly
        self.assertEqual(rec['final_budget'], bud)


if __name__ == '__main__':
    unittest.main(verbosity=2)
