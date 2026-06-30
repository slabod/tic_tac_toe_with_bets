# Tic-Tac-Toe with Bets — optimal-play solver

A complete game-theoretic solver for **"tic-tac-toe with bets"**: a 3×3 tic-tac-toe
in which the right to move each round is bought through a simultaneous sealed-bid
auction. This repo contains the game engine, a set of heuristic bots and a
tournament harness, an exact solver, and a ready-to-use interface that returns the
**optimal move for any position**.

> **TL;DR.** The game is *fully solvable in pure (deterministic) strategies*. The
> value from the start is exactly **½**. The optimal opening is to **bid 28–30 of
> your 100 tugriks (~29%) and place the first X in the center**. The solved policy
> **beats every heuristic bot 100%** while scoring **½ against itself**. For the
> full analysis, tables and plots see **[docs/FINDINGS.md](docs/FINDINGS.md)**.

---

## 1. The game (problem formulation)

- A 3×3 board. Two players each start with a budget of **100 tugriks** (integer).
- Cells are indexed row-major:

  ```
   0 | 1 | 2
  ---+---+---
   3 | 4 | 5
  ---+---+---
   6 | 7 | 8
  ```

- **Each round is a first-price auction for the right to move.** Both players
  *simultaneously* submit a **sealed integer bid** in `[0, current budget]`. Bids
  are then revealed:
  - the **higher bidder wins** the right to move and **pays its own bid** (first
    price); the **loser pays nothing**;
  - **ties are broken by a fair coin** (the winner still pays its bid).
- **Roles are fixed by the first auction:** the winner of the *first* auction plays
  **X for the entire game**, the other plays **O**. From then on, the auction winner
  places **its own fixed mark** in any empty cell. A player who wins several
  auctions in a row simply moves several times in a row.
- **Winning:** the first player to make **3-in-a-row** of its own mark wins. If the
  board fills with no line, it is a **draw**. **Leftover money is worthless.**
- **Objective:** maximize the **expected score** — `win = 1, draw = ½, loss = 0`
  (so both a draw and a tie-coin contribute ½). Because the game is symmetric and
  zero-sum, this is the natural value to optimize.

Since the within-round bids are simultaneous, this is a **two-player zero-sum
stochastic game with simultaneous moves**. The state is `(board, p_X, p_O)` where
`p_X, p_O` are the two budgets (public — they are derivable from the revealed bid
history). Budgets are integers in `0..100`.

### Solution concept

Restricting players to **pure** strategies, a simultaneous-move game need not have a
pure saddle point, so we compute the **security bracket**: the lower value `L`
(what the mover-buyer can guarantee against a worst-case opponent, `max-min` over
bids) and the upper value `U` (`min-max`). Always `L ≤ V ≤ U`, and a pure saddle
exists exactly where `L = U`.

**Result of this project:** `L = U` at *every* reachable state (verified
exhaustively at cap = 100 over all 113,149,492 states). The game is therefore
**fully pure-strategy solvable** — mixing is never required, and the security
policy *is* optimal play.

---

## 2. Headline results

| question | answer |
|---|---|
| Value of the game from the start | **½** (by symmetry; confirmed) |
| Optimal opening bid | **28–30 tugriks** (~29% of bankroll) — all three are equally optimal |
| Optimal first placement | **center** (cell 4) |
| Is mixing ever needed? | **No** — `L = U` at all states; the game is pure-solvable |
| Does the optimal policy beat the bots? | **Yes — 100% vs all 22 heuristic bots**; **½ in self-play** |
| Best simple heuristic | bid a **constant ~25–33%** of your budget each round |

**The optimal opening at a glance** — the game value a bidder secures as a function of
its first bid (against best play), flat at exactly ½ over bids 28–30:

![Optimal opening bid vs game value](docs/img/opening_value.png)

See **[docs/FINDINGS.md](docs/FINDINGS.md)** for the full game-theoretic discussion,
the 10 120-game tournament, plots, and solver performance/verification details.

---

## 3. Repository layout

| file | role |
|---|---|
| `engine.py` | **Game engine / referee.** The single source of truth for the rules: `View`, `play_game`, `is_win`, `winning_cell`, `empties`, bid resolution, mark assignment, terminal/payoff logic. Everything else builds on it. |
| `strategies.py` | **Heuristic bot agents** (`RandomBot`, `AllInBot`, `ZeroBot`, `FracBot`, `ThreatBot`, `GuaranteeBot`, …) sharing one tactically-competent placement rule `tactical_place`, plus `default_roster()` / `big_roster()`. Used to build intuition and to sanity-check the solver. |
| `play.py` | **Small tournament** (7 bots, 84 games) + engine sanity checks; writes `games/game_histories.md`, `games.jsonl`, `tournament_stats.md`. |
| `play_big.py` | **Large tournament** (22 bots, ~10 120 games) with rich analytics (leaderboard, fraction curve, intransitivity cycles, head-to-head); writes `games/big_*`. |
| `solver.py` | **Reference solver** (pure Python): layered backward induction over `(board, p_X, p_O)` computing both security channels `L` and `U`. Clear and slow; the correctness spec. |
| `solver_np.py` | **numpy-vectorized solver** for the full `cap = 100` run (same algorithm, vectorized over the budget axes). Bit-exact vs `solver.py`. |
| `solver_ref.py` | **Exact brute-force oracle** (`fractions.Fraction`, full bid matrix, no shortcuts). Used to validate the optimized solvers at small budgets. |
| `tttb_strategy.py` | **The optimal-play interface** — `OptimalStrategy.best_move(...)` (see §4), plus a `SolvedStrategy` engine wrapper and a transparent solve cache. |
| `analyze.py` | Characterizes the `cap = 100` solution: root value, optimal opening, and the exhaustive duality-gap scan. |
| `make_plots.py` | Regenerates the figures in `docs/img/`. |
| `test_ttt.py` | Engine tests (31): rules, auction resolution, mark assignment, terminal cases, fuzz invariants. |
| `test_solver.py` | Solver tests: per-state agreement with the oracle, `L ≤ U`, monotonicity, stage-collapse, edge cases. |
| `test_strategy.py` | Interface tests vs the oracle (win-probability, X/O role mapping, bid-optimality). |
| `games/` | Tournament outputs (histories + stats). **Not in git** — generated by `play.py` / `play_big.py`; see §5. |
| `docs/FINDINGS.md`, `docs/img/` | Detailed write-up and figures. |
| `tttb_cache_cap100.npz` | Auto-generated solve cache (~6 MB; **not in git**; see §4). |

### Environment

The solver uses **numpy**; the figures use **matplotlib**. On the development
machine the base `python3` (Homebrew 3.14) has neither, so the solver scripts are
run with the venv interpreter:

```bash
~/.venvs/main/bin/python <script>.py      # has numpy + matplotlib
python3 -m unittest test_ttt              # engine tests need no numpy
```

Any Python ≥ 3.10 with `numpy` (and `matplotlib` for plots) works.

---

## 4. Using the interface (get the optimal move for a position)

```python
from tttb_strategy import OptimalStrategy

s = OptimalStrategy()          # first run: solve (~85 s) + write a 6 MB cache;
                               # later runs: load the cache (~0.1 s)

# Opening (empty board — you have no mark yet and bid for the first move):
s.best_move('.........', my_mark=None, my_budget=100, opp_budget=100)
#  -> bid 28..30  (win prob 0.5000);  if you win, place at cell 4 (row 1, col 1)

# Mid-game: you are X with 80 tugriks, opponent (O) has 100, board:
#   X X .
#   O . .
#   . . .
s.best_move('XX.O.....', my_mark='X', my_budget=80, opp_budget=100)
#  -> bid 31..80  (win prob 1.0000);  if you win, place at cell 2 (row 0, col 2)
```

### `best_move(board, my_mark, my_budget, opp_budget) -> Move`

| argument | meaning |
|---|---|
| `board` | 9-char string (or 9-tuple) of `'X'`/`'O'`/`'.'`, cells `0..8` row-major. `'_'` and `' '` are accepted as empty. |
| `my_mark` | your mark, `'X'` or `'O'`. Use **`None` on the empty board** — that is the opening, where you bid for the first move (and become X if you win it). |
| `my_budget`, `opp_budget` | your and the opponent's remaining budgets, integers in `0..100`. |

Returns a `Move`:

| field | meaning |
|---|---|
| `bid` | the recommended sealed bid to submit **this round**. |
| `all_optimal_bids` | every equally-optimal bid (any one secures the value; e.g. the opening band `[28,29,30]`). |
| `win_probability` | **your** expected score under optimal play (`win=1, draw=½, loss=0`). |
| `place_if_win` | the cell `0..8` to place **your** mark **if you win this round's auction**. |

`Move` prints human-readably, e.g.
`bid 31..80 (win prob 1.0000); if you win, place at cell 2 (row 0, col 2)`.

Notes:
- One `best_move` call gives the complete decision for the round: the sealed bid to
  submit, and where to place if the auction is won. (If you lose the auction you do
  not place; call `best_move` again next round with the updated board/budgets.)
- The cache (`tttb_cache_cap100.npz`) is created automatically next to the module on
  the first solve and reused afterwards. Pass `cache_path=None` to disable it, or an
  explicit path to relocate it. A `cap`/version tag triggers a clean re-solve on
  mismatch.

### Dropping the optimal policy into the engine

`SolvedStrategy` wraps the interface as an `engine` strategy, so it can play in the
tournament harness:

```python
from engine import play_game
from tttb_strategy import OptimalStrategy, SolvedStrategy
import random
s = OptimalStrategy()
rec = play_game(SolvedStrategy(s), SolvedStrategy(s), random.Random(0))   # scores ~½
```

---

## 5. Reproducing everything

```bash
# tests
python3 -m unittest test_ttt -v                         # engine (no numpy)
~/.venvs/main/bin/python -m unittest test_solver -v      # solver vs exact oracle
~/.venvs/main/bin/python -m unittest test_strategy -v    # interface vs oracle

# play & analyze  (these rebuild the game histories under games/)
python3 play.py                                          # small tournament (84 games)  -> games/{game_histories.md, games.jsonl, tournament_stats.md}
~/.venvs/main/bin/python play_big.py                     # 10 120-game tournament       -> games/{big_histories.md, big_games.jsonl, big_stats.md}
~/.venvs/main/bin/python solver_np.py                    # full cap=100 solve + opening
~/.venvs/main/bin/python analyze.py                      # root value + exhaustive gap scan
~/.venvs/main/bin/python make_plots.py                   # regenerate docs/img/*.png
```

---

See **[docs/FINDINGS.md](docs/FINDINGS.md)** for the detailed findings: which
strategies work and why, the game-theoretic interpretation, the solver's
efficiency/optimality and compute cost, and the verification.
