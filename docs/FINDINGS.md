# Findings — Tic-Tac-Toe with Bets

Detailed results for the project. For the rules, repository layout and the
interface, see the top-level [README](../README.md). All values below are exact
(every game value is a dyadic rational `k/2ᵐ` with `m ≤ 9`, so float64/float32
represent them without error).

**Contents**
1. [The optimal solution](#1-the-optimal-solution)
2. [The optimal solver completely beat the bots](#2-the-optimal-solver-completely-beat-the-bots)
3. [Which strategies work, and why](#3-which-strategies-work-and-why)
4. [The solver: efficiency, optimality, compute cost](#4-the-solver-efficiency-optimality-compute-cost)
5. [Other conclusions](#5-other-conclusions)

---

## 1. The optimal solution

### 1.1 Value and opening

- **Game value from the start = ½** (forced by symmetry; confirmed exactly).
- **Optimal opening: bid 28, 29, or 30 tugriks (~29% of 100) and place the first X
  in the center.** All three bids are equally optimal and the play is *opponent-proof*
  (it is a genuine pure saddle: lower value = upper value = ½ at the root).

**The value of a *bid*, not of being X.** What you optimize is the guaranteed value
of the **bid itself**, `m(b)`, against a best-responding opponent:

```
m(b) = min over the opponent's reply of:
         you win the auction  ->  become X with budget 100-b
         tie                  ->  coin (½)
         opponent overbids    ->  it becomes X, you are O
```

Plotted directly, the game value `m(b)` is **flat at exactly ½ over bids 28–30** and
drops off sharply on either side (27 → ⅜, 31 → 5⁄16):

![Opening bid vs game value](img/opening_value.png)

**Why the three bids tie at ½ — even though the budget-70/71/72 values do *not*.**
This is the subtle point. Let `WXr[j]` be the value of being X *given you won the
auction* at a price leaving budget `j` (opponent on the full 100). `WXr` is **not** the
value of a bid — it assumes you won. It is a sharp S-curve: X is lost (0) up to budget
67, flat at ½ over `{70, 71}`, a forced win (1) from 74:

| X-budget after paying `j` | ≤67 | 68 | 69 | **70** | **71** | 72 | 73 | ≥74 |
|---|---|---|---|---|---|---|---|---|
| `WXr[j]` (value of X *if you won*) | 0 | 0.125 | 0.3125 | **0.5** | **0.5** | 0.625 | 0.883 | 1 |

The bid value `m(b)` clamps `WXr` with the opponent's reply, so the three optimal bids
reach ½ for **different binding reasons**:

- **bid 30** (→ budget 70): if you win, `WXr[70] = ½` — the *win* is the binding term.
- **bid 29** (→ budget 71): `WXr[71] = ½` — same.
- **bid 28** (→ budget 72): winning *would* give `WXr[72] = 5⁄8 > ½`, **but the opponent
  won't let you win that cheaply** — it overbids to 29, becomes X itself at budget 71
  (`WXr[71] = ½`), leaving you `1 − ½ = ½` as O. Here the *opponent's overbid* binds,
  not the win — which is exactly why `WXr[72] ≠ ½` yet bid 28 still secures ½.

Formally `m(b) = ½` iff `WXr[100−b] ≥ ½` (winning is not a loss) **and** `WXr[99−b] ≤ ½`
(a one-tugrik overbid does not hand the opponent a winning X). The S-curve crosses ½
over budgets `{70, 71}`, and this two-sided window gives exactly `b ∈ {28, 29, 30}`.

Intuition: the first move is an advantage, but in equilibrium its *price* equals its
*worth* — pay ~29 and the position is a fair ½; pay less and the opponent outbids you,
pay more and you are too poor afterwards.

### 1.2 The game is fully pure-strategy solvable

The headline structural result:

> **`L = U` at every reachable state.** The maximum duality gap `U − L` over all
> **113 149 492** states (cap = 100) is **exactly 0**. A pure saddle point exists at
> *every* node — **mixing is never required**, and the security policy is optimal.

This is surprising: a simultaneous sealed-bid game is the textbook home of
matching-pennies, where pure equilibria fail. It holds here because the stage game's
special structure — **first-price, loser-pays-nothing, and value monotone in the
budgets** — removes the cyclic best-response: the value of winning decreases
smoothly with the price you pay, so the "fight for the move" has a stable saddle
price rather than a cycle.

(Practical consequence: the planned "if pure works, then do mixed" phase was
unnecessary — there is provably nothing for mixing to improve.)

### 1.3 Rich strategic structure

The auction makes the game far richer than plain tic-tac-toe:

- **Center + budget is a forced win.** X@center at *equal* budgets is winning, and it
  becomes a *forced* win (value 1) from a very small budget onward:

  | equal budget `b` | 2 | 3 | 4 | **6** | 10 | 50 | 100 |
  |---|---|---|---|---|---|---|---|
  | value to X (X@center) | 0.8125 | 0.961 | 0.969 | **1.0** | 1.0 | 1.0 | 1.0 |

- **Budget-drain beats material.** A player with an open two-in-a-row can force a win
  *even when poorer*: it bids enough to make the opponent **overpay to block**
  (draining them toward 0), then dominates the remaining auctions and forks. E.g. with
  an open two-in-a-row, X wins for sure at budgets `X=3, O=4` (poorer!), and only
  loses when far too poor (`X=1, O=4`).
- **Threats cost budget on both sides** — creating and defusing threats is the real
  economic engine of the game.

---

## 2. The optimal solver completely beat the bots

The exact optimal policy (`SolvedStrategy`) was played against
each of the 22 heuristic bots, 40 games each (880 games total):

| opponent | result |
|---|---|
| **all 22 bots** | **1.000 score/game — every single game won (0 draws, 0 losses)** |
| **Solved vs Solved (self-play, 300 games)** | **0.495 ≈ ½** |

The 100% sweep is genuine, not a bug — and the **self-play = ½** result proves it:
a correct optimal policy must draw *itself* at the game value ½ (an asymmetric or
buggy policy could not). Against the bots, the policy converts its ≥½ security
guarantee into certain wins because (a) the game rarely draws and (b) perfect play
punishes every suboptimal bid. For example, vs `AllIn` it simply waits one round
(AllIn blows its 100 on the first auction and is then steam-rolled); vs `Frac25` it
secures the decisive middle-column auctions while Frac25's fixed-fraction bids
shrink:

```
R1 P=28 V=25 -> Solved/X@center   R2 P=24 V=25 -> Frac25/O@2
R3 P=32 V=18 -> Solved/X@1        R4 P=40 V=18 -> Solved/X@7   => X wins column 1-4-7
```

---

## 3. Which strategies work, and why

To build intuition *before* solving the game exactly, we ran a **10 120-game
round-robin** of 22 heuristic bots (`play_big.py`, 40 games per matchup). The bots
share one tactically-competent *placement* rule, so the tournament isolates the
effect of the **bidding** policy. (These findings concern *heuristic* play; the exact
optimum is §1.)

### 3.1 The optimal spend rate is ~¼–⅓ of your budget

Constant-fraction bots (bid a fixed % of the current budget every round) trace a
clean **single-peaked** curve. Both extremes — hoard everything (`Zero`, bid 0) and
splurge everything (`AllIn`, bid 100%) — are catastrophic; the optimum is around
**20–33%**, peaking at 25%.

![Constant-fraction curve](img/fraction_curve.png)

| bid fraction | 0% | 10% | 20% | 25% | 33% | 40% | 50% | 67% | 75% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|
| score/game | 0.064 | 0.400 | **0.803** | **0.820** | **0.801** | 0.679 | 0.589 | 0.388 | 0.353 | 0.095 |

**Why:** the right to move is worth, on average, roughly a quarter of your bankroll.
Bid far above that and you win the move but go broke and cede the rest of the game;
bid far below and you lose the contested moves. The solver confirms this (§1): the
opening move is worth exactly **~29%** of the starting budget.

### 3.2 Leaderboard (top of 22)

| # | agent | score/game | # | agent | score/game |
|---|---|---|---|---|---|
| 1 | **Frac25** | **0.820** | 12 | Threat100/20 | 0.502 |
| 2 | Frac20 | 0.803 | 13 | Const10 | 0.451 |
| 3 | Frac33 | 0.801 | 14 | RandThreat | 0.440 |
| 4 | Threat50/10 | 0.761 | 15 | Frac10 | 0.400 |
| 5 | Const34 | 0.746 | 16 | Frac66 | 0.388 |
| 6 | Jit33 | 0.680 | 17 | Frac75 | 0.353 |
| 7 | Frac40 | 0.679 | 18 | Tactical | 0.311 |
| 8 | Unif10-50 | 0.632 | 19 | Random | 0.217 |
| 9 | Frac50 | 0.589 | 20 | Mix30 | 0.198 |
| 10 | Guarantee | 0.568 | 21 | AllIn | 0.095 |
| 11 | BudgetAware | 0.503 | 22 | Zero | 0.064 |

The strongest heuristics are simply "bid ~¼–⅓" and "concentrate budget on decisive
auctions" (`Threat50/10`). The clever `Guarantee` bot (which exploits the public
budgets by bidding `opp_budget+1` to *guarantee* winning a decisive auction) is only
mid-table: guaranteeing the win is too expensive against misers who refuse to
contest and simply let it overpay.

### 3.3 No dominant pure heuristic — the relations are intransitive

Head-to-head results form **rock-paper-scissors cycles**, e.g.

```
Frac10  ≻  Guarantee  ≻  Frac33  ≻  Frac10        (1.00 / 1.00 / 1.00)
Frac10  ≻  Frac66     ≻  Threat100/20 ≻ Frac10
```

Low fractions beat high fractions (let them overpay, then seize the mid-game);
mid fractions beat low fractions (outbid them while conserving). The "best" simple
strategy genuinely depends on the opponent — a hallmark of the simultaneous-bid
structure. (This is among *suboptimal* heuristics; the true optimum (§1) is unique
and pure.)

### 3.4 The first-move advantage is competed away

Across all 9 639 decisive games, the player who won the first auction (and became X)
went on to win the game only **50.4%** of the time — i.e. **being X is worth ~0 on
average**. The advantage is entirely conditional on *price*: buying the first move
cheaply is great, overpaying is self-defeating.

![Overpaying backfires](img/overpay.png)

| first-auction bid | 6–15 | 16–25 | 26–40 | 41–60 | 61–100 |
|---|---|---|---|---|---|
| P(X wins the game) | 76.6% | **76.9%** | 61.8% | 48.9% | **19.1%** |

This matches the solved opening (§1): pay around the equilibrium price (~29), not
more.

### 3.5 Aggregates

| metric | 10 120-game tournament |
|---|---|
| draw rate | 4.75% |
| P(game winner = first-auction winner) | 50.4% |
| average game length | 5.21 rounds |

Unlike ordinary tic-tac-toe (a forced draw under optimal play), this game is almost
always **decisive** — the auction lets a player string together the moves needed to
complete a line, so draws are rare.

---

## 4. The solver: efficiency, optimality, compute cost

### 4.1 Algorithm

Backward induction over states `(board, p_X, p_O)`, processed in topological order
by **mark-count `k = 9 → 1`** (every move adds exactly one mark, so the state graph
is a DAG layered by `k`). For each board the two move-continuation arrays are built
once,

```
WX[j][q] = max over empty cell c of value[board+X@c][j][q]      # X just moved
WO[p][j] = min over empty cell c of value[board+O@c][p][j]      # O just moved
```

and the simultaneous first-price auction **collapses** to an `O(p_X)` per-state
recurrence (because the loser pays nothing, the bid matrix depends only on *who is
higher* and the *winner's payment*), with a guarded `underbid / tie / overbid`
case analysis. Two channels (`L`, `U`) are computed; here they coincide everywhere.

### 4.2 Cost

| quantity | value |
|---|---|
| Boards (cap = 100) | 19 370 total, **11 092 non-terminal** |
| States scanned for the gap | **113 149 492** = 11 092 × 101² |
| Full `cap = 100` solve (numpy, single-thread) | **~83–87 s** |
| Solve cache on disk | **~6 MB** (compressed `.npz`) |
| Cache **load** time (later sessions) | **~0.1 s** (≈870× faster than re-solving) |
| Reference pure-Python solve, `cap = 6` | ~1.3 s |
| Exact `Fraction` oracle, `cap ≤ 4` | a few seconds |
| 10 120-game bot tournament | ~1 s |

The value table compresses from ~450 MB (float32) to ~6 MB because the value
function is extremely structured (monotone in the budgets, dyadic, with large flat
regions). The interface (`OptimalStrategy`) therefore solves **once** and is instant
thereafter.

### 4.3 Optimality and verification

The solution is **exact and optimal** (not approximate): every value is a dyadic
rational exactly representable in float64. Correctness was established through an
unusually thorough, multi-angle chain:

- **Exact oracle agreement** — the optimized solver matches an independent
  full-bid-matrix `Fraction` oracle (`solver_ref.py`) *per state* at small budgets.
- **numpy ≡ pure Python** — bit-exact at `cap = 6`.
- **Exhaustive zero-gap scan** — `U − L = 0` over all 113 M states at `cap = 100`;
  exact (non-float) `L = U` at caps 2, 3, 4, 6, 10.
- **Independent multi-agent re-derivation** — separately written solvers (different
  algorithms, `Fraction` vs float64) reproduced the value, the opening `{28,29,30}`,
  the center, and the zero gap.
- **Self-consistency** — self-play scores ½; the policy beats all bots 100%;
  monotonicity and `L ≤ U` hold everywhere; the interface matches the oracle on
  win-probability, role mapping, and bid-optimality.

---

## 5. Other conclusions

- **Determinism suffices.** The most counter-intuitive takeaway: despite hidden
  simultaneous bids, optimal play is fully deterministic. The randomness that *does*
  matter is the game's own tie-coin, not any need for the players to randomize.
- **Tournament intuition ≠ game-theoretic truth.** The bot tournament showed
  intransitive, opponent-dependent "best" strategies and a ½ first-move advantage —
  all real for the population of heuristics, yet the underlying game has a unique,
  unconditional optimal policy. Empirical strategy soups can hide a clean solution.
- **Money is positional.** Budget is not a side-resource; it is the medium through
  which tempo, threats, and forks are bought and sold. The strongest single lesson is
  to value each move at roughly a quarter of your bankroll and to make the opponent
  overpay for defense.
- **Practical play.** Open with a bid of **28–30 and take the center**; afterwards,
  query `OptimalStrategy.best_move` (README §4) for the exact bid and placement in any
  position — it never loses more than the position itself concedes, and it punishes
  every opponent mistake.
