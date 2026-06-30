"""Strategy agents for TTTB.

All non-random bots share one tactically competent placement rule, so that the
*bidding* policy is the thing that differs between agents. The roster spans the
spending spectrum (bid nothing -> bid everything), two constant-fraction bots,
and two value-aware bots that splurge only on decisive auctions.
"""

from engine import empties, winning_cell, LINES, EMPTY


def _threats_after(board, cell, mark):
    """How many immediate winning threats (lines with 2*mark + 1 empty) `mark`
    would have after playing `cell`."""
    b = list(board)
    b[cell] = mark
    n = 0
    for line in LINES:
        cells = [b[i] for i in line]
        if cells.count(mark) == 2 and cells.count(EMPTY) == 1:
            n += 1
    return n


def tactical_place(view, rng):
    """Win > block > fork > block-fork > make a threat > center > corner > edge."""
    board, me, opp = view.board, view.my_mark, view.opp_mark
    es = empties(board)

    c = winning_cell(board, me)              # 1. complete my own line -> win now
    if c is not None:
        return c
    c = winning_cell(board, opp)             # 2. block opponent's completion
    if c is not None:
        return c
    forks = [c for c in es if _threats_after(board, c, me) >= 2]   # 3. my fork
    if forks:
        return rng.choice(forks)
    opp_forks = [c for c in es if _threats_after(board, c, opp) >= 2]  # 4. kill opp fork
    if opp_forks:
        return rng.choice(opp_forks)
    threats = [c for c in es if _threats_after(board, c, me) >= 1]  # 5. build a threat
    if threats:
        return rng.choice(threats)
    if 4 in es:                              # 6. center
        return 4
    corners = [c for c in (0, 2, 6, 8) if c in es]   # 7. corner
    if corners:
        return rng.choice(corners)
    return rng.choice(es)                     # 8. edge


class Strategy:
    name = 'base'

    def bid(self, view, rng):
        raise NotImplementedError

    def place(self, view, rng):
        return tactical_place(view, rng)


class RandomBot(Strategy):
    name = 'Random'

    def bid(self, view, rng):
        return rng.randint(0, view.my_budget)

    def place(self, view, rng):
        return rng.choice(empties(view.board))


class AllInBot(Strategy):
    """Bid the whole remaining budget every round (= fraction 1.0)."""
    name = 'AllIn'

    def bid(self, view, rng):
        return view.my_budget


class ZeroBot(Strategy):
    """Never pay; rely entirely on winning coin flips at equal (0) bids."""
    name = 'Zero'

    def bid(self, view, rng):
        return 0


class FracBot(Strategy):
    """Bid a fixed fraction of the current budget."""

    def __init__(self, frac, name=None):
        self.frac = frac
        self.name = name or f'Frac{int(frac * 100)}'

    def bid(self, view, rng):
        return int(self.frac * view.my_budget)


class TacticalBot(Strategy):
    """All-in on decisive auctions (I can win, or I must block), cheap otherwise."""
    name = 'Tactical'

    def bid(self, view, rng):
        if view.my_budget == 0:
            return 0
        if view.my_mark is None:                       # round 1: fight for first X
            return max(1, view.my_budget // 5)
        if winning_cell(view.board, view.my_mark) is not None:    # I can win the game
            return view.my_budget
        if winning_cell(view.board, view.opp_mark) is not None:   # I must block
            return view.my_budget
        return max(1, view.my_budget // 10)            # quiet position: small probe


class BudgetAwareBot(Strategy):
    """Like Tactical, but only an actual game-winning move is worth all-in;
    blocks are paid for generously but with a reserve kept."""
    name = 'BudgetAware'

    def bid(self, view, rng):
        if view.my_budget == 0:
            return 0
        if view.my_mark is None:
            return max(1, view.my_budget // 6)
        if winning_cell(view.board, view.my_mark) is not None:    # win now: everything
            return view.my_budget
        if winning_cell(view.board, view.opp_mark) is not None:   # block: pay a lot, keep reserve
            return max(1, view.my_budget * 3 // 4)
        return max(1, view.my_budget // 12)


class ConstBot(Strategy):
    """Always bid a constant k (clamped to budget). Used mostly for tests."""

    def __init__(self, k):
        self.k = k
        self.name = f'Const{k}'

    def bid(self, view, rng):
        return self.k


class ThreatBot(Strategy):
    """Bid f_dec*budget on decisive auctions (I can win OR must block), else
    f_quiet*budget; f_open on the first auction."""

    def __init__(self, f_dec, f_quiet, f_open=0.2, name=None):
        self.f_dec, self.f_quiet, self.f_open = f_dec, f_quiet, f_open
        self.name = name or f'Threat{int(f_dec*100)}/{int(f_quiet*100)}'

    def bid(self, view, rng):
        b = view.my_budget
        if b == 0:
            return 0
        if view.my_mark is None:
            return max(1, int(self.f_open * b))
        decisive = (winning_cell(view.board, view.my_mark) is not None or
                    winning_cell(view.board, view.opp_mark) is not None)
        if decisive:
            return min(b, max(1, int(self.f_dec * b)))
        return int(self.f_quiet * b)


class GuaranteeBot(Strategy):
    """Exploit public budgets: on a decisive auction bid opp_budget+1 (capped at
    my_budget) to *guarantee* winning it; bid cheap otherwise."""
    name = 'Guarantee'

    def __init__(self, f_quiet=0.08):
        self.f_quiet = f_quiet

    def bid(self, view, rng):
        b = view.my_budget
        if b == 0:
            return 0
        if view.my_mark is None:
            return min(b, view.opp_budget // 3 + 1)
        decisive = (winning_cell(view.board, view.my_mark) is not None or
                    winning_cell(view.board, view.opp_mark) is not None)
        if decisive:
            return min(b, view.opp_budget + 1)
        return max(1, int(self.f_quiet * b))


class JitterFracBot(Strategy):
    """Constant fraction with uniform noise -> a randomized strategy."""

    def __init__(self, f, spread, name=None):
        self.f, self.spread = f, spread
        self.name = name or f'Jit{int(f*100)}'

    def bid(self, view, rng):
        frac = min(1.0, max(0.0, self.f + rng.uniform(-self.spread, self.spread)))
        return int(frac * view.my_budget)


class UniformFracBot(Strategy):
    """Bid a uniformly random fraction in [lo, hi] each round."""

    def __init__(self, lo, hi, name=None):
        self.lo, self.hi = lo, hi
        self.name = name or f'Unif{int(lo*100)}-{int(hi*100)}'

    def bid(self, view, rng):
        return int(rng.uniform(self.lo, self.hi) * view.my_budget)


class MixedBot(Strategy):
    """Literal mixed strategy: with prob p_high bid f_high*budget else f_low*budget."""

    def __init__(self, p_high, f_high, f_low, name=None):
        self.p_high, self.f_high, self.f_low = p_high, f_high, f_low
        self.name = name or f'Mix{int(p_high*100)}'

    def bid(self, view, rng):
        f = self.f_high if rng.random() < self.p_high else self.f_low
        return int(f * view.my_budget)


class RandThreatBot(Strategy):
    """Random small-ish bid, but all-in on decisive auctions."""
    name = 'RandThreat'

    def bid(self, view, rng):
        b = view.my_budget
        if b == 0:
            return 0
        if view.my_mark is not None and (
                winning_cell(view.board, view.my_mark) is not None or
                winning_cell(view.board, view.opp_mark) is not None):
            return b
        return int(rng.uniform(0, 0.4) * b)


def default_roster():
    """Seven agents, kept so that all-pairs-incl-self * 3 seeds = 84 games (<=100)."""
    return [
        RandomBot(),
        ZeroBot(),
        FracBot(1 / 3, 'Frac33'),
        FracBot(2 / 3, 'Frac66'),
        AllInBot(),
        TacticalBot(),
        BudgetAwareBot(),
    ]


def big_roster():
    """~22 diverse agents for the large tournament."""
    return [
        # extremes & baseline
        ZeroBot(),                                  # Frac 0
        AllInBot(),                                 # Frac 100
        RandomBot(),
        # constant-fraction sweep (find the sweet spot)
        FracBot(0.10, 'Frac10'),
        FracBot(0.20, 'Frac20'),
        FracBot(0.25, 'Frac25'),
        FracBot(1 / 3, 'Frac33'),
        FracBot(0.40, 'Frac40'),
        FracBot(0.50, 'Frac50'),
        FracBot(2 / 3, 'Frac66'),
        FracBot(0.75, 'Frac75'),
        # constant-absolute
        ConstBot(10),
        ConstBot(34),
        # value-aware
        TacticalBot(),
        BudgetAwareBot(),
        ThreatBot(0.50, 0.10, 0.20, 'Threat50/10'),
        ThreatBot(1.00, 0.20, 0.30, 'Threat100/20'),
        GuaranteeBot(),
        # randomized / mixed
        JitterFracBot(1 / 3, 0.15, 'Jit33'),
        UniformFracBot(0.10, 0.50, 'Unif10-50'),
        MixedBot(0.30, 1.0, 0.10, 'Mix30'),
        RandThreatBot(),
    ]
