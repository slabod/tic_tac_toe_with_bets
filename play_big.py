"""Large round-robin tournament (~10000 games) over the big agent roster.

Outputs (in games/):
  big_stats.md         -- leaderboard, fraction curve, head-to-head, intransitivity,
                          P(X wins | first-auction bid), aggregates
  big_histories.md     -- curated full traces (a few representative matchups)
  big_games.jsonl      -- every game, machine readable
"""

import itertools
import json
import os
import random
from collections import defaultdict

from engine import play_game
from strategies import big_roster, FracBot, ZeroBot, AllInBot
from play import render_board, rc, game_to_md

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'games')
TARGET_TOTAL = 10000

# matchups to dump as full traces (matched regardless of seat order)
CURATED = [
    ('Frac10', 'Frac66'),     # low vs high fraction: the overpay trap
    ('Guarantee', 'Frac33'),  # budget-visibility exploit vs strong fraction
    ('Guarantee', 'AllIn'),
    ('Frac10', 'Tactical'),
    ('Mix30', 'Unif10-50'),   # randomized vs randomized
    ('Frac20', 'Frac20'),     # self-play, coin-driven
]


def run():
    os.makedirs(OUT, exist_ok=True)
    roster = big_roster()
    names = [s.name for s in roster]
    matchups = list(itertools.combinations_with_replacement(roster, 2))
    per = max(1, round(TARGET_TOTAL / len(matchups)))

    # fraction map for the "fraction -> winrate" curve
    fmap = {}
    for s in roster:
        if isinstance(s, FracBot):
            fmap[s.name] = s.frac
        elif isinstance(s, ZeroBot):
            fmap[s.name] = 0.0
        elif isinstance(s, AllInBot):
            fmap[s.name] = 1.0

    games = []
    seeds = []
    seed_ctr = 100000
    for a, b in matchups:
        for _ in range(per):
            seed_ctr += 1
            games.append(play_game(a, b, random.Random(seed_ctr)))
            seeds.append(seed_ctr)
    total = len(games)

    # --------------------------- aggregate ---------------------------------- #
    score = defaultdict(float)
    played = defaultdict(int)
    wins = defaultdict(int)
    draws = defaultdict(int)
    h2h = defaultdict(lambda: defaultdict(float))   # summed score of row vs col

    n_draw = 0
    x_wins = 0
    decisive = 0
    # P(X-player wins game) by first-auction winning-bid bucket
    buckets = [(0, 5), (6, 15), (16, 25), (26, 40), (41, 60), (61, 100)]
    bk_n = [0] * len(buckets)
    bk_xwin = [0] * len(buckets)
    rounds_len = []

    for rec in games:
        a, b = rec['name_P'], rec['name_V']
        played[a] += 1
        played[b] += 1
        rounds_len.append(len(rec['rounds']))
        if rec['result'] == 'draw':
            n_draw += 1
            score[a] += 0.5
            score[b] += 0.5
            draws[a] += 1
            draws[b] += 1
            h2h[a][b] += 0.5
            h2h[b][a] += 0.5
        else:
            decisive += 1
            w = a if rec['result'] == 'P' else b
            l = b if rec['result'] == 'P' else a
            score[w] += 1
            wins[w] += 1
            h2h[w][l] += 1
            x_won = (rec['result'] == rec['x_player'])
            if x_won:
                x_wins += 1
            r1 = rec['rounds'][0]
            x_bid = r1['bid_P'] if rec['x_player'] == 'P' else r1['bid_V']
            for i, (lo, hi) in enumerate(buckets):
                if lo <= x_bid <= hi:
                    bk_n[i] += 1
                    bk_xwin[i] += int(x_won)
                    break

    def winrate(r, c):
        return h2h[r][c] / per   # every pair played exactly `per` games

    # intransitivity: 3-cycles in the strict "beats" (>0.5) relation
    def beats(r, c):
        return winrate(r, c) > 0.5
    cycles = []
    for i, j, k in itertools.combinations(range(len(names)), 3):
        a, b, c = names[i], names[j], names[k]
        if beats(a, b) and beats(b, c) and beats(c, a):
            cycles.append((a, b, c))
        elif beats(a, c) and beats(c, b) and beats(b, a):
            cycles.append((a, c, b))
    cycles = cycles[:15]

    def avg(xs):
        return sum(xs) / len(xs) if xs else float('nan')

    # ----------------------------- write stats ------------------------------ #
    L = []
    L.append(f'# TTTB big tournament ({total} games, {len(roster)} agents, '
             f'{per} games/matchup, {len(matchups)} matchups)\n')

    L.append('## Leaderboard (score: win=1, draw=0.5)\n')
    L.append('| # | agent | games | wins | draws | losses | score/game |')
    L.append('|---|---|---|---|---|---|---|')
    for rank, nm in enumerate(sorted(names, key=lambda n: -score[n] / played[n]), 1):
        g = played[nm]
        L.append(f'| {rank} | {nm} | {g} | {wins[nm]} | {draws[nm]} | '
                 f'{g - wins[nm] - draws[nm]} | {score[nm] / g:.3f} |')

    L.append('\n## Constant-fraction curve (score/game vs bid fraction)\n')
    L.append('| fraction | agent | score/game |')
    L.append('|---|---|---|')
    for nm, fr in sorted(fmap.items(), key=lambda kv: kv[1]):
        L.append(f'| {fr:.2f} | {nm} | {score[nm] / played[nm]:.3f} |')

    L.append('\n## P(X-player wins game) by first-auction winning bid\n')
    L.append('(does paying more for the first move help? confounded by which bot is X)\n')
    L.append('| first-auction bid | games | P(X wins) |')
    L.append('|---|---|---|')
    for (lo, hi), n, xw in zip(buckets, bk_n, bk_xwin):
        if n:
            L.append(f'| {lo}-{hi} | {n} | {xw / n:.1%} |')

    L.append('\n## Aggregates\n')
    L.append(f'- draw rate: {n_draw}/{total} = {n_draw / total:.2%}')
    L.append(f'- P(game winner = first-auction/X player) over {decisive} decisive games: '
             f'{x_wins}/{decisive} = {x_wins / decisive:.1%}')
    L.append(f'- avg game length: {avg(rounds_len):.2f} rounds')

    L.append('\n## Intransitivity (3-cycles a≻b≻c≻a in the >50% relation)\n')
    if cycles:
        for a, b, c in cycles:
            L.append(f'- {a} ≻ {b} ≻ {c} ≻ {a}  '
                     f'({winrate(a, b):.2f}, {winrate(b, c):.2f}, {winrate(c, a):.2f})')
    else:
        L.append('- none found (strategy dominance is transitive in this roster)')

    L.append('\n## Head-to-head (row score/game vs col)\n')
    L.append('| | ' + ' | '.join(names) + ' |')
    L.append('|' + '---|' * (len(names) + 1))
    for r in names:
        cells = []
        for c in names:
            cells.append('·' if r == c else f'{winrate(r, c):.2f}')
        L.append(f'| {r} | ' + ' | '.join(cells) + ' |')

    stats_md = '\n'.join(L) + '\n'
    with open(os.path.join(OUT, 'big_stats.md'), 'w') as f:
        f.write(stats_md)

    # ----------------------------- curated traces --------------------------- #
    def matches(rec, pair):
        return {rec['name_P'], rec['name_V']} == set(pair)
    with open(os.path.join(OUT, 'big_histories.md'), 'w') as f:
        f.write('# TTTB curated game histories (sample; full data in big_games.jsonl)\n\n')
        idx = 0
        for pair in CURATED:
            shown = 0
            for rec, sd in zip(games, seeds):
                if matches(rec, pair):
                    idx += 1
                    f.write(game_to_md(rec, idx, sd) + '\n')
                    shown += 1
                    if shown >= 2:
                        break

    with open(os.path.join(OUT, 'big_games.jsonl'), 'w') as f:
        for rec, sd in zip(games, seeds):
            f.write(json.dumps({**rec, 'seed': sd}) + '\n')

    # ----------------------------- console summary -------------------------- #
    print(stats_md)
    print(f'wrote: {OUT}/big_stats.md, big_histories.md, big_games.jsonl  '
          f'({total} games)')


if __name__ == '__main__':
    run()
