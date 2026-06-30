"""Run a round-robin tournament of TTTB agents, log full game histories, and
print/save aggregate statistics for building intuition.

Outputs (in games/):
  game_histories.md  -- human-readable trace of every game
  games.jsonl        -- one JSON record per game (machine readable)
  tournament_stats.md-- leaderboard, head-to-head grid, aggregates
"""

import itertools
import json
import os
import random
from collections import defaultdict

from engine import play_game, is_win, EMPTY
from strategies import default_roster, ConstBot, ZeroBot

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'games')
SEEDS_PER_PAIR = 3            # all pairs incl. self: C(7,2)+7 = 28 matchups * 3 = 84 games


# --------------------------------------------------------------------------- #
# sanity checks (also validate my reading of the rules)
# --------------------------------------------------------------------------- #
def sanity_checks():
    # win detection
    assert is_win(tuple('XXX......'), 'X')
    assert is_win(tuple('O..O..O..'), 'O')
    assert not is_win(tuple('XX.......'), 'X')

    # a player that always outbids 0 wins every auction -> moves repeatedly and
    # wins as X in exactly 3 rounds (validates "move several times in a row").
    rng = random.Random(0)
    rec = play_game(ConstBot(1), ZeroBot(), rng)
    assert rec['result'] == 'P', rec['result']
    assert rec['x_player'] == 'P'
    assert len(rec['rounds']) == 3, len(rec['rounds'])
    assert all(r['winner'] == 'P' for r in rec['rounds'])      # P moved 3x in a row
    assert rec['final_budget']['P'] == 97 and rec['final_budget']['V'] == 100
    print('sanity checks passed')


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def render_board(s):
    g = lambda i: s[i] if s[i] != EMPTY else '.'
    return '\n'.join('  ' + ' '.join(g(r * 3 + c) for c in range(3)) for r in range(3))


def rc(cell):
    return f'r{cell // 3 + 1}c{cell % 3 + 1}'


def game_to_md(rec, idx, seed):
    L = []
    L.append(f'### Game {idx}: {rec["name_P"]} (P) vs {rec["name_V"]} (V)  [seed {seed}]')
    xp = rec['x_player']
    L.append(f'X = {rec["name_P"] if xp == "P" else rec["name_V"]} ({xp}),  '
             f'O = {rec["name_V"] if xp == "P" else rec["name_P"]} ({rec["o_player"]})')
    for r in rec['rounds']:
        coin = ' (coin)' if r['tie'] else ''
        who = rec['name_P'] if r['winner'] == 'P' else rec['name_V']
        L.append(f'  R{r["round"]:<2} bid P={r["bid_P"]:<3} V={r["bid_V"]:<3} -> '
                 f'{r["winner"]}/{who}{coin} pays, places {r["mark"]} @ {rc(r["cell"])}'
                 f'   [P:{r["budget_P"]} V:{r["budget_V"]}]')
    if rec['result'] == 'draw':
        L.append(f'  Result: DRAW in {len(rec["rounds"])} rounds')
    else:
        w = rec['result']
        who = rec['name_P'] if w == 'P' else rec['name_V']
        wm = 'X' if w == rec['x_player'] else 'O'
        L.append(f'  Result: {who} ({w}) wins as {wm} in {len(rec["rounds"])} rounds')
    L.append('  final board:')
    L.append(render_board(rec['rounds'][-1]['board']))
    L.append('')
    return '\n'.join(L)


# --------------------------------------------------------------------------- #
# tournament
# --------------------------------------------------------------------------- #
def run():
    os.makedirs(OUT, exist_ok=True)
    sanity_checks()

    roster = default_roster()
    matchups = list(itertools.combinations_with_replacement(roster, 2))

    games = []
    seeds = []
    seed_ctr = 1000
    for a, b in matchups:
        for _ in range(SEEDS_PER_PAIR):
            seed_ctr += 1
            rng = random.Random(seed_ctr)
            rec = play_game(a, b, rng)
            games.append(rec)
            seeds.append(seed_ctr)

    # ----- write histories -----
    with open(os.path.join(OUT, 'game_histories.md'), 'w') as f:
        f.write(f'# TTTB game histories ({len(games)} games)\n\n')
        f.write('Notation: `Rk bid P=.. V=.. -> winner/name pays, places MARK @ rXcY '
                '[P:budget V:budget]`. `(coin)` marks a tie broken by coin flip.\n\n')
        for i, (rec, sd) in enumerate(zip(games, seeds), 1):
            f.write(game_to_md(rec, i, sd) + '\n')

    with open(os.path.join(OUT, 'games.jsonl'), 'w') as f:
        for rec, sd in zip(games, seeds):
            f.write(json.dumps({**rec, 'seed': sd}) + '\n')

    # ----- aggregate stats -----
    names = [s.name for s in roster]
    score = defaultdict(float)      # win=1, draw=.5
    played = defaultdict(int)
    wins = defaultdict(int)
    draws = defaultdict(int)
    h2h = defaultdict(lambda: defaultdict(float))   # h2h[a][b] = score of a vs b

    n_draw = 0
    first_auction_winner_wins = 0   # game winner == first-auction (X) player
    decisive = 0
    r1_bids_by_xwinner = []
    rounds_len = []
    spent_by_gamewinner = []
    spent_by_gameloser = []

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
            w = rec['name_P'] if rec['result'] == 'P' else rec['name_V']
            l = rec['name_V'] if rec['result'] == 'P' else rec['name_P']
            score[w] += 1
            wins[w] += 1
            h2h[w][l] += 1
            if rec['result'] == rec['x_player']:
                first_auction_winner_wins += 1
            # money spent
            spent = {'P': 100 - rec['final_budget']['P'], 'V': 100 - rec['final_budget']['V']}
            spent_by_gamewinner.append(spent[rec['result']])
            loser_seat = 'V' if rec['result'] == 'P' else 'P'
            spent_by_gameloser.append(spent[loser_seat])
        # first-auction winning bid
        r1 = rec['rounds'][0]
        xb = r1['bid_P'] if rec['x_player'] == 'P' else r1['bid_V']
        r1_bids_by_xwinner.append(xb)

    def avg(xs):
        return sum(xs) / len(xs) if xs else float('nan')

    lines = []
    lines.append(f'# TTTB tournament stats ({len(games)} games, '
                 f'{len(roster)} agents, {SEEDS_PER_PAIR} seeds/matchup)\n')
    lines.append('## Leaderboard (score: win=1, draw=0.5)\n')
    lines.append('| agent | games | wins | draws | losses | score | score/game |')
    lines.append('|---|---|---|---|---|---|---|')
    for nm in sorted(names, key=lambda n: -score[n] / played[n]):
        g = played[nm]
        w, d = wins[nm], draws[nm]
        lines.append(f'| {nm} | {g} | {w} | {d} | {g - w - d} | {score[nm]:.1f} '
                     f'| {score[nm] / g:.3f} |')

    lines.append('\n## Head-to-head (row vs col, row\'s score per game; — = not played as this seat order)\n')
    header = '| vs | ' + ' | '.join(names) + ' |'
    lines.append(header)
    lines.append('|' + '---|' * (len(names) + 1))
    for r in names:
        cells = []
        for c in names:
            if r == c:
                cells.append('·')
                continue
            tot = h2h[r][c] + h2h[c][r]
            cells.append(f'{h2h[r][c] / tot:.2f}' if tot else '—')
        lines.append(f'| {r} | ' + ' | '.join(cells) + ' |')

    lines.append('\n## Aggregates\n')
    lines.append(f'- draw rate: {n_draw}/{len(games)} = {n_draw / len(games):.1%}')
    lines.append(f'- P(game winner = first-auction winner, among {decisive} decisive games): '
                 f'{first_auction_winner_wins}/{decisive} = '
                 f'{first_auction_winner_wins / decisive:.1%}')
    lines.append(f'- avg first-auction winning bid (price of being X): {avg(r1_bids_by_xwinner):.1f}')
    lines.append(f'- avg game length: {avg(rounds_len):.2f} rounds')
    lines.append(f'- avg tugriks spent by game winner: {avg(spent_by_gamewinner):.1f}')
    lines.append(f'- avg tugriks spent by game loser:  {avg(spent_by_gameloser):.1f}')

    stats_md = '\n'.join(lines) + '\n'
    with open(os.path.join(OUT, 'tournament_stats.md'), 'w') as f:
        f.write(stats_md)

    print(stats_md)
    print(f'wrote: {OUT}/game_histories.md, games.jsonl, tournament_stats.md')


if __name__ == '__main__':
    run()
