"""Regenerate the figures used in FINDINGS.md (writes to docs/img/).

Tournament numbers are from the 10120-game run (games/big_stats.md); the value
curves are read from the solved cap=100 table (via the cached OptimalStrategy).
Run with a numpy+matplotlib python:  ~/.venvs/main/bin/python make_plots.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from solver import _place
from tttb_strategy import OptimalStrategy

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, 'docs', 'img')
os.makedirs(IMG, exist_ok=True)
CAP = 100

s = OptimalStrategy(cap=CAP, verbose=False)          # loads the 6 MB cache (~0.1s)
empty = ('.',) * 9

# value of being X with budget j vs O with full budget (best first cell)
xcells = [_place(empty, c, 'X') for c in range(9)]
WXr = [max(float(s._vat(xc, j, CAP)) for xc in xcells) for j in range(CAP + 1)]
# X@center value at equal budgets b
center = _place(empty, 4, 'X')
centerline = [float(s._vat(center, b, b)) for b in range(CAP + 1)]

# ---- Fig 1: constant-fraction curve (from games/big_stats.md) -------------
frac = [0, 10, 20, 25, 33, 40, 50, 67, 75, 100]
score = [0.064, 0.400, 0.803, 0.820, 0.801, 0.679, 0.589, 0.388, 0.353, 0.095]
plt.figure(figsize=(7, 4.2))
plt.plot(frac, score, 'o-')
plt.axhline(0.5, ls='--', color='gray', lw=0.8)
plt.axvspan(20, 33, color='C2', alpha=0.12, label='optimum band ~20-33%')
plt.xlabel('constant bid fraction (% of current budget)')
plt.ylabel('score / game (win=1, draw=0.5)')
plt.title('Constant-fraction bots are single-peaked; both extremes collapse')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(IMG, 'fraction_curve.png'), dpi=110); plt.close()

# ---- Fig 2: overpaying for the first move (from games/big_stats.md) -------
labels = ['6-15', '16-25', '26-40', '41-60', '61-100']
pxwin = [76.6, 76.9, 61.8, 48.9, 19.1]
plt.figure(figsize=(7, 4.2))
plt.bar(labels, pxwin, color='C0')
plt.axhline(50, ls='--', color='gray', lw=0.8)
plt.xlabel("price paid for the first move (X's opening bid, tugriks)")
plt.ylabel('P(X-player wins the game), %')
plt.title('Overpaying for the first move backfires (10 120-game tournament)')
plt.tight_layout(); plt.savefig(os.path.join(IMG, 'overpay.png'), dpi=110); plt.close()

# ---- Fig 3: opening bid -> win probability (the quantity that pins 28-30) --
def m(b1):                                       # maximin value of opening bid b1 (your expected score)
    c = [0.5]                                     # tie -> coin
    if b1 >= 1:   c.append(WXr[100 - b1])         # you win the auction -> X with budget 100-b1
    if b1 <= 99:  c.append(1.0 - WXr[99 - b1])    # opponent's best reply: overbid by 1, become X itself
    return min(c)
mb = [m(b) for b in range(CAP + 1)]
best = max(mb)
opt = [b for b in range(CAP + 1) if abs(mb[b] - best) < 1e-9]

bs = list(range(20, 41))
plt.figure(figsize=(9, 4.6))
plt.plot(bs, [mb[b] for b in bs], 'o-', color='C0', markersize=4)
plt.axhline(0.5, ls='--', color='gray', lw=0.8)
plt.axvspan(opt[0], opt[-1], color='C2', alpha=0.20,
            label=f'optimal opening bids {opt[0]}-{opt[-1]}  ->  game value 1/2')
plt.plot(opt, [mb[b] for b in opt], 'o', color='C3', zorder=5)
plt.xticks(bs)
plt.xlim(20, 40)
plt.xlabel('your opening bid (tugriks, out of 100)')
plt.ylabel('game value to the bidder  (expected score; draw = 1/2)')
plt.title('Opening bid -> guaranteed game value: flat at 1/2 exactly over bids 28-30')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(IMG, 'opening_value.png'), dpi=110); plt.close()

print('m(b) game value near the peak:', {b: round(mb[b], 4) for b in range(25, 33)})
print('optimal opening bids:', opt[0], '..', opt[-1])
print('X@center value at equal budgets:',
      {b: round(centerline[b], 4) for b in [2, 3, 4, 6, 10, 20, 50, 100]})
print('figures written to', IMG)
