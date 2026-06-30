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

# ---- Fig 3: opening value curve, zoomed to X-budget 60-80, every integer --
js = list(range(60, 81))
plt.figure(figsize=(9.5, 4.8))
plt.plot(js, [WXr[j] for j in js], 'o-', color='C0', markersize=4)
plt.axhline(0.5, ls='--', color='gray', lw=0.8)
plt.axvspan(70, 72, color='C2', alpha=0.18,
            label='X-budget after optimal pay: 70-72  (opening bid 28-30)')
plt.xticks(js)
plt.xlim(60, 80)
plt.xlabel("X's budget after paying for the first move (opponent O has 100)")
plt.ylabel('game value to X (optimal first cell)')
plt.title('Value of being X vs price paid (zoom 60-80): the 1/2-plateau pins bid 28-30')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(IMG, 'opening_value.png'), dpi=110); plt.close()

print('WXr[60..80]:', {j: round(WXr[j], 4) for j in range(60, 81)})
print('X@center value at equal budgets:',
      {b: round(centerline[b], 4) for b in [2, 3, 4, 6, 10, 20, 50, 100]})
print('figures written to', IMG)
