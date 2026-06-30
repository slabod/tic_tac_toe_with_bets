"""M2 characterization: root value, optimal opening, and whether a pure-strategy
duality gap (U - L > 0) exists ANYWHERE — i.e. whether mixing is ever needed."""

import numpy as np

from solver import solve_root
from solver_np import solve_all_np, opening_analysis, _cell_type

CAP = 100

vL, vU = solve_all_np(CAP)
Lr, Ur = solve_root(vL, vU, CAP)
print(f'root: L={Lr:.6f}  U={Ur:.6f}  gap={Ur - Lr:.3g}')

for mode in ('L', 'U'):
    best, bids, WXr, bc = opening_analysis(vL if mode == 'L' else vU, CAP, mode)
    print(f'  [{mode}] value={best:.4f}  opening bids={bids[0]}..{bids[-1]} (n={len(bids)})  '
          f'first X @ {_cell_type(bc[CAP - bids[0]])}')

# scan every interior state for a gap
maxgap = 0.0
ngap = ntot = 0
arg = None
for board, a in vL.items():
    if not isinstance(a, np.ndarray):
        continue
    d = vU[board] - a
    ntot += d.size
    ngap += int((d > 1e-9).sum())
    m = float(d.max())
    if m > maxgap:
        maxgap = m
        i, j = np.unravel_index(int(np.argmax(d)), d.shape)
        arg = (''.join(board), i, j, float(a[i, j]), float(vU[board][i, j]))

print(f'\nmax interior gap U-L = {maxgap:.6g}')
print(f'states with gap>1e-9: {ngap} / {ntot} = {ngap / ntot:.4%}')
if arg:
    b, i, j, lv, uv = arg
    print(f'argmax-gap state: board={b}  p_X={i} p_O={j}  L={lv:.4f} U={uv:.4f}')
