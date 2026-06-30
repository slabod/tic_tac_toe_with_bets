"""numpy-vectorized solver (over the budget axes) for the full cap=100 run.

Same algorithm as solver.py (layered backward induction, two channels L/U, the
guarded underbid/tie/overbid collapse) but each board's value is a (C,C) float64
array and the per-state max-min / min-max is done with vectorized array ops over
the (p_X, p_O) plane. MUST reproduce solver.py exactly at small cap (regression
anchor) — see __main__ and test_solver_np-style checks.
"""

import numpy as np

from engine import empties
from solver import _place, terminal_value, enumerate_boards_by_k, solve_root, vget, CAP


def _children(board, mark, value):
    return [value[_place(board, c, mark)] for c in empties(board)]


def build_WX_np(board, value, C):
    vals = _children(board, 'X', value)
    arrs = [v for v in vals if isinstance(v, np.ndarray)]
    scal = [v for v in vals if not isinstance(v, np.ndarray)]
    if not arrs:
        return np.full((C, C), max(scal))
    acc = np.maximum.reduce(arrs)
    return np.maximum(acc, max(scal)) if scal else acc


def build_WO_np(board, value, C):
    vals = _children(board, 'O', value)
    arrs = [v for v in vals if isinstance(v, np.ndarray)]
    scal = [v for v in vals if not isinstance(v, np.ndarray)]
    if not arrs:
        return np.full((C, C), min(scal))
    acc = np.minimum.reduce(arrs)
    return np.minimum(acc, min(scal)) if scal else acc


def solve_board_L_np(WX, WO, C, pX_idx, pO_idx):
    """V[pX][pO] = max_{bX<=pX} min over O's guarded response."""
    cmin = np.minimum.accumulate(WO, axis=1)        # cmin[p][m] = min(WO[p][0..m])
    V = np.full((C, C), -1.0)
    for bX in range(C):
        WXs = np.zeros((C, C)); WXs[bX:, :] = WX[:C - bX, :]      # WX[pX-bX][pO]
        WOs = np.zeros((C, C)); WOs[:, bX:] = WO[:, :C - bX]      # WO[pX][pO-bX]
        ob = np.full((C, C), np.inf)
        if bX + 1 <= C - 1:
            ob[:, bX + 1:] = cmin[:, :C - bX - 1]                # overbid: min_{m<=pO-bX-1} WO[pX][m]
        tie = 0.5 * (WXs + WOs)
        inner = np.where(pO_idx >= bX, tie, WXs)                 # pO<bX (bX>pO): X wins outright
        if bX >= 1:
            inner = np.where(pO_idx >= bX, np.minimum(inner, WXs), inner)   # underbid
        inner = np.minimum(inner, ob)                            # overbid (inf where N/A)
        V = np.maximum(V, np.where(pX_idx >= bX, inner, -1.0))   # only bX<=pX
    return V


def solve_board_U_np(WX, WO, C, pX_idx, pO_idx):
    """V[pX][pO] = min_{bO<=pO} max over X's guarded response (mirror of L)."""
    cmax = np.maximum.accumulate(WX, axis=0)        # cmax[m][q] = max(WX[0..m][q])
    V = np.full((C, C), 2.0)
    for bO in range(C):
        WXs = np.zeros((C, C)); WXs[bO:, :] = WX[:C - bO, :]      # WX[pX-bO][pO]
        WOs = np.zeros((C, C)); WOs[:, bO:] = WO[:, :C - bO]      # WO[pX][pO-bO]
        ob = np.full((C, C), -np.inf)
        if bO + 1 <= C - 1:
            ob[bO + 1:, :] = cmax[:C - bO - 1, :]                # X overbid: max_{j<=pX-bO-1} WX[j][pO]
        tie = 0.5 * (WXs + WOs)
        inner = np.where(pX_idx >= bO, tie, WOs)                 # pX<bO (bO>pX): O wins outright
        if bO >= 1:
            inner = np.where(pX_idx >= bO, np.maximum(inner, WOs), inner)   # X underbid -> O wins
        inner = np.maximum(inner, ob)                            # X overbid (-inf where N/A)
        V = np.minimum(V, np.where(pO_idx >= bO, inner, 2.0))    # only bO<=pO
    return V


def solve_all_np(cap=CAP):
    layers = enumerate_boards_by_k()
    C = cap + 1
    pX_idx = np.arange(C).reshape(C, 1)
    pO_idx = np.arange(C).reshape(1, C)
    vL, vU = {}, {}
    for k in range(9, 0, -1):
        for board in layers[k]:
            tv = terminal_value(board)
            if tv is not None:
                vL[board] = tv
                vU[board] = tv
            else:
                vL[board] = solve_board_L_np(build_WX_np(board, vL, C),
                                             build_WO_np(board, vL, C), C, pX_idx, pO_idx)
                vU[board] = solve_board_U_np(build_WX_np(board, vU, C),
                                             build_WO_np(board, vU, C), C, pX_idx, pO_idx)
    return vL, vU


def opening_analysis(value, cap, mode):
    """At the root: optimal opening bid set + value + best first-X placement.
    mode 'L' (security for the move-buyer, max-min) or 'U' (min-max)."""
    empty = ('.',) * 9
    xcells = [_place(empty, c, 'X') for c in range(9)]
    WXr = []
    best_cell = []
    for j in range(cap + 1):
        vc = [(float(vget(value, xcells[c], j, cap)), c) for c in range(9)]
        v, c = max(vc)
        WXr.append(v)
        best_cell.append(c)

    def g(b1, b2):
        if b1 > b2:
            return WXr[cap - b1]
        if b1 < b2:
            return 1.0 - WXr[cap - b2]
        return 0.5

    if mode == 'L':
        scored = [(min(g(b1, b2) for b2 in range(cap + 1)), b1) for b1 in range(cap + 1)]
        best = max(v for v, _ in scored)
    else:
        scored = [(max(g(b1, b2) for b1 in range(cap + 1)), b2) for b2 in range(cap + 1)]
        best = min(v for v, _ in scored)
    bids = [b for v, b in scored if abs(v - best) < 1e-9]
    return best, bids, WXr, best_cell


def _cell_type(c):
    return 'center' if c == 4 else ('corner' if c in (0, 2, 6, 8) else 'edge')


if __name__ == '__main__':
    import time

    # --- regression anchor: numpy MUST equal pure solver at small cap ---
    from solver import solve_all as solve_all_pure
    vLp, vUp = solve_all_pure(6)
    vLn, vUn = solve_all_np(6)
    md = 0.0
    for board, a in vLn.items():
        if isinstance(a, np.ndarray):
            md = max(md, float(np.max(np.abs(a - np.array(vLp[board])))),
                     float(np.max(np.abs(vUn[board] - np.array(vUp[board])))))
    print(f'[regression] cap=6 numpy-vs-pure max|Δ| = {md:.2e}  '
          f'({"OK" if md < 1e-12 else "MISMATCH!"})')

    # --- full run ---
    for cap in (100,):
        t0 = time.time()
        vL, vU = solve_all_np(cap)
        Lr, Ur = solve_root(vL, vU, cap)
        dt = time.time() - t0
        print(f'\ncap={cap}: L_root={Lr:.6f}  U_root={Ur:.6f}  '
              f'gap={Ur - Lr:.6f}  [{dt:.1f}s, {len(vL)} boards]')
        for mode in ('L', 'U'):
            best, bids, WXr, best_cell = opening_analysis(vL if mode == 'L' else vU, cap, mode)
            rng = f'{bids[0]}..{bids[-1]}' if len(bids) > 1 else f'{bids[0]}'
            # placement for the smallest optimal opening bid
            b = bids[0]
            print(f'  [{mode}] root value={best:.4f}  optimal opening bid(s)={rng} '
                  f'(n={len(bids)})  first X @ {_cell_type(best_cell[cap - b])}')
