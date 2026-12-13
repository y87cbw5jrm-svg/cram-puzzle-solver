#!/usr/bin/env python3
"""cram_cpu.py: run CRAM's released Sudoku and maze models on a CPU: no GPU, no Triton. An unofficial port.

CRAM is Prefrontal-AI's "Compact Reasoning Associative Memory" (github.com/Prefrontal-AI/CRAM, Apache-2.0).
Put this file at the top of a clone of that repository (or pass --repo). Needs Python 3.10+, numpy, numba, torch.

  python cram_cpu.py solve ..3.2.6..9..3.5..1..18.64....81.29..7.......8..67.82....26.95..8..2.3..9..5.1.3..
  python cram_cpu.py bench puzzles.txt --n 200        # a text file, a CSV, or a .npz of scripts/prepare_data.py
  python cram_cpu.py fit train.txt --out mine.pt      # the paper's 32-update fit, then: solve/bench --model mine.pt
  python cram_cpu.py maze --kind walled --n 100       # generated mazes, or --data <dir of the Maze-Unique files>

What is the same as the repo: the energy, the checkpoints, the stopping constants recorded for them, the search
(focused Gibbs, 4 chains, cyclic annealing, stop at E <= tau + 1e-3, a budget of 4e11 flop) and the fit recipe
(experiments/sudoku.py train and prepare). What differs: the search's random numbers (splitmix64, not Triton's
Philox), so single runs differ from the GPU's while their statistics agree; fields in float64.
Puzzle text: 81 characters of 1-9 for clues and . or 0 for blanks; a second 81-character string on the same line, if
any, is taken as the solution (as in the Sudoku-Extreme CSV files).
"""
import argparse
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
import torch

N, V = 81, 9
_rc = np.arange(N)
PEER = ((_rc[:, None] // 9 == _rc[None] // 9) | (_rc[:, None] % 9 == _rc[None] % 9)
        | ((_rc[:, None] // 27 == _rc[None] // 27) & (_rc[:, None] % 9 // 3 == _rc[None] % 9 // 3))) & ~np.eye(N, dtype=bool)


# ------------------------------------------------------------------------------------------------ puzzles
def read_puzzles(path, start=0, n=None):
    """(clues (q, 81) int64: digit 0-8 at a clue, -1 blank; solutions (q, 81) 0-8, or None where not given)."""
    path = Path(path)
    if path.suffix == '.npz':
        f = np.load(path)
        sol = f['solutions'][start:None if n is None else start + n].astype(np.int64) - 1
        mask = f['clue_mask'][start:None if n is None else start + n].astype(bool)
        return np.where(mask, sol, -1), sol
    clues, sols = [], []
    for line in path.read_text().splitlines():
        toks = re.findall(r'[0-9.]{81}', line)
        if not toks:
            continue
        clues.append([int(c) - 1 if c not in '.0' else -1 for c in toks[0]])
        sols.append([int(c) - 1 for c in toks[1]] if len(toks) > 1 and '.' not in toks[1] and '0' not in toks[1] else None)
    clues, sols = clues[start:None if n is None else start + n], sols[start:None if n is None else start + n]
    return np.array(clues, np.int64), sols


def parse(text):
    t = re.sub(r'[^0-9.]', '', text)
    if len(t) != 81:
        sys.exit(f'a puzzle is 81 characters of 1-9 and . or 0; got {len(t)}')
    return np.array([int(c) - 1 if c not in '.0' else -1 for c in t], np.int64)


def valid(board, clue):
    """board (81,) 0-8 is a complete Sudoku solution that keeps the clues (the rules, used only to check)."""
    if np.any((clue >= 0) & (board != clue)):
        return False
    return not np.any(PEER & (board[:, None] == board[None]))


def classical(clue):
    """The solution of a puzzle by depth-first search with the most-constrained cell first (to label training puzzles
    given without a solution). Returns (81,) 0-8, or None."""
    rows, cols, boxes, g = [0] * 9, [0] * 9, [0] * 9, [int(d) for d in clue]
    box = lambda i: (i // 27) * 3 + (i % 9) // 3
    for i, d in enumerate(g):
        if d >= 0:
            b = 1 << d
            if (rows[i // 9] | cols[i % 9] | boxes[box(i)]) & b:
                return None
            rows[i // 9] |= b; cols[i % 9] |= b; boxes[box(i)] |= b
    empty = [i for i in range(N) if g[i] < 0]

    def rec():
        best, bm, bc = -1, 0, 10
        for i in empty:
            if g[i] < 0:
                m = ~(rows[i // 9] | cols[i % 9] | boxes[box(i)]) & 511
                c = bin(m).count('1')
                if c < bc:
                    best, bm, bc = i, m, c
                    if c == 0:
                        return False
        if best < 0:
            return True
        i, bx = best, box(best)
        while bm:
            b = bm & -bm; bm ^= b; d = b.bit_length() - 1
            g[i] = d; rows[i // 9] |= b; cols[i % 9] |= b; boxes[bx] |= b
            if rec():
                return True
            g[i] = -1; rows[i // 9] ^= b; cols[i % 9] ^= b; boxes[bx] ^= b
        return False
    return np.array(g, np.int64) if rec() else None


def show(board, clue=None):
    out = []
    for r in range(9):
        if r and r % 3 == 0:
            out.append('------+-------+------')
        cells = ['.' if board[r * 9 + c] < 0 else str(board[r * 9 + c] + 1) for c in range(9)]
        out.append(' | '.join(' '.join(cells[k:k + 3]) for k in (0, 3, 6)))
    return '\n'.join(out)


# ------------------------------------------------------------------------------------------------ the energy
def full_S(W):
    """S (81, 81, 9, 9) from W (3240, 9, 9), one table per unordered cell pair: S[i, j] = W_p, S[j, i] = W_p^T."""
    iu = np.triu_indices(N, 1)
    S = np.zeros((N, N, V, V))
    S[iu[0], iu[1]] = W
    S[iu[1], iu[0]] = np.transpose(W, (0, 2, 1))
    return S


def load_model(args):
    """dict W, B (float64 numpy), tau, ebar, hbar, name. The paper's checkpoint of --seed, or a file from `fit`."""
    if args.model:
        d = torch.load(args.model, map_location='cpu', weights_only=True)
        return {'W': d['W'].double().numpy(), 'B': d['B'].double().numpy(), 'tau': float(d['tau']),
                'ebar': float(d['ebar']), 'hbar': float(d['hbar']), 'name': args.model}
    repo = Path(args.repo)
    ck = repo / f'checkpoints/sudoku-extreme/seed{args.seed}/model.pt'
    rec = repo / 'experiments/runs/table/sudoku-extreme__cram-0-fit.json'
    if not ck.exists() or not rec.exists():
        sys.exit(f'no checkpoint at {ck}: run this inside a clone of github.com/Prefrontal-AI/CRAM or pass --repo')
    sd = torch.load(ck, map_location='cpu', weights_only=True)
    g = json.loads(rec.read_text())['extra']['gpu_timing'][args.seed]  # the constants the paper's search used
    return {'W': sd['W'].double().numpy(), 'B': sd['B'].double().numpy(), 'tau': g['tau_train'], 'ebar': g['ebar'],
            'hbar': g['hbar'], 'name': f'paper checkpoint, seed {args.seed}'}


# ------------------------------------------------------------------------------------------------ the search
@nb.njit(inline='always')
def _next(st):  # splitmix64
    st[0] += np.uint64(0x9E3779B97F4A7C15)
    z = st[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@nb.njit(inline='always')
def _unif(st):
    return (_next(st) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@nb.njit(cache=True)
def _refresh(y, G, nbr, R, Bc, free, thr, flag):
    """Exact fields G[i, a] = sum_j S[i, j, a, y_j], the energy, and the focus flags of one chain."""
    D = nbr.shape[1]
    G[:, :] = 0.0
    for j in range(N):
        for k in range(D):
            i = nbr[j, k]
            for a in range(V):
                G[i, a] += R[j, k, a, y[j]]
    E = 0.0
    for i in range(N):
        E += 0.5 * G[i, y[i]] + Bc[i, y[i]]
        flag[i] = 1 if (G[i, y[i]] + Bc[i, y[i]] > thr and free[i]) else 0
    return E


@nb.njit(cache=True, nogil=True)
def solve_one(clue, nbr, R, Bc, thr, tau_tol, C, check, period, hi, lo, T_cap, seed):
    """One puzzle, the search of cram_sudoku_general.GeneralSearch with the paper's settings: C chains from random
    boards; each move redraws one cell (uniform among flagged cells, else uniform) from the heat bath at temperature
    T = hi (lo/hi)^((t mod period)/period); a chain stops at E <= tau_tol, checked every `check` moves.
    Returns (stop move or -1, the board of the stopping chain or the lowest-energy board seen, its energy)."""
    D = nbr.shape[1]
    free = clue < 0
    freelist = np.nonzero(free)[0]
    nfree = len(freelist)
    st = np.empty(1, np.uint64); st[0] = np.uint64(seed)
    for _ in range(4):
        _next(st)
    Y = np.empty((C, N), np.int64); Gs = np.zeros((C, N, V)); flags = np.zeros((C, N), np.int64)
    Es = np.zeros(C); found = np.full(C, -1, np.int64); ycert = np.zeros((C, N), np.int64)
    for c in range(C):
        for i in range(N):
            Y[c, i] = min(int(_unif(st) * V), V - 1) if free[i] else clue[i]
        Es[c] = _refresh(Y[c], Gs[c], nbr, R, Bc, free, thr, flags[c])
    if nfree == 0:
        return 0, clue.copy(), Es[0]
    best_E = np.inf; best_y = Y[0].copy()
    Li = np.empty(V); p = np.empty(V)
    t = 0
    while t < T_cap:
        T = hi * (lo / hi) ** ((t % period) / period)
        for c in range(C):
            if found[c] >= 0:
                continue
            y = Y[c]; G = Gs[c]; flag = flags[c]; E = Es[c]
            for k in range(check):
                cell = freelist[min(int(_unif(st) * nfree), nfree - 1)]
                nfl = 0
                for i in range(N):
                    nfl += flag[i]
                if nfl > 0:
                    r = min(int(_unif(st) * nfl), nfl - 1)
                    for i in range(N):
                        if flag[i]:
                            if r == 0:
                                cell = i
                                break
                            r -= 1
                mn = np.inf
                for a in range(V):
                    Li[a] = G[cell, a] + Bc[cell, a]
                    mn = min(mn, Li[a])
                tot = 0.0
                for a in range(V):
                    p[a] = math.exp(-(Li[a] - mn) / T); tot += p[a]
                u = _unif(st) * tot; new = V - 1; acc = 0.0
                for a in range(V):
                    acc += p[a]
                    if u < acc:
                        new = a
                        break
                old = y[cell]
                if new != old:
                    for kk in range(D):
                        m = nbr[cell, kk]
                        for a in range(V):
                            G[m, a] += R[cell, kk, a, new] - R[cell, kk, a, old]
                    E += Li[new] - Li[old]
                    y[cell] = new
                    for kk in range(D):
                        m = nbr[cell, kk]
                        if m != cell:
                            flag[m] = 1 if (G[m, y[m]] + Bc[m, y[m]] > thr and free[m]) else 0
                flag[cell] = 1 if Li[new] > thr else 0
                if E <= tau_tol:
                    found[c] = t + k + 1; ycert[c] = y
                    break
            Es[c] = E
        t += check
        first = -1; fc = -1
        for c in range(C):
            if found[c] >= 0 and (first < 0 or found[c] < first):
                first = found[c]; fc = c
        if first >= 0:
            return first, ycert[fc].copy(), Es[fc]
        for c in range(C):  # the exact refresh every 4096 moves (one check)
            Es[c] = _refresh(Y[c], Gs[c], nbr, R, Bc, free, thr, flags[c])
            if Es[c] < best_E:
                best_E = Es[c]; best_y = Y[c].copy()
    return -1, best_y, best_E


class Search:
    """The paper's search settings: C 4, temperatures 0.40 -> 0.31 hbar every 524,288 moves, focus threshold
    0.45 hbar + ebar, stop at E <= tau + 1e-3, at most `cap` flop per puzzle (4e11)."""

    def __init__(self, m, cap=4e11, C=4, check=4096, period=524288):
        S = full_S(m['W'])
        nz = (S != 0).reshape(N, N, -1).any(-1) & ~np.eye(N, dtype=bool)
        self.D = D = int(nz.sum(1).max())
        self.nbr = np.repeat(np.arange(N)[:, None], D, 1)
        self.R = np.zeros((N, D, V, V))
        for i in range(N):
            js = np.nonzero(nz[i])[0]
            self.nbr[i, :len(js)] = js
            self.R[i, :len(js)] = S[js, i]
        self.Bc = np.ascontiguousarray(m['B'])
        self.hi, self.lo, self.thr = 0.40 * m['hbar'], 0.31 * m['hbar'], 0.45 * m['hbar'] + m['ebar']
        self.tau_tol = m['tau'] + 1e-3
        self.C, self.check, self.period = C, check, period
        self.fl_move = 2 * D * V + 2 * D + 1 + 5 * V + 4 + 2 * N * D * V * V / 4096  # the paper's count per move
        self.T_cap = int(cap // (self.fl_move * C))

    def solve(self, clue, seed=1):
        t0 = time.perf_counter()
        stop, board, E = solve_one(clue, self.nbr, self.R, self.Bc, self.thr, self.tau_tol, self.C, self.check,
                                   self.period, self.hi, self.lo, self.T_cap, seed)
        moves = stop if stop >= 0 else self.T_cap
        return {'stopped': bool(stop >= 0), 'valid': bool(valid(board, clue)), 'moves': int(moves),
                'flop': float(moves * self.fl_move * self.C), 'E': float(E), 'sec': time.perf_counter() - t0, 'board': board}

    def solve_many(self, clues, seed=0, threads=None, every=0):
        self.solve(clues[0], 1)  # compile
        out = [None] * len(clues)
        with ThreadPoolExecutor(threads or os.cpu_count()) as ex:
            futs = [ex.submit(self.solve, c, seed * 1_000_003 + i + 1) for i, c in enumerate(clues)]
            for i, f in enumerate(futs):
                out[i] = f.result()
                if every and (i + 1) % every == 0:
                    print(f'  {i + 1}/{len(clues)}', flush=True)
        return out


# ------------------------------------------------------------------------------------------------ the fit
def fit(sol, free, seed=0, updates=32, lr=540.0, lam=3e-3 / 9, momentum=0.5, aug=True):
    """experiments/sudoku.py train with the paper's recipe: W, B from zero; each update relabels the digits of every
    puzzle, takes the gradient of the pseudolikelihood loss over the whole set, one SGD step with heavy-ball momentum
    and lr_k = lr (1 + cos(pi k / updates)) / 2, then the proximal L1 step. sol (b, 81) 0-8, free (b, 81) bool."""
    sol, free = torch.as_tensor(sol), torch.as_tensor(free)
    iu = torch.triu_indices(N, N, 1)
    W = torch.zeros(iu.shape[1], V, V, requires_grad=True)
    B = torch.zeros(N, V, requires_grad=True)
    bufs = [torch.zeros_like(W), torch.zeros_like(B)]
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    for k in range(updates):
        s = torch.rand(len(sol), V).argsort(1).gather(1, sol) if aug else sol  # cram_sudoku.augment_digit
        S = torch.zeros(N, N, V, V).index_put((iu[0], iu[1]), W).index_put((iu[1], iu[0]), W.transpose(1, 2))
        L = torch.einsum('nmac,bmc->bna', S, torch.nn.functional.one_hot(s, V).float()) + B[None]
        nll = -torch.log_softmax(-L, -1).gather(-1, s[..., None]).squeeze(-1)
        gW, gB = torch.autograd.grad((nll * free).sum() / free.sum(), (W, B))
        lr_k = lr * 0.5 * (1 + math.cos(math.pi * k / updates))
        with torch.no_grad():
            for p, g, buf in zip((W, B), (gW, gB), bufs):
                buf.mul_(momentum).add_(g)
                p.sub_(lr_k * buf)
                p.copy_(p.sign() * (p.abs() - lr_k * lam).clamp_min(0))
    return W.detach(), B.detach(), time.perf_counter() - t0


def prepare(W, B, sol):
    """The stopping and focus constants (experiments/sudoku.py prepare): tau, the highest energy of a training
    solution; ebar, the mean own-digit local energy of a training solution; hbar, the mean positive entry of W."""
    S = full_S(W.double().numpy())
    y = np.eye(V)[np.asarray(sol)]
    L = np.einsum('nmac,bmc->bna', S, y) + B.double().numpy()[None]
    own = np.take_along_axis(L, np.asarray(sol)[..., None], 2)[..., 0]
    E = 0.5 * np.einsum('bna,bna->b', y, L - B.double().numpy()[None]) + (y * B.double().numpy()[None]).sum((1, 2))
    return float(E.max()), float(own.mean()), float(W[W > 0].mean())


# ------------------------------------------------------------------------------------------------ mazes
SIDE = 30
OFFS = [(0, 1), (1, -1), (1, 0), (1, 1)]  # cram_maze.half_offsets(1): each unordered neighbour pair once


def gen_maze(kind, rng, walled=True, min_len=60, extra=40):
    """A 30x30 maze with a unique S-G path, tokens 0 wall, 1 open, 2 S, 3 G, and its path (1 on the path).
    kind 'perfect' (randomized Kruskal) or 'loops' (Kruskal plus up to `extra` openings that make loops off the
    path; every path edge stays a bridge). walled: rooms 1..28 inside an outer wall, as the Maze-Unique mazes."""
    Rn, OFF = (14, 1) if walled else (15, 0)
    room = lambda q: (OFF + 2 * (q // Rn), OFF + 2 * (q % Rn))
    while True:
        g = np.zeros((SIDE, SIDE), np.int64)
        par = list(range(Rn * Rn))
        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        E = [(q, q + 1) for q in range(Rn * Rn) if q % Rn < Rn - 1] + [(q, q + Rn) for q in range(Rn * Rn - Rn)]
        rng.shuffle(E)
        for a, b in E:
            if find(a) != find(b):
                par[find(a)] = find(b)
                (ya, xa), (yb, xb) = room(a), room(b)
                g[ya, xa] = g[yb, xb] = g[(ya + yb) // 2, (xa + xb) // 2] = 1
        s, t = room(int(rng.integers(Rn * Rn))), room(int(rng.integers(Rn * Rn)))
        path = _bfs_path(g, s, t)
        if s == t or len(path) < min_len:
            continue
        if kind == 'loops':
            onp = {c for c in path}
            pe = {(path[i], path[i + 1]) for i in range(len(path) - 1)} | {(path[i + 1], path[i]) for i in range(len(path) - 1)}
            comp, has = -np.ones((SIDE, SIDE), np.int64), []
            for y0, x0 in zip(*np.nonzero(g)):
                if comp[y0, x0] >= 0:
                    continue
                cid, q, hp = len(has), [(y0, x0)], False
                comp[y0, x0] = cid
                while q:
                    c = q.pop(); hp |= c in onp
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        n = (c[0] + dy, c[1] + dx)
                        if 0 <= n[0] < SIDE and 0 <= n[1] < SIDE and g[n] and comp[n] < 0 and (c, n) not in pe:
                            comp[n] = cid; q.append(n)
                has.append(hp)
            uf = list(range(len(has)))
            def f2(x):
                while uf[x] != x:
                    uf[x] = uf[uf[x]]; x = uf[x]
                return x
            walls = [(y, x) for y in range(OFF, OFF + 2 * Rn - 1) for x in range(OFF, OFF + 2 * Rn - 1) if not g[y, x] and (y + x) % 2]
            rng.shuffle(walls); added = 0
            for y, x in walls:
                if added >= extra:
                    break
                a, b = ((y - 1, x), (y + 1, x)) if (y - OFF) % 2 else ((y, x - 1), (y, x + 1))
                ca, cb = f2(comp[a]), f2(comp[b])
                if ca != cb and has[ca] and has[cb]:
                    continue  # would give the path a second route
                g[y, x] = 1; comp[y, x] = ca; added += 1
                if ca != cb:
                    uf[cb] = ca; has[ca] = has[ca] or has[cb]
            if not added:
                continue
            path = _bfs_path(g, s, t)
        tok = g.copy(); tok[s] = 2; tok[t] = 3
        tgt = np.zeros_like(g)
        for c in path:
            tgt[c] = 1
        return tok, tgt


def _bfs_path(g, s, t):
    par, q, h = {s: None}, [s], 0
    while h < len(q):
        y, x = q[h]; h += 1
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (y + dy, x + dx)
            if 0 <= n[0] < SIDE and 0 <= n[1] < SIDE and g[n] and n not in par:
                par[n] = (y, x); q.append(n)
    p, c = [], t
    while c is not None and c in par:
        p.append(c); c = par[c]
    return p[::-1] if p and p[-1] == s else []


def maze_fields(K, b, tok, st):
    """(2, 30, 30): dE/ds_i[a] of every cell for the board st (0/1, walls 0), the kernel K (2, 2, 3, 3) of
    cram_maze.CRAMMazeFreeEnergy and the input costs b at open cells; zero padding outside the grid."""
    s = np.zeros((2, SIDE + 2, SIDE + 2))
    s[0, 1:-1, 1:-1] = st == 0; s[1, 1:-1, 1:-1] = st == 1
    g = np.zeros((2, SIDE, SIDE))
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                g += np.einsum('ac,cyx->ayx', K[:, :, 1 + dr, 1 + dc], s[:, 1 + dr:1 + dr + SIDE, 1 + dc:1 + dc + SIDE])
    return g - b[:, None, None] * (tok == 1)


def maze_gibbs(T, b, tok, rng, max_moves=20000):
    """cram.maze_unique.gibbs at T = 0 from every open cell on: while some open cell's state costs more than its
    other state, set one such cell (chosen uniformly) to its lower-energy state (ties: off). Returns (board, moves)."""
    K = np.zeros((2, 2, 3, 3))
    for t, (dr, dc) in enumerate(OFFS):
        K[:, :, 1 + dr, 1 + dc] = T[t]; K[:, :, 1 - dr, 1 - dc] = T[t].T
    st = (tok != 0).astype(np.int64)
    for moves in range(max_moves):
        g = maze_fields(K, b, tok, st)
        own = np.where(st == 1, g[1], g[0])
        bad = np.argwhere((tok == 1) & (own > g.min(0)))
        if not len(bad):
            return st, moves
        y, x = bad[rng.integers(len(bad))]
        st[y, x] = 1 if g[1, y, x] < g[0, y, x] else 0
    return st, max_moves


# ------------------------------------------------------------------------------------------------ commands
def cmd_solve(a):
    m = load_model(a)
    clue = parse(a.puzzle)
    s = Search(m, cap=a.cap)
    print(f'model: {m["name"]}  ({int((m["W"] != 0).sum())} nonzero couplings)')
    print(show(clue), '\n')
    s.solve(np.zeros(N, np.int64))  # compiles the search (a few seconds the first time; cached after)
    r = s.solve(clue, a.run_seed)
    print(show(r['board']), '\n')
    how = f'energy {r["E"]:.5f} <= tau + 0.001 = {m["tau"] + 1e-3:.5f}' if r['stopped'] else 'hit the compute budget (no stop)'
    print(f'stopped: {how}\nmoves per chain: {r["moves"]:,}  compute: {r["flop"] / 1e9:.2f} GFLOP  time: {r["sec"] * 1e3:.0f} ms')
    print('rules check (the model never sees the rules):', 'a valid solution' if r['valid'] else 'NOT a valid solution')


def summary(res):
    st = np.array([r['stopped'] for r in res]); ok = np.array([r['valid'] for r in res]); fl = np.array([r['flop'] for r in res])
    sec = np.array([r['sec'] for r in res])
    return {'puzzles': len(res), 'solved': int((st & ok).sum()), 'wrong_stops': int((st & ~ok).sum()),
            'budget_failures': int((~st).sum()), 'gflop_median': float(np.median(fl) / 1e9),
            'gflop_p99': float(np.quantile(fl, .99) / 1e9), 'gflop_max': float(fl.max() / 1e9),
            'cpu_sec_median': float(np.median(sec)), 'cpu_sec_total': float(sec.sum())}


def cmd_bench(a):
    m = load_model(a)
    clues, _ = read_puzzles(a.file, a.start, a.n)
    print(f'model: {m["name"]}; {len(clues)} puzzles from {a.file}; {a.threads or os.cpu_count()} threads', flush=True)
    t0 = time.perf_counter()
    res = Search(m, cap=a.cap).solve_many(list(clues), seed=a.run_seed, threads=a.threads, every=max(1, len(clues) // 10))
    s = summary(res); s['wall_sec'] = time.perf_counter() - t0
    n = s['puzzles']
    print(f"solved {s['solved']}/{n} ({100 * s['solved'] / n:.2f}%)   wrong stops {s['wrong_stops']}   budget failures {s['budget_failures']}")
    print(f"compute per puzzle: median {s['gflop_median']:.3f} GFLOP, p99 {s['gflop_p99']:.2f}, max {s['gflop_max']:.2f}")
    print(f"CPU time per puzzle: median {s['cpu_sec_median'] * 1e3:.0f} ms; wall {s['wall_sec']:.1f} s")
    if a.out:
        Path(a.out).write_text(json.dumps({'summary': s, 'per_puzzle': [{k: v for k, v in r.items() if k != 'board'} for r in res]}))


def cmd_fit(a):
    clues, sols = read_puzzles(a.file, a.start, a.n)
    if isinstance(sols, list):
        missing = [i for i, s in enumerate(sols) if s is None]
        if missing:
            print(f'solving {len(missing)} puzzles given without a solution (classical search) ...', flush=True)
        for i in missing:
            sols[i] = classical(clues[i])
            if sols[i] is None:
                sys.exit(f'puzzle {i} has no solution')
        sols = np.array(sols, np.int64)
    free = clues < 0
    torch.set_num_threads(a.threads or os.cpu_count())
    W, B, sec = fit(torch.as_tensor(sols), torch.as_tensor(free), seed=a.fit_seed, updates=a.updates)
    tau, ebar, hbar = prepare(W, B, sols)
    torch.save({'W': W, 'B': B, 'tau': tau, 'ebar': ebar, 'hbar': hbar}, a.out)
    nzp = (W != 0).reshape(len(W), -1).any(1).numpy()
    iu = np.triu_indices(N, 1)
    print(f'fit {len(sols)} puzzles, {a.updates} updates in {sec:.2f} s on the CPU; {int((W != 0).sum())} nonzero entries of W, {int((B != 0).sum())} of B')
    print(f'cell pairs with a nonzero table: {int(nzp.sum())}, of which share a row, column or box: {int((nzp & PEER[iu]).sum())} (there are 810 such pairs)')
    print(f'tau {tau:.6g}  ebar {ebar:.6g}  hbar {hbar:.6g}  -> {a.out}')


def cmd_maze(a):
    sd = torch.load(Path(a.repo) / f'checkpoints/maze-unique/seed{a.seed}/model.pt', map_location='cpu', weights_only=True)
    T, b = sd['T'].double().numpy(), sd['b'].double().numpy()
    rng = np.random.default_rng(a.run_seed)
    if a.data:
        X = np.load(Path(a.data) / 'test/all__inputs.npy').astype(np.int64)[:a.n]
        Y = np.load(Path(a.data) / 'test/all__labels.npy').astype(np.int64)[:a.n]
        mazes = [((x - 1).reshape(SIDE, SIDE), ((y == 5) | (x == 3) | (x == 4)).astype(np.int64).reshape(SIDE, SIDE)) for x, y in zip(X, Y)]
        what = f'Maze-Unique test mazes from {a.data}'
    else:
        mazes = [gen_maze('loops' if a.kind == 'loops' else 'perfect', rng, walled=a.kind != 'open') for _ in range(a.n)]
        what = f'generated mazes, kind {a.kind}'
    right, moves, t0 = 0, [], time.perf_counter()
    for tok, tgt in mazes:
        st, mv = maze_gibbs(T, b, tok, rng)
        right += bool(np.all((st == tgt) | (tok != 1))); moves.append(mv)
    print(f'{what}: {right}/{len(mazes)} solved (every open cell right), median {int(np.median(moves))} moves, {time.perf_counter() - t0:.1f} s')
    print('the 18 numbers: T =', np.round(T, 3).tolist(), ' b =', np.round(b, 3).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo', default=str(Path(__file__).resolve().parent), help='the CRAM clone (default: this folder)')
    sub = p.add_subparsers(dest='cmd', required=True)
    def common(q, model=True):
        q.add_argument('--seed', type=int, default=0, choices=(0, 1, 2), help="the paper's checkpoint seed")
        q.add_argument('--run-seed', type=int, default=1, help='seed of the search')
        if model:
            q.add_argument('--model', help='a model file written by fit (instead of the paper checkpoint)')
            q.add_argument('--cap', type=float, default=4e11, help='compute budget per puzzle in flop (paper: 4e11)')
        q.add_argument('--threads', type=int, default=0)
    q = sub.add_parser('solve', help='solve one puzzle'); q.add_argument('puzzle'); common(q); q.set_defaults(f=cmd_solve)
    q = sub.add_parser('bench', help='solve a file of puzzles and summarize')
    q.add_argument('file'); q.add_argument('--start', type=int, default=0); q.add_argument('--n', type=int)
    q.add_argument('--out'); common(q); q.set_defaults(f=cmd_bench)
    q = sub.add_parser('fit', help="fit a new energy with the paper's recipe")
    q.add_argument('file'); q.add_argument('--start', type=int, default=0); q.add_argument('--n', type=int, default=1000)
    q.add_argument('--out', default='cram-fit.pt'); q.add_argument('--updates', type=int, default=32)
    q.add_argument('--fit-seed', type=int, default=0); q.add_argument('--threads', type=int, default=0); q.set_defaults(f=cmd_fit)
    q = sub.add_parser('maze', help='run the 18-parameter maze model')
    q.add_argument('--kind', default='walled', choices=('walled', 'loops', 'open'))
    q.add_argument('--n', type=int, default=100); q.add_argument('--data', help='folder maze-30x30-unique-1k of Maze-Unique')
    common(q, model=False); q.set_defaults(f=cmd_maze)
    a = p.parse_args()
    a.f(a)


if __name__ == '__main__':
    main()
