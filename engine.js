/* CRAM engine: the Sudoku energy, its focused Gibbs search and its pseudolikelihood fit, and the Maze-Unique energy,
   its T = 0 focused Gibbs and its fit. A port of Prefrontal-AI/CRAM (experiments/sudoku.py, cram/cram_sudoku_general.py,
   cram/cram_sudoku_search.py, cram/maze_unique.py, cram/cram_maze.py) with the paper's settings. Runs as a Web Worker
   (Sudoku search and fit), in the page (mazes) and in Node (tests). */
(function (root) {
  'use strict';
  const N = 81, V = 9, NP = 3240;

  function sfc32(a, b, c, d) {
    return function () {
      a |= 0; b |= 0; c |= 0; d |= 0;
      const t = (a + b | 0) + d | 0;
      d = d + 1 | 0; a = b ^ b >>> 9; b = c + (c << 3) | 0; c = c << 21 | c >>> 11; c = c + t | 0;
      return (t >>> 0) / 4294967296;
    };
  }
  function rng(seed) { const r = sfc32(0x9e3779b9, 0x243f6a88 ^ (seed * 7919), 0xb7e15162, seed >>> 0); for (let i = 0; i < 20; i++) r(); return r; }

  // ---------------------------------------------------------------- Sudoku model
  // entries: flat [i, j, a, c, v, ...] with i < j: S[i,j,a,c] = v and S[j,i,c,a] = v. B: 81*9 input costs (or empty).
  function buildSudoku(entries, B, tau, ebar, hbar, rel) {
    const S = new Float64Array(N * N * V * V);
    for (let k = 0; k < entries.length; k += 5) {
      const i = entries[k], j = entries[k + 1], a = entries[k + 2], c = entries[k + 3], v = entries[k + 4];
      S[((i * N + j) * V + a) * V + c] = v;
      S[((j * N + i) * V + c) * V + a] = v;
    }
    const lists = []; let D = 1;
    for (let i = 0; i < N; i++) {
      const js = [];
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        const o = (i * N + j) * 81;
        for (let t = 0; t < 81; t++) if (S[o + t] !== 0) { js.push(j); break; }
      }
      lists.push(js); D = Math.max(D, js.length);
    }
    const nbr = new Int32Array(N * D), R = new Float64Array(N * D * 81);
    for (let i = 0; i < N; i++) for (let k = 0; k < D; k++) {
      const js = lists[i];
      nbr[i * D + k] = k < js.length ? js[k] : i;
      // R[i,k] = S[nbr, i], stored as R[i,k,c,a] so that the 9 field changes of a move are contiguous
      if (k < js.length) { const o = (js[k] * N + i) * 81, q = (i * D + k) * 81; for (let a = 0; a < V; a++) for (let c = 0; c < V; c++) R[q + c * V + a] = S[o + a * V + c]; }
    }
    const Bc = new Float64Array(N * V); if (B && B.length) Bc.set(B);
    const [hi, lo, th] = rel || [0.40, 0.31, 0.45];
    return { S, nbr, R, D, Bc, tau, ebar, hbar, hi: hi * hbar, lo: lo * hbar, thr: th * hbar + ebar, tauTol: tau + 1e-3,
      flMove: 2 * D * V + 2 * D + 1 + 5 * V + 4 + 2 * N * D * V * V / 4096 };
  }

  // the mean same-digit cost between cell i and every cell j (for the "what it learned" map)
  function couplings(m, i) {
    const out = new Float64Array(N);
    for (let j = 0; j < N; j++) { if (j === i) continue; let s = 0; for (let d = 0; d < V; d++) s += m.S[((i * N + j) * V + d) * V + d]; out[j] = s / V; }
    return out;
  }

  // ---------------------------------------------------------------- Sudoku search (GeneralSearch protocol)
  // clue: Int8Array(81) digit 0-8 at a clue, -1 at a free cell. Each chain keeps its flagged cells in a set (list +
  // positions), so a uniform flagged cell is drawn in O(1); the distribution of moves is that of the reference kernel.
  function Solver(m, clue, seed, opt) {
    opt = opt || {};
    this.m = m; this.C = opt.C || 4; this.check = 4096; this.period = 524288;
    this.cap = opt.cap || 4e11; this.Tcap = Math.floor(this.cap / (m.flMove * this.C));
    this.r = rng(seed); this.t = 0; this.done = false; this.stopT = -1; this.board = null;
    const C = this.C;
    this.free = new Uint8Array(N); this.freelist = [];
    for (let i = 0; i < N; i++) if (clue[i] < 0) { this.free[i] = 1; this.freelist.push(i); }
    this.freelist = Int32Array.from(this.freelist);
    this.Y = new Int32Array(C * N); this.G = new Float64Array(C * N * V);
    this.FL = new Int32Array(C * N); this.FP = new Int32Array(C * N); this.NF = new Int32Array(C);
    this.E = new Float64Array(C); this.found = new Int32Array(C).fill(-1); this.cert = new Int32Array(C * N);
    for (let c = 0; c < C; c++) {
      for (let i = 0; i < N; i++) this.Y[c * N + i] = this.free[i] ? Math.min(8, Math.floor(this.r() * V)) : clue[i];
      this.refresh(c);
    }
    this.bestE = Infinity; this.bestC = 0; this.bestBoard = Array.from(this.Y.subarray(0, N));
    if (!this.freelist.length) { this.done = true; this.stopT = 0; this.board = Array.from(clue); }
  }
  Solver.prototype.refresh = function (c) {
    const m = this.m, D = m.D, R = m.R, y = this.Y.subarray(c * N, c * N + N), G = this.G.subarray(c * N * V, (c + 1) * N * V);
    const FL = this.FL.subarray(c * N, c * N + N), FP = this.FP.subarray(c * N, c * N + N);
    G.fill(0);
    for (let j = 0; j < N; j++) { const yc = y[j]; for (let k = 0; k < D; k++) { const i = m.nbr[j * D + k], o = (j * D + k) * 81 + yc * V; for (let a = 0; a < V; a++) G[i * V + a] += R[o + a]; } }
    let E = 0, nf = 0;
    for (let i = 0; i < N; i++) {
      const g = G[i * V + y[i]], b = m.Bc[i * V + y[i]];
      E += 0.5 * g + b;
      if (g + b > m.thr && this.free[i]) { FP[i] = nf; FL[nf++] = i; } else FP[i] = -1;
    }
    this.NF[c] = nf; this.E[c] = E;
  };
  // one check: `check` moves of every chain, then the stop test and the exact refresh
  Solver.prototype.stepCheck = function () {
    const m = this.m, D = m.D, C = this.C, r = this.r, nb = m.nbr, R = m.R, Bc = m.Bc, thr = m.thr, free = this.free;
    const T = m.hi * Math.pow(m.lo / m.hi, (this.t % this.period) / this.period), iT = 1 / T;
    const fl = this.freelist, nfree = fl.length, Li = new Float64Array(V), p = new Float64Array(V);
    for (let c = 0; c < C; c++) {
      if (this.found[c] >= 0) continue;
      const y = this.Y.subarray(c * N, c * N + N), G = this.G.subarray(c * N * V, (c + 1) * N * V);
      const FL = this.FL.subarray(c * N, c * N + N), FP = this.FP.subarray(c * N, c * N + N);
      let E = this.E[c], nf = this.NF[c];
      const setFlag = (i, on) => {
        const q = FP[i];
        if (on) { if (q < 0) { FP[i] = nf; FL[nf++] = i; } }
        else if (q >= 0) { const last = FL[--nf]; FL[q] = last; FP[last] = q; FP[i] = -1; }
      };
      for (let k = 0; k < this.check; k++) {
        const cell = nf > 0 ? FL[Math.min(nf - 1, Math.floor(r() * nf))] : fl[Math.min(nfree - 1, Math.floor(r() * nfree))];
        const cv = cell * V;
        let mn = Infinity;
        for (let a = 0; a < V; a++) { const v = G[cv + a] + Bc[cv + a]; Li[a] = v; if (v < mn) mn = v; }
        let tot = 0; for (let a = 0; a < V; a++) { const e = Math.exp((mn - Li[a]) * iT); p[a] = e; tot += e; }
        let u = r() * tot, nw = V - 1; for (let a = 0; a < V; a++) { u -= p[a]; if (u < 0) { nw = a; break; } }
        const old = y[cell];
        if (nw !== old) {
          const base = cell * D;
          for (let kk = 0; kk < D; kk++) {
            const j = nb[base + kk], o = (base + kk) * 81, on = o + nw * V, oo = o + old * V, jv = j * V;
            for (let a = 0; a < V; a++) G[jv + a] += R[on + a] - R[oo + a];
          }
          E += Li[nw] - Li[old]; y[cell] = nw;
          for (let kk = 0; kk < D; kk++) { const j = nb[base + kk]; if (j !== cell) setFlag(j, free[j] === 1 && G[j * V + y[j]] + Bc[j * V + y[j]] > thr); }
        }
        setFlag(cell, Li[nw] > thr);
        if (E <= m.tauTol) { this.found[c] = this.t + k + 1; this.cert.set(y, c * N); break; }
      }
      this.E[c] = E; this.NF[c] = nf;
    }
    this.t += this.check;
    let first = -1, fc = -1;
    for (let c = 0; c < C; c++) if (this.found[c] >= 0 && (first < 0 || this.found[c] < first)) { first = this.found[c]; fc = c; }
    if (first >= 0) { this.done = true; this.stopT = first; this.board = Array.from(this.cert.subarray(fc * N, fc * N + N)); this.bestC = fc; this.bestE = this.E[fc]; return; }
    for (let c = 0; c < C; c++) this.refresh(c);
    for (let c = 0; c < C; c++) if (this.E[c] < this.bestE) { this.bestE = this.E[c]; this.bestC = c; this.bestBoard = Array.from(this.Y.subarray(c * N, c * N + N)); }
    if (this.t >= this.Tcap) { this.done = true; this.board = this.bestBoard; }
  };
  Solver.prototype.snapshot = function () {
    let c = 0; for (let k = 1; k < this.C; k++) if (this.E[k] < this.E[c]) c = k;
    const moves = this.done && this.stopT >= 0 ? this.stopT : this.t;
    const flags = this.done ? null : Array.from(this.FP.subarray(c * N, c * N + N), q => q >= 0 ? 1 : 0);
    return { board: this.done ? this.board : Array.from(this.Y.subarray(c * N, c * N + N)), flags,
      E: this.done ? this.bestE : this.E[c], moves, flop: moves * this.m.flMove * this.C, done: this.done, stopped: this.stopT >= 0 };
  };

  // the rules of Sudoku, used only to check an answer (never by the model)
  function checkBoard(board, clue) {
    const bad = new Uint8Array(N); let ok = true;
    for (let i = 0; i < N; i++) {
      if (clue && clue[i] >= 0 && board[i] !== clue[i]) { bad[i] = 1; ok = false; }
      for (let j = i + 1; j < N; j++) {
        const ri = i / 9 | 0, ci = i % 9, rj = j / 9 | 0, cj = j % 9;
        const peer = ri === rj || ci === cj || ((ri / 3 | 0) === (rj / 3 | 0) && (ci / 3 | 0) === (cj / 3 | 0));
        if (peer && board[i] === board[j]) { bad[i] = bad[j] = 1; ok = false; }
      }
    }
    return { ok, bad };
  }

  // ---------------------------------------------------------------- Sudoku fit (experiments/sudoku.py train + prepare)
  // sol: Int8Array(b*81) digits 0-8; free: Uint8Array(b*81). Returns a model dict for buildSudoku plus diagnostics.
  function trainSudoku(sol, free, b, opt, onUpdate) {
    opt = Object.assign({ lr: 540, lam: 3e-3 / 9, momentum: 0.5, updates: 32, aug: true, seed: 0 }, opt || {});
    const pidx = new Int32Array(N * N), pi = new Int32Array(NP), pj = new Int32Array(NP);
    for (let i = 0, p = 0; i < N; i++) for (let j = i + 1; j < N; j++, p++) { pidx[i * N + j] = pidx[j * N + i] = p; pi[p] = i; pj[p] = j; }
    const W = new Float64Array(NP * 81), B = new Float64Array(N * V), gW = new Float64Array(NP * 81), gB = new Float64Array(N * V);
    const bW = new Float64Array(NP * 81), bB = new Float64Array(N * V);
    const r = rng(1000 + opt.seed), y = new Int32Array(N), fld = new Float64Array(N * V), e = new Float64Array(N * V), perm = new Int32Array(V);
    let nfree = 0; for (let t = 0; t < b * N; t++) nfree += free[t];
    const losses = [];
    for (let k = 0; k < opt.updates; k++) {
      gW.fill(0); gB.fill(0); let loss = 0;
      for (let q = 0; q < b; q++) {
        if (opt.aug) { const u = Array.from({ length: V }, () => r()); const ord = [...u.keys()].sort((x, z) => u[x] - u[z]); for (let d = 0; d < V; d++) perm[d] = ord[d]; }
        else for (let d = 0; d < V; d++) perm[d] = d;
        for (let i = 0; i < N; i++) y[i] = perm[sol[q * N + i]];
        for (let i = 0; i < N; i++) {
          for (let a = 0; a < V; a++) fld[i * V + a] = B[i * V + a];
          for (let j = 0; j < N; j++) {
            if (j === i) continue;
            const o = pidx[i * N + j] * 81, yj = y[j];
            if (i < j) for (let a = 0; a < V; a++) fld[i * V + a] += W[o + a * V + yj];
            else for (let a = 0; a < V; a++) fld[i * V + a] += W[o + yj * V + a];
          }
        }
        for (let i = 0; i < N; i++) {
          if (!free[q * N + i]) { for (let a = 0; a < V; a++) e[i * V + a] = 0; continue; }
          let mn = Infinity; for (let a = 0; a < V; a++) mn = Math.min(mn, fld[i * V + a]);
          let z = 0; for (let a = 0; a < V; a++) z += Math.exp(-(fld[i * V + a] - mn));
          loss += (fld[i * V + y[i]] - mn) + Math.log(z);
          for (let a = 0; a < V; a++) e[i * V + a] = ((a === y[i] ? 1 : 0) - Math.exp(-(fld[i * V + a] - mn)) / z) / nfree;
        }
        for (let i = 0; i < N; i++) {
          if (!free[q * N + i]) continue;
          for (let a = 0; a < V; a++) gB[i * V + a] += e[i * V + a];
          for (let j = 0; j < N; j++) {
            if (j === i) continue;
            const o = pidx[i * N + j] * 81, yj = y[j];
            if (i < j) for (let a = 0; a < V; a++) gW[o + a * V + yj] += e[i * V + a];
            else for (let a = 0; a < V; a++) gW[o + yj * V + a] += e[i * V + a];
          }
        }
      }
      const lr = opt.lr * 0.5 * (1 + Math.cos(Math.PI * k / opt.updates)), sh = lr * opt.lam;
      const upd = (P, g, buf) => { for (let t = 0; t < P.length; t++) { buf[t] = opt.momentum * buf[t] + g[t]; let v = P[t] - lr * buf[t]; const av = Math.abs(v) - sh; P[t] = av > 0 ? Math.sign(v) * av : 0; } };
      upd(W, gW, bW); upd(B, gB, bB);
      losses.push(loss / nfree);
      if (onUpdate) onUpdate(k + 1, loss / nfree);
    }
    // prepare: tau (highest training-solution energy), ebar (mean own local energy), hbar (mean positive entry of W)
    const entries = []; let hs = 0, hn = 0;
    for (let p = 0; p < NP; p++) for (let t = 0; t < 81; t++) { const v = W[p * 81 + t]; if (v !== 0) { entries.push(pi[p], pj[p], t / 9 | 0, t % 9, v); if (v > 0) { hs += v; hn++; } } }
    let tau = -Infinity, own = 0;
    for (let q = 0; q < b; q++) {
      let E = 0;
      for (let i = 0; i < N; i++) {
        let g = 0; const yi = sol[q * N + i];
        for (let j = 0; j < N; j++) { if (j === i) continue; const o = pidx[i * N + j] * 81, yj = sol[q * N + j]; g += i < j ? W[o + yi * V + yj] : W[o + yj * V + yi]; }
        E += 0.5 * g + B[i * V + yi]; own += g + B[i * V + yi];
      }
      tau = Math.max(tau, E);
    }
    return { entries, B: Array.from(B), tau, ebar: own / (b * N), hbar: hn ? hs / hn : 1, losses, W, nonzero: entries.length / 5 + B.filter(v => v !== 0).length };
  }

  // ---------------------------------------------------------------- Mazes (30 x 30; tokens 0 wall, 1 open, 2 S, 3 G)
  const SIDE = 30;
  function genMaze(kind, walled, seed) {
    const r = rng(seed), Rn = walled ? 14 : 15, OFF = walled ? 1 : 0;
    const room = q => [OFF + 2 * Math.floor(q / Rn), OFF + 2 * (q % Rn)];
    for (;;) {
      const g = new Int8Array(SIDE * SIDE);
      const carve = (qa, qb) => { const [ya, xa] = room(qa), [yb, xb] = room(qb); g[ya * SIDE + xa] = g[yb * SIDE + xb] = 1; g[((ya + yb) / 2) * SIDE + (xa + xb) / 2] = 1; };
      const nR = Rn * Rn, nbrs = q => { const i = Math.floor(q / Rn), j = q % Rn, o = []; if (i > 0) o.push(q - Rn); if (i < Rn - 1) o.push(q + Rn); if (j > 0) o.push(q - 1); if (j < Rn - 1) o.push(q + 1); return o; };
      if (kind === 'dfs') {
        const seen = new Uint8Array(nR), st = [Math.floor(r() * nR)]; seen[st[0]] = 1;
        while (st.length) { const q = st[st.length - 1], nb = nbrs(q).filter(n => !seen[n]); if (!nb.length) { st.pop(); continue; } const n = nb[Math.floor(r() * nb.length)]; seen[n] = 1; carve(q, n); st.push(n); }
      } else {
        const par = Array.from({ length: nR }, (_, i) => i), find = x => { while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; } return x; };
        const E = []; for (let q = 0; q < nR; q++) for (const n of nbrs(q)) if (n > q) E.push([q, n]);
        for (let i = E.length - 1; i > 0; i--) { const k = Math.floor(r() * (i + 1)); [E[i], E[k]] = [E[k], E[i]]; }
        for (const [a, b] of E) { const fa = find(a), fb = find(b); if (fa !== fb) { par[fa] = fb; carve(a, b); } }
      }
      const [sy, sx] = room(Math.floor(r() * nR)), [gy, gx] = room(Math.floor(r() * nR));
      const s = sy * SIDE + sx, t = gy * SIDE + gx;
      if (s === t) continue;
      let path = bfsPath(g, s, t);
      if (!path || path.length < 60) continue;
      if (kind === 'loops' && !addLoops(g, path, s, t, r, OFF, Rn)) continue;
      path = bfsPath(g, s, t);
      const tok = Int8Array.from(g); tok[s] = 2; tok[t] = 3;
      const tgt = new Uint8Array(SIDE * SIDE); for (const c of path) tgt[c] = 1;
      return { tok, tgt, kind, walled };
    }
  }
  function bfsPath(g, s, t, block) {
    const par = new Int32Array(SIDE * SIDE).fill(-2); par[s] = -1; const q = [s];
    for (let h = 0; h < q.length; h++) {
      const c = q[h], y = Math.floor(c / SIDE), x = c % SIDE;
      for (const [dy, dx] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const ny = y + dy, nx = x + dx, n = ny * SIDE + nx;
        if (ny < 0 || nx < 0 || ny >= SIDE || nx >= SIDE || !g[n] || par[n] !== -2 || n === block) continue;
        par[n] = c; q.push(n);
      }
    }
    if (par[t] === -2) return null;
    const p = []; for (let c = t; c !== -1; c = par[c]) p.push(c); return p.reverse();
  }
  // open walls between rooms that do not join two path cells by a second route (every path edge stays a bridge)
  function addLoops(g, path, s, t, r, OFF, Rn) {
    const nxt = new Map(); for (let i = 0; i + 1 < path.length; i++) { nxt.set(path[i] + ',' + path[i + 1], 1); nxt.set(path[i + 1] + ',' + path[i], 1); }
    const onp = new Uint8Array(SIDE * SIDE); for (const c of path) onp[c] = 1;
    const comp = new Int32Array(SIDE * SIDE).fill(-1), has = [];
    for (let c0 = 0; c0 < SIDE * SIDE; c0++) {
      if (!g[c0] || comp[c0] >= 0) continue;
      const id = has.length; let hp = false; comp[c0] = id; const q = [c0];
      for (let h = 0; h < q.length; h++) {
        const c = q[h], y = Math.floor(c / SIDE), x = c % SIDE; hp = hp || onp[c] === 1;
        for (const [dy, dx] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const ny = y + dy, nx = x + dx, n = ny * SIDE + nx;
          if (ny < 0 || nx < 0 || ny >= SIDE || nx >= SIDE || !g[n] || comp[n] >= 0 || nxt.has(c + ',' + n)) continue;
          comp[n] = id; q.push(n);
        }
      }
      has.push(hp);
    }
    const uf = has.map((_, i) => i), find = x => { while (uf[x] !== x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
    const walls = [];
    for (let y = OFF; y < OFF + 2 * Rn - 1; y++) for (let x = OFF; x < OFF + 2 * Rn - 1; x++) if (!g[y * SIDE + x] && (y + x) % 2 === 1) walls.push([y, x]);
    for (let i = walls.length - 1; i > 0; i--) { const k = Math.floor(r() * (i + 1)); [walls[i], walls[k]] = [walls[k], walls[i]]; }
    let added = 0;
    for (const [y, x] of walls) {
      if (added >= 40) break;
      const [a, b] = (y - OFF) % 2 ? [(y - 1) * SIDE + x, (y + 1) * SIDE + x] : [y * SIDE + x - 1, y * SIDE + x + 1];
      const ca = find(comp[a]), cb = find(comp[b]);
      if (ca !== cb && has[ca] && has[cb]) continue;
      g[y * SIDE + x] = 1; comp[y * SIDE + x] = ca; added++;
      if (ca !== cb) { uf[cb] = ca; has[ca] = has[ca] || has[cb]; }
    }
    return added > 0;
  }

  // Maze energy: T (4 offsets x 2 x 2), b (2); kernel K[a][c][dr+1][dc+1] as cram_maze.CRAMMazeFreeEnergy.kernel
  const OFFS = [[0, 1], [1, -1], [1, 0], [1, 1]];
  function mazeKernel(T) {
    const K = new Float64Array(2 * 2 * 9);
    OFFS.forEach(([dr, dc], t) => { for (let a = 0; a < 2; a++) for (let c = 0; c < 2; c++) {
      K[(a * 2 + c) * 9 + (1 + dr) * 3 + 1 + dc] = T[t][a][c]; K[(a * 2 + c) * 9 + (1 - dr) * 3 + 1 - dc] = T[t][c][a]; } });
    return K;
  }
  // field g[a] of cell i (dE/ds_i[a]) with states st (0/1 per cell, walls 0, S and G 1)
  function mazeField(K, b, tok, st, i, out) {
    const y = Math.floor(i / SIDE), x = i % SIDE;
    out[0] = out[1] = 0;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      if (!dr && !dc) continue;
      const ny = y + dr, nx = x + dc; if (ny < 0 || nx < 0 || ny >= SIDE || nx >= SIDE) continue;
      const c = st[ny * SIDE + nx], d = (1 + dr) * 3 + 1 + dc;
      out[0] += K[(0 * 2 + c) * 9 + d]; out[1] += K[(1 * 2 + c) * 9 + d];
    }
    if (tok[i] === 1) { out[0] -= b[0]; out[1] -= b[1]; }
  }
  // focused Gibbs at T = 0 from every open cell on (maze_unique.gibbs): returns a stepper
  function MazeSolver(model, mz, seed) {
    this.K = mazeKernel(model.T); this.b = model.b; this.tok = mz.tok; this.r = rng(seed); this.moves = 0; this.done = false;
    this.st = new Uint8Array(SIDE * SIDE); for (let i = 0; i < SIDE * SIDE; i++) this.st[i] = mz.tok[i] === 0 ? 0 : 1;
  }
  MazeSolver.prototype.step = function (k) {
    const g = [0, 0];
    for (let n = 0; n < k; n++) {
      const bad = [];
      for (let i = 0; i < SIDE * SIDE; i++) { if (this.tok[i] !== 1) continue; mazeField(this.K, this.b, this.tok, this.st, i, g); if (g[this.st[i]] - Math.min(g[0], g[1]) > 0) bad.push(i); }
      if (!bad.length) { this.done = true; return; }
      const i = bad[Math.min(bad.length - 1, Math.floor(this.r() * bad.length))];
      mazeField(this.K, this.b, this.tok, this.st, i, g); this.st[i] = g[1] < g[0] ? 1 : 0; this.moves++;
    }
  };

  // Maze fit (experiments/maze_unique.py train, the paper's recipe): pseudolikelihood, SGD momentum 0.5, cosine lr 1,
  // 20 updates of 64 mazes, zero start. mazes: [{tok, tgt}]. batches: optional list of index arrays.
  function trainMaze(mazes, opt, batches) {
    opt = Object.assign({ lr: 1, momentum: 0.5, updates: 20, batch: 64, seed: 0 }, opt || {});
    const P = new Float64Array(18), buf = new Float64Array(18), r = rng(5000 + opt.seed);
    if (!batches) { batches = []; let order = []; while (batches.length < opt.updates) { if (order.length < opt.batch) { order = [...mazes.keys()]; for (let i = order.length - 1; i > 0; i--) { const k = Math.floor(r() * (i + 1)); [order[i], order[k]] = [order[k], order[i]]; } } batches.push(order.splice(0, opt.batch)); } }
    const losses = [];
    for (let k = 0; k < opt.updates; k++) {
      const T = [0, 1, 2, 3].map(t => [[P[t * 4], P[t * 4 + 1]], [P[t * 4 + 2], P[t * 4 + 3]]]), K = mazeKernel(T), b = [P[16], P[17]];
      const gr = new Float64Array(18); let nf = 0, loss = 0; const g = [0, 0], es = [];
      for (const q of batches[k]) { const { tok, tgt } = mazes[q]; for (let i = 0; i < SIDE * SIDE; i++) if (tok[i] === 1) nf++; }
      for (const q of batches[k]) {
        const { tok, tgt } = mazes[q], st = new Uint8Array(SIDE * SIDE); for (let i = 0; i < SIDE * SIDE; i++) st[i] = tok[i] === 0 ? 0 : (tok[i] === 1 ? tgt[i] : 1);
        for (let i = 0; i < SIDE * SIDE; i++) {
          if (tok[i] !== 1) continue;
          mazeField(K, b, tok, st, i, g);
          const mn = Math.min(g[0], g[1]), z = Math.exp(-(g[0] - mn)) + Math.exp(-(g[1] - mn)), yi = st[i];
          loss += g[yi] - mn + Math.log(z);
          const e = [0, 1].map(a => ((a === yi ? 1 : 0) - Math.exp(-(g[a] - mn)) / z) / nf);
          const y = Math.floor(i / SIDE), x = i % SIDE;
          OFFS.forEach(([dr, dc], t) => {
            const fy = y + dr, fx = x + dc, by = y - dr, bx = x - dc;
            if (fy >= 0 && fx >= 0 && fy < SIDE && fx < SIDE) { const c = st[fy * SIDE + fx]; for (let a = 0; a < 2; a++) gr[t * 4 + a * 2 + c] += e[a]; }
            if (by >= 0 && bx >= 0 && by < SIDE && bx < SIDE) { const c = st[by * SIDE + bx]; for (let a = 0; a < 2; a++) gr[t * 4 + c * 2 + a] += e[a]; }
          });
          gr[16] -= e[0]; gr[17] -= e[1];
        }
      }
      const lr = opt.lr * 0.5 * (1 + Math.cos(Math.PI * k / opt.updates));
      for (let t = 0; t < 18; t++) { buf[t] = opt.momentum * buf[t] + gr[t]; P[t] -= lr * buf[t]; }
      losses.push(loss / nf);
    }
    return { T: [0, 1, 2, 3].map(t => [[P[t * 4], P[t * 4 + 1]], [P[t * 4 + 2], P[t * 4 + 3]]]), b: [P[16], P[17]], losses };
  }

  const api = { N, V, SIDE, rng, buildSudoku, couplings, Solver, checkBoard, trainSudoku, genMaze, bfsPath, mazeKernel, MazeSolver, trainMaze };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CRAM = api;

  // ---------------------------------------------------------------- worker protocol
  if (typeof WorkerGlobalScope !== 'undefined' && root instanceof WorkerGlobalScope) {
    let model = null;
    root.onmessage = (ev) => {
      const d = ev.data;
      if (d.cmd === 'model') { model = buildSudoku(d.entries, d.B, d.tau, d.ebar, d.hbar); root.postMessage({ cmd: 'model', D: model.D }); }
      else if (d.cmd === 'solve') {
        const s = new Solver(model, Int8Array.from(d.clue), d.seed, { cap: d.cap }); const t0 = performance.now(); let last = 0;
        while (!s.done) { s.stepCheck(); const now = performance.now(); if (now - last > 60) { last = now; root.postMessage(Object.assign({ cmd: 'progress', ms: now - t0 }, s.snapshot())); } }
        root.postMessage(Object.assign({ cmd: 'done', ms: performance.now() - t0 }, s.snapshot()));
      } else if (d.cmd === 'train') {
        const t0 = performance.now();
        const out = trainSudoku(Int8Array.from(d.sol), Uint8Array.from(d.free), d.b, { seed: d.seed }, (k, loss) => root.postMessage({ cmd: 'tprogress', k, loss, ms: performance.now() - t0 }));
        const ms = performance.now() - t0; delete out.W;
        root.postMessage(Object.assign({ cmd: 'trained', ms }, out));
      } else if (d.cmd === 'mtrain') {
        const t0 = performance.now(), mz = [];
        for (let q = 0; q < d.n; q++) { mz.push(genMaze(q % 2 ? 'dfs' : 'kruskal', true, d.seed + q)); if (q % 50 === 49) root.postMessage({ cmd: 'mprogress', made: q + 1 }); }
        const t1 = performance.now(), out = trainMaze(mz, { seed: d.seed });
        root.postMessage(Object.assign({ cmd: 'mtrained', genMs: t1 - t0, ms: performance.now() - t1 }, out));
      }
    };
  }
})(typeof self !== 'undefined' ? self : this);
