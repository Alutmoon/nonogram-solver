// main.ts — nonogram solver v2 for make.fun nonogram-solver-01-run-20261202.
//
// Plain JavaScript in a .ts file (Node 22 type-stripping, erasable syntax
// only). Node built-ins only, no installs, no network, no wall clock.
//
// Algorithm, from first principles (v1 + loopy belief propagation):
//   1. Exact line solving. For one line (a row or a column) with a clue
//      (block lengths) and some cells already known, two dynamic programs
//      over the line decide, for every cell, whether it can be filled and
//      whether it can be empty in some placement of the blocks that agrees
//      with the known cells. A cell that cannot be filled is empty, a cell
//      that cannot be empty is filled. The forward table A[i][j] says the
//      first j blocks fit in the first i cells; the backward table B[i][j]
//      says blocks j.. fit in cells i... Both run in O(n * k).
//   2. Propagation. Lines are re-solved whenever a crossing cell changes,
//      until no line changes anything (fixpoint) or a line has no placement
//      at all (contradiction).
//   3. Belief propagation. Each line is also a factor over its cells. A
//      weighted log-space forward/backward DP over a line, fed with the
//      log-odds messages the crossing lines sent into each cell, computes
//      that line's marginal log-odds per cell; the message the line sends
//      back to a cell is its marginal minus the message that cell sent
//      in (the cavity). Messages are damped and swept in fixed row-major
//      order until they stop moving or a fixed sweep cap is hit. BP only
//      guides: every cell it suggests is still confirmed by exact line
//      solving and propagation, and a wrong suggestion is undone by
//      ordinary backtracking, so BP can never corrupt a valid grid.
//   4. Search. When propagation stalls with unknown cells left, BP runs
//      (warm-started from the parent node's messages, refreshed every
//      few depths) and the search branches on one cell: by default the
//      most biased unknown cell (decimation), most likely value first.
//      A failed branch is undone by backtracking exactly as in v1.
//   5. Probing. At shallow depths, every unknown cell is tried both
//      ways with propagation; a value that contradicts forces the other.
//      Probing is bounded by its own work cap per call, so it can never
//      eat the whole instance budget.
//   6. Budgets are counted in work units (one DP pass over one line),
//      never in wall-clock time, so two executions write identical bytes.
//      If a budget is exhausted on an instance, the entry falls back to a
//      best-effort completion of the propagated grid (still a valid-format
//      answer) instead of crashing or leaving the instance unanswered.

// === CORE BEGIN ===

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Tunables (the profile driver may override these through the returned
// CFG object; the shipped defaults are the calibrated values).
const CFG = {
  // Branch strategy: 'bp' (belief-propagation cell branching) or 'v1'
  // (v1 line-placement branching).
  branch: 'bp',
  // BP cell pick: 'decimate' (most biased cell) or 'failfirst' (cell
  // closest to 0.5).
  bpPick: 'decimate',
  // BP sweeps at a cold start (all messages zero) and at a warm start
  // (messages inherited from the parent node).
  bpSweepsCold: 12,
  bpSweepsWarm: 6,
  // Stop sweeping when no message moves by more than this (log-odds).
  bpEps: 0.02,
  // Damping: new message = (1 - bpDamp) * computed + bpDamp * old.
  bpDamp: 0.5,
  // Messages are clamped to +/- this (log-odds) so one line can never
  // claim certainty beyond 1 - 1e-13.
  bpClamp: 30,
  // Re-run BP only when depth is a multiple of this; shallower nodes
  // reuse the nearest ancestor's beliefs (they are guidance only).
  // Calibrated: 8 keeps the practice set at 9/10 in ~26 s; 4 is slower
  // (~42 s) for the same solves, 16 is barely faster but explodes the
  // node count on hard instances (stale beliefs -> more backtracking).
  bpRefresh: 8,
};

// log(exp(a) + exp(b)), stable; -Infinity is the log of zero. When one
// term dominates by more than e^30 the sum is the larger term.
function logaddexp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  if (a < b) {
    const t = a;
    a = b;
    b = t;
  }
  const d = a - b;
  if (d > 30) return a;
  return a + Math.log1p(Math.exp(-d));
}

// Counting cap: placement counts above this are treated as "this many".
const COUNT_CAP = 1000000;
// Enumerate (and branch on) a line's placements only while it has at most
// this many; above it, branch on a single cell instead.
const ENUM_CAP = 128;
// Recursion depth guard (each branch fixes at least one cell).
const MAX_DEPTH = 2000;
// Probing: tried at search depths 0..PROBE_DEPTH, at most PROBE_WORK
// work units per probing call.
const PROBE_DEPTH = 0;
const PROBE_WORK = 100000;

// Work budgets, in DP passes over one line (see header). A weighted BP
// line DP costs 4 units (it is several times an exact line solve).
// Calibrated by measurement on the practice set plus drawn extra sets;
// the whole set must stay far below the 60 s wall on 1 CPU. The
// per-instance budget is set so a 60-70 instance that BP decimation can
// solve (~250k units on practice i007) fits with headroom, while a
// hopeless instance still fails fast instead of burning the set's wall
// (a run past the wall earns nothing on any instance).
const WORK_PER_INSTANCE = 600000;
const WORK_TOTAL = 6000000;

let work = 0;
const BUDGET = { budget: true };
const PROBE_LIMIT = { probe: true };

class Solver {
  constructor(W, H, rows, cols) {
    this.W = W;
    this.H = H;
    this.rowClues = rows;
    this.colClues = cols;
    this.maxN = Math.max(W, H);
    let maxK = 0;
    for (const c of rows) if (c.length > maxK) maxK = c.length;
    for (const c of cols) if (c.length > maxK) maxK = c.length;
    this.stride = maxK + 1;
    const S = (this.maxN + 1) * this.stride;
    this.A = new Uint8Array(S);
    this.B = new Uint8Array(S);
    this.Cp = new Uint32Array(S);
    this.Cs = new Uint32Array(S);
    this.cells = new Int8Array(this.maxN);
    this.forced = new Int8Array(this.maxN);
    this.pf = new Uint8Array(this.maxN);
    this.ep = new Int32Array(this.maxN + 1);
    this.fp = new Int32Array(this.maxN + 1);
    this.ratio = new Float64Array(this.maxN);
    this.starts = new Int32Array(this.maxN);
    this.unkRow = new Int32Array(H);
    this.unkCol = new Int32Array(W);
    this.workLimit = WORK_TOTAL;
    this.probeLimit = 0;
    // Belief-propagation scratch and state. LF/LB are the weighted
    // log-space forward/backward tables for one line; prefLam holds the
    // prefix sums of a line's incoming log-odds; logP0/logP1 accumulate
    // the per-cell empty/filled log-weights; margOut receives the
    // marginal log-odds of one line. msgR/msgC are the row/column
    // factor-to-cell message log-odds for the whole grid (warm-started
    // down the search tree); belief is their sum per cell.
    const LS = (this.maxN + 1) * this.stride;
    this.LF = new Float64Array(LS);
    this.LB = new Float64Array(LS);
    this.prefLam = new Float64Array(this.maxN + 1);
    this.logP0 = new Float64Array(this.maxN);
    this.logP1 = new Float64Array(this.maxN);
    this.lamArr = new Float64Array(this.maxN);
    this.margOut = new Float64Array(this.maxN);
    this.msgR = new Float64Array(W * H);
    this.msgC = new Float64Array(W * H);
    this.belief = new Float64Array(W * H);
    this.bpCold = true;
    this.stats = { nodes: 0, bpRuns: 0, bpSweeps: 0, bpCells: 0 };
  }

  prefixSums(cells) {
    const n = cells.length;
    const ep = this.ep;
    const fp = this.fp;
    ep[0] = 0;
    fp[0] = 0;
    for (let i = 0; i < n; i++) {
      ep[i + 1] = ep[i] + (cells[i] === EMPTY ? 1 : 0);
      fp[i + 1] = fp[i] + (cells[i] === FILLED ? 1 : 0);
    }
  }

  tick() {
    work++;
    if (work > this.workLimit || work > WORK_TOTAL) throw BUDGET;
    if (this.probeLimit && work > this.probeLimit) throw PROBE_LIMIT;
  }

  // Exact line solve. cells: Int8Array (UNKNOWN/FILLED/EMPTY), clue: number[].
  // Returns -1 on contradiction, else the number of cells newly forced
  // (written into this.forced: FILLED/EMPTY for forced cells, UNKNOWN else).
  analyze(cells, clue) {
    this.tick();
    const n = cells.length;
    const k = clue.length;
    const S = this.stride;
    const A = this.A;
    const B = this.B;
    const forced = this.forced;
    const pf = this.pf;
    this.prefixSums(cells);
    const ep = this.ep;
    // A[i][j]: the first j blocks fit in the first i cells.
    A[0] = 1;
    for (let i = 1; i <= n; i++) A[i * S] = cells[i - 1] !== FILLED && A[(i - 1) * S] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      A[j] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (cells[i - 1] !== FILLED && A[(i - 1) * S + j]) v = 1;
        else if (i >= b && ep[i] - ep[i - b] === 0) {
          if (i - b === 0) {
            if (j === 1) v = 1;
          } else if (cells[i - b - 1] !== FILLED && A[(i - b - 1) * S + (j - 1)]) v = 1;
        }
        A[i * S + j] = v;
      }
    }
    if (!A[n * S + k]) return -1;
    // B[i][j]: blocks j..k-1 fit in cells [i..n).
    B[n * S + k] = 1;
    for (let i = n - 1; i >= 0; i--) B[i * S + k] = cells[i] !== FILLED && B[(i + 1) * S + k] ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      B[n * S + j] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (cells[i] !== FILLED && B[(i + 1) * S + j]) v = 1;
        else if (i + b <= n && ep[i + b] - ep[i] === 0) {
          if (i + b === n) {
            if (j + 1 === k) v = 1;
          } else if (cells[i + b] !== FILLED && B[(i + b + 1) * S + (j + 1)]) v = 1;
        }
        B[i * S + j] = v;
      }
    }
    // Possibly-filled: union of every feasible block placement.
    pf.fill(0);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        if (ep[s + b] - ep[s] !== 0) continue;
        const pre = s === 0 ? j === 0 : cells[s - 1] !== FILLED && A[(s - 1) * S + j];
        if (!pre) continue;
        const suf =
          s + b === n ? j + 1 === k : cells[s + b] !== FILLED && B[(s + b + 1) * S + (j + 1)];
        if (!suf) continue;
        for (let p = s; p < s + b; p++) pf[p] = 1;
      }
    }
    let changed = 0;
    for (let p = 0; p < n; p++) {
      if (cells[p] !== UNKNOWN) {
        forced[p] = UNKNOWN;
        continue;
      }
      let pe = 0;
      for (let j = 0; j <= k; j++) {
        if (A[p * S + j] && B[(p + 1) * S + j]) {
          pe = 1;
          break;
        }
      }
      if (!pf[p]) {
        forced[p] = EMPTY;
        changed++;
      } else if (!pe) {
        forced[p] = FILLED;
        changed++;
      } else {
        forced[p] = UNKNOWN;
      }
    }
    return changed;
  }

  // Number of placements of clue in cells consistent with the known cells,
  // capped at COUNT_CAP. 0 means contradiction.
  countPlacements(cells, clue) {
    this.tick();
    const n = cells.length;
    const k = clue.length;
    const S = this.stride;
    const Cp = this.Cp;
    this.prefixSums(cells);
    const ep = this.ep;
    Cp[0] = 1;
    for (let i = 1; i <= n; i++) Cp[i * S] = cells[i - 1] !== FILLED ? Cp[(i - 1) * S] : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      Cp[j] = 0;
      for (let i = 1; i <= n; i++) {
        let v = cells[i - 1] !== FILLED ? Cp[(i - 1) * S + j] : 0;
        if (i >= b && ep[i] - ep[i - b] === 0) {
          let add = 0;
          if (i - b === 0) {
            if (j === 1) add = 1;
          } else if (cells[i - b - 1] !== FILLED) add = Cp[(i - b - 1) * S + (j - 1)];
          v += add;
          if (v > COUNT_CAP) v = COUNT_CAP;
        }
        Cp[i * S + j] = v;
      }
    }
    return Cp[n * S + k];
  }

  // Forward and backward counting tables; returns the total placement
  // count (capped). Fills this.ratio[p] for every cell p: the share of
  // placements in which p is filled (0/1 when p is already known).
  countTables(cells, clue) {
    this.tick();
    const n = cells.length;
    const k = clue.length;
    const S = this.stride;
    const Cp = this.Cp;
    const Cs = this.Cs;
    const ratio = this.ratio;
    this.prefixSums(cells);
    const ep = this.ep;
    Cp[0] = 1;
    for (let i = 1; i <= n; i++) Cp[i * S] = cells[i - 1] !== FILLED ? Cp[(i - 1) * S] : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      Cp[j] = 0;
      for (let i = 1; i <= n; i++) {
        let v = cells[i - 1] !== FILLED ? Cp[(i - 1) * S + j] : 0;
        if (i >= b && ep[i] - ep[i - b] === 0) {
          let add = 0;
          if (i - b === 0) {
            if (j === 1) add = 1;
          } else if (cells[i - b - 1] !== FILLED) add = Cp[(i - b - 1) * S + (j - 1)];
          v += add;
          if (v > COUNT_CAP) v = COUNT_CAP;
        }
        Cp[i * S + j] = v;
      }
    }
    Cs[n * S + k] = 1;
    for (let i = n - 1; i >= 0; i--) Cs[i * S + k] = cells[i] !== FILLED ? Cs[(i + 1) * S + k] : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      Cs[n * S + j] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = cells[i] !== FILLED ? Cs[(i + 1) * S + j] : 0;
        if (i + b <= n && ep[i + b] - ep[i] === 0) {
          let add = 0;
          if (i + b === n) {
            if (j + 1 === k) add = 1;
          } else if (cells[i + b] !== FILLED) add = Cs[(i + b + 1) * S + (j + 1)];
          v += add;
          if (v > COUNT_CAP) v = COUNT_CAP;
        }
        Cs[i * S + j] = v;
      }
    }
    const total = Cp[n * S + k];
    const filled = new Float64Array(n);
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        if (ep[s + b] - ep[s] !== 0) continue;
        const pre = s === 0 ? (j === 0 ? 1 : 0) : cells[s - 1] !== FILLED ? Cp[(s - 1) * S + j] : 0;
        if (!pre) continue;
        const suf =
          s + b === n
            ? j + 1 === k
              ? 1
              : 0
            : cells[s + b] !== FILLED
              ? Cs[(s + b + 1) * S + (j + 1)]
              : 0;
        if (!suf) continue;
        const w = Math.min(pre * suf, COUNT_CAP);
        for (let p = s; p < s + b; p++) filled[p] += w;
      }
    }
    for (let p = 0; p < n; p++) ratio[p] = total > 0 ? filled[p] / total : 0;
    return total;
  }

  // All placements of clue consistent with cells, each a full line
  // (FILLED/EMPTY per cell), at most cap of them. Assumes at least one
  // placement exists; runs analyze() first to refresh the A/B tables.
  enumerate(cells, clue, cap) {
    this.analyze(cells, clue);
    const n = cells.length;
    const k = clue.length;
    const S = this.stride;
    const B = this.B;
    const ep = this.ep;
    const fp = this.fp;
    const out = [];
    const starts = this.starts;
    const gen = (j, prevEnd) => {
      if (out.length >= cap) return;
      if (j === k) {
        if (fp[n] - fp[prevEnd] !== 0) return;
        const line = new Int8Array(n).fill(EMPTY);
        for (let t = 0; t < k; t++) {
          const s = starts[t];
          const b = clue[t];
          for (let p = s; p < s + b; p++) line[p] = FILLED;
        }
        out.push(line);
        return;
      }
      const b = clue[j];
      const sMin = j === 0 ? 0 : prevEnd + 1;
      for (let s = sMin; s + b <= n; s++) {
        if (ep[s + b] - ep[s] !== 0) continue;
        if (fp[s] - fp[prevEnd] !== 0) continue;
        if (s + b === n) {
          if (j + 1 !== k) continue;
        } else if (cells[s + b] === FILLED || !B[(s + b + 1) * S + (j + 1)]) continue;
        starts[j] = s;
        gen(j + 1, s + b);
        if (out.length >= cap) return;
      }
    };
    gen(0, 0);
    return out;
  }

  extractLine(grid, isRow, li, cells) {
    const W = this.W;
    if (isRow) {
      const base = li * W;
      for (let p = 0; p < W; p++) cells[p] = grid[base + p];
      return W;
    }
    for (let p = 0; p < this.H; p++) cells[p] = grid[p * W + li];
    return this.H;
  }

  // Propagate to a fixpoint. Mutates grid. Returns 'solved', 'stuck' or
  // 'contradiction'. Throws BUDGET when the work budget is exhausted.
  // dirty: line ids to start from (rows 0..H-1, columns H..H+W-1); null
  // starts from every line. A child search node only needs the lines
  // crossing the branched cells, because the parent already reached a
  // fixpoint and only those cells changed. Also fills unkRow/unkCol with
  // the unknown-cell count of every line, for branch selection.
  propagate(grid, dirty) {
    const W = this.W;
    const H = this.H;
    const queue = [];
    const inQ = new Uint8Array(H + W);
    const add = (id) => {
      if (!inQ[id]) {
        queue.push(id);
        inQ[id] = 1;
      }
    };
    if (dirty) {
      for (const id of dirty) add(id);
    } else {
      for (let y = 0; y < H; y++) add(y);
      for (let x = 0; x < W; x++) add(H + x);
    }
    let head = 0;
    const cells = this.cells;
    while (head < queue.length) {
      const id = queue[head++];
      inQ[id] = 0;
      const isRow = id < H;
      const li = isRow ? id : id - H;
      const clue = isRow ? this.rowClues[li] : this.colClues[li];
      const n = this.extractLine(grid, isRow, li, cells);
      let unk = false;
      for (let p = 0; p < n; p++) {
        if (cells[p] === UNKNOWN) {
          unk = true;
          break;
        }
      }
      if (!unk) continue;
      const forced = this.analyze(cells.subarray(0, n), clue);
      if (forced < 0) return 'contradiction';
      if (forced === 0) continue;
      const f = this.forced;
      for (let p = 0; p < n; p++) {
        if (f[p] === UNKNOWN || cells[p] !== UNKNOWN) continue;
        if (isRow) grid[li * W + p] = f[p];
        else grid[p * W + li] = f[p];
        const cid = isRow ? H + p : p;
        if (!inQ[cid]) {
          queue.push(cid);
          inQ[cid] = 1;
        }
      }
    }
    let anyUnk = false;
    for (let y = 0; y < H; y++) {
      let u = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) u++;
      this.unkRow[y] = u;
      if (u) anyUnk = true;
    }
    for (let x = 0; x < W; x++) {
      let u = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
      this.unkCol[x] = u;
      if (u) anyUnk = true;
    }
    return anyUnk ? 'stuck' : 'solved';
  }

  // Probing: try every unknown cell both ways with propagation; a value
  // that contradicts forces the other value. Repeats rounds until a full
  // round forces nothing. Mutates grid (forced cells are written into it
  // and propagated in place, so the grid stays at a fixpoint between
  // probes). Returns 'ok' or 'contradiction'. Bounded by PROBE_WORK work
  // units: hitting the cap stops probing with whatever was forced so far
  // (the caller re-propagates). Never forces a wrong value: a detected
  // contradiction is genuine, and an incomplete propagation can only
  // miss a forcing, never invent one.
  probe(grid) {
    const W = this.W;
    const H = this.H;
    this.probeLimit = work + PROBE_WORK;
    try {
      for (;;) {
        let forcedAny = false;
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const at = y * W + x;
            if (grid[at] !== UNKNOWN) continue;
            const gF = grid.slice();
            gF[at] = FILLED;
            let sF;
            try {
              sF = this.propagate(gF, [y, H + x]);
            } catch (e) {
              if (e === PROBE_LIMIT) return 'ok';
              throw e;
            }
            if (sF === 'contradiction') {
              grid[at] = EMPTY;
              forcedAny = true;
              try {
                if (this.propagate(grid, [y, H + x]) === 'contradiction') return 'contradiction';
              } catch (e) {
                if (e === PROBE_LIMIT) return 'ok';
                throw e;
              }
              continue;
            }
            const gE = grid.slice();
            gE[at] = EMPTY;
            let sE;
            try {
              sE = this.propagate(gE, [y, H + x]);
            } catch (e) {
              if (e === PROBE_LIMIT) return 'ok';
              throw e;
            }
            if (sE === 'contradiction') {
              grid[at] = FILLED;
              forcedAny = true;
              try {
                if (this.propagate(grid, [y, H + x]) === 'contradiction') return 'contradiction';
              } catch (e) {
                if (e === PROBE_LIMIT) return 'ok';
                throw e;
              }
            }
          }
        }
        if (!forcedAny) return 'ok';
      }
    } finally {
      this.probeLimit = 0;
    }
  }

  // Weighted line marginals (the BP factor computation). cells: Int8Array
  // (UNKNOWN/FILLED/EMPTY), clue: number[], lam: per-cell log-odds the
  // crossing lines sent in (0 for known cells; known cells are hard
  // constraints, as in analyze). Fills this.margOut[p] with the line's
  // marginal log-odds log(P(filled)/P(empty)) for every cell p, where the
  // weight of a placement is the product over its cells of exp(lam) for
  // filled cells and 1 for empty cells. Returns the log of the total
  // weight, or -Infinity when no placement fits the known cells.
  // Log-space forward/backward DP, same recurrences as analyze/countTables
  // with the block weights folded in through the prefix sums of lam.
  weightedMarginals(cells, clue, lam) {
    this.tick();
    this.tick();
    this.tick();
    this.tick();
    const n = cells.length;
    const k = clue.length;
    const S = this.stride;
    const LF = this.LF;
    const LB = this.LB;
    const pref = this.prefLam;
    const logP0 = this.logP0;
    const logP1 = this.logP1;
    const out = this.margOut;
    this.prefixSums(cells);
    const ep = this.ep;
    pref[0] = 0;
    for (let p = 0; p < n; p++) pref[p + 1] = pref[p] + (cells[p] === UNKNOWN ? lam[p] : 0);
    const NEG = -Infinity;
    for (let i = 0; i <= n; i++) {
      for (let j = 0; j <= k; j++) {
        LF[i * S + j] = NEG;
        LB[i * S + j] = NEG;
      }
    }
    // Forward: LF[i][j] = log weight of placing the first j blocks in
    // the first i cells (cells past the last block empty).
    LF[0] = 0;
    for (let i = 1; i <= n; i++) LF[i * S] = cells[i - 1] !== FILLED ? LF[(i - 1) * S] : NEG;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1];
      for (let i = 1; i <= n; i++) {
        let v = cells[i - 1] !== FILLED ? LF[(i - 1) * S + j] : NEG;
        if (i >= b && ep[i] - ep[i - b] === 0) {
          let pre;
          if (i - b === 0) pre = j === 1 ? 0 : NEG;
          else pre = cells[i - b - 1] !== FILLED ? LF[(i - b - 1) * S + (j - 1)] : NEG;
          if (pre !== NEG) v = logaddexp(v, pre + (pref[i] - pref[i - b]));
        }
        LF[i * S + j] = v;
      }
    }
    const total = LF[n * S + k];
    if (total === NEG) return NEG;
    // Backward: LB[i][j] = log weight of placing blocks j.. in cells i...
    LB[n * S + k] = 0;
    for (let i = n - 1; i >= 0; i--) LB[i * S + k] = cells[i] !== FILLED ? LB[(i + 1) * S + k] : NEG;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j];
      for (let i = n - 1; i >= 0; i--) {
        let v = cells[i] !== FILLED ? LB[(i + 1) * S + j] : NEG;
        if (i + b <= n && ep[i + b] - ep[i] === 0) {
          let suf;
          if (i + b === n) suf = j + 1 === k ? 0 : NEG;
          else suf = cells[i + b] !== FILLED ? LB[(i + b + 1) * S + (j + 1)] : NEG;
          if (suf !== NEG) v = logaddexp(v, suf + (pref[i + b] - pref[i]));
        }
        LB[i * S + j] = v;
      }
    }
    // Marginals. Empty: prefix before p plus suffix after p. Filled:
    // every block placement covering p, fanned out over its cells.
    for (let p = 0; p < n; p++) {
      logP0[p] = NEG;
      logP1[p] = NEG;
      for (let j = 0; j <= k; j++) {
        const a = LF[p * S + j];
        const b2 = LB[(p + 1) * S + j];
        if (a !== NEG && b2 !== NEG) logP0[p] = logaddexp(logP0[p], a + b2);
      }
    }
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = 0; s + b <= n; s++) {
        if (ep[s + b] - ep[s] !== 0) continue;
        if (s === 0) {
          if (j !== 0) continue;
        } else if (cells[s - 1] === FILLED) continue;
        if (s + b === n) {
          if (j + 1 !== k) continue;
        } else if (cells[s + b] === FILLED) continue;
        const pre = s === 0 ? 0 : LF[(s - 1) * S + j];
        if (pre === NEG) continue;
        const suf = s + b === n ? 0 : LB[(s + b + 1) * S + (j + 1)];
        if (suf === NEG) continue;
        const term = pre + (pref[s + b] - pref[s]) + suf;
        for (let p = s; p < s + b; p++) logP1[p] = logaddexp(logP1[p], term);
      }
    }
    for (let p = 0; p < n; p++) {
      if (cells[p] === FILLED) out[p] = Infinity;
      else if (cells[p] === EMPTY) out[p] = -Infinity;
      else out[p] = logP1[p] - logP0[p];
    }
    return total;
  }

  // One belief-propagation run over the grid at its current (propagated)
  // state. Sweeps rows then columns in fixed order; each line's outgoing
  // messages are its marginal log-odds minus the incoming log-odds from
  // the crossing lines (the cavity), damped and clamped. Warm-started
  // from this.msgR/msgC (the parent node's messages) unless this.bpCold.
  // Fills this.belief with the summed log-odds per unknown cell.
  runBP(grid) {
    const W = this.W;
    const H = this.H;
    const cells = this.cells;
    const lam = this.lamArr;
    const msgR = this.msgR;
    const msgC = this.msgC;
    const belief = this.belief;
    const clamp = CFG.bpClamp;
    const damp = CFG.bpDamp;
    const maxSweeps = this.bpCold ? CFG.bpSweepsCold : CFG.bpSweepsWarm;
    let sweeps = 0;
    for (let sw = 0; sw < maxSweeps; sw++) {
      sweeps++;
      let maxDelta = 0;
      for (let y = 0; y < H; y++) {
        const n = this.extractLine(grid, true, y, cells);
        let unk = false;
        for (let p = 0; p < n; p++) {
          if (cells[p] === UNKNOWN) {
            unk = true;
            break;
          }
        }
        if (!unk) continue;
        const base = y * W;
        for (let p = 0; p < n; p++) lam[p] = cells[p] === UNKNOWN ? msgC[base + p] : 0;
        if (this.weightedMarginals(cells.subarray(0, n), this.rowClues[y], lam) === -Infinity) continue;
        const m = this.margOut;
        for (let p = 0; p < n; p++) {
          if (cells[p] !== UNKNOWN) continue;
          let nm = m[p] - lam[p];
          if (nm > clamp) nm = clamp;
          else if (nm < -clamp) nm = -clamp;
          const old = msgR[base + p];
          const upd = old + (1 - damp) * (nm - old);
          const d = upd > old ? upd - old : old - upd;
          if (d > maxDelta) maxDelta = d;
          msgR[base + p] = upd;
        }
      }
      for (let x = 0; x < W; x++) {
        const n = this.extractLine(grid, false, x, cells);
        let unk = false;
        for (let p = 0; p < n; p++) {
          if (cells[p] === UNKNOWN) {
            unk = true;
            break;
          }
        }
        if (!unk) continue;
        for (let p = 0; p < n; p++) lam[p] = cells[p] === UNKNOWN ? msgR[p * W + x] : 0;
        if (this.weightedMarginals(cells.subarray(0, n), this.colClues[x], lam) === -Infinity) continue;
        const m = this.margOut;
        for (let p = 0; p < n; p++) {
          if (cells[p] !== UNKNOWN) continue;
          let nm = m[p] - lam[p];
          if (nm > clamp) nm = clamp;
          else if (nm < -clamp) nm = -clamp;
          const at = p * W + x;
          const old = msgC[at];
          const upd = old + (1 - damp) * (nm - old);
          const d = upd > old ? upd - old : old - upd;
          if (d > maxDelta) maxDelta = d;
          msgC[at] = upd;
        }
      }
      if (maxDelta < CFG.bpEps) break;
    }
    for (let i = 0; i < W * H; i++) belief[i] = grid[i] === UNKNOWN ? msgR[i] + msgC[i] : 0;
    this.bpCold = false;
    this.stats.bpRuns++;
    this.stats.bpSweeps += sweeps;
  }

  // Full verification of a grid against every clue (no DP, just block
  // lengths). Needed because propagate skips lines with no unknown cells
  // without re-checking them: a branch that fills a line's last unknown
  // cell with a clue-breaking value would otherwise be returned as
  // solved. Called only when propagate claims 'solved'.
  verifyGrid(grid) {
    const W = this.W;
    const H = this.H;
    for (let y = 0; y < H; y++) {
      const clue = this.rowClues[y];
      let bi = 0;
      let run = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === FILLED) run++;
        else if (run > 0) {
          if (bi >= clue.length || clue[bi] !== run) return false;
          bi++;
          run = 0;
        }
      }
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
      }
      if (bi !== clue.length) return false;
    }
    for (let x = 0; x < W; x++) {
      const clue = this.colClues[x];
      let bi = 0;
      let run = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === FILLED) run++;
        else if (run > 0) {
          if (bi >= clue.length || clue[bi] !== run) return false;
          bi++;
          run = 0;
        }
      }
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
      }
      if (bi !== clue.length) return false;
    }
    return true;
  }

  // Depth-first search. Returns a solved grid, or null when no placement
  // of the remaining unknowns satisfies the clues. Throws BUDGET.
  // dirty: the lines propagate should start from (null = every line).
  search(grid, depth, dirty) {
    this.stats.nodes++;
    let st = this.propagate(grid, dirty);
    if (st === 'contradiction') return null;
    if (st === 'solved') return this.verifyGrid(grid) ? grid : null;
    if (depth >= MAX_DEPTH) throw BUDGET;
    if (depth <= PROBE_DEPTH) {
      if (this.probe(grid) === 'contradiction') return null;
      st = this.propagate(grid, null);
      if (st === 'contradiction') return null;
      if (st === 'solved') return this.verifyGrid(grid) ? grid : null;
    }
    const W = this.W;
    const H = this.H;
    if (CFG.branch === 'bp') {
      // BP-guided single-cell branch. Messages are saved on entry and
      // restored on exit, so a child warm-starts from this node's
      // messages and a sibling is never polluted by a failed child.
      const saveR = this.msgR.slice();
      const saveC = this.msgC.slice();
      try {
        if (depth % CFG.bpRefresh === 0) this.runBP(grid);
        const belief = this.belief;
        let pick = -1;
        let pickScore = CFG.bpPick === 'decimate' ? -Infinity : Infinity;
        let pickBelief = 0;
        for (let at = 0; at < W * H; at++) {
          if (grid[at] !== UNKNOWN) continue;
          const b = belief[at];
          const s = b < 0 ? -b : b;
          if (CFG.bpPick === 'decimate') {
            if (s > pickScore) {
              pickScore = s;
              pick = at;
              pickBelief = b;
            }
          } else if (s < pickScore) {
            pickScore = s;
            pick = at;
            pickBelief = b;
          }
        }
        if (pick < 0) return null;
        this.stats.bpCells++;
        const y = (pick / W) | 0;
        const x = pick - y * W;
        const order = pickBelief >= 0 ? [FILLED, EMPTY] : [EMPTY, FILLED];
        const childDirty = [y, H + x];
        for (const v of order) {
          const g2 = grid.slice();
          g2[pick] = v;
          const r = this.search(g2, depth + 1, childDirty);
          if (r) return r;
        }
        return null;
      } finally {
        this.msgR.set(saveR);
        this.msgC.set(saveC);
      }
    }
    const cells = this.cells;
    // Shortlist the undecided lines with the fewest unknown cells, then
    // count placements only for those and branch on the smallest count.
    const cand = [];
    for (let y = 0; y < H; y++) {
      const u = this.unkRow[y];
      if (u > 0) cand.push({ isRow: true, idx: y, unk: u });
    }
    for (let x = 0; x < W; x++) {
      const u = this.unkCol[x];
      if (u > 0) cand.push({ isRow: false, idx: x, unk: u });
    }
    cand.sort((a, b) => a.unk - b.unk);
    let bestCount = Infinity;
    let best = null;
    const short = cand.slice(0, 8);
    for (const c of short) {
      const n = this.extractLine(grid, c.isRow, c.idx, cells);
      const cnt = this.countPlacements(
        cells.subarray(0, n),
        c.isRow ? this.rowClues[c.idx] : this.colClues[c.idx]
      );
      if (cnt === 0) return null;
      if (cnt < bestCount) {
        bestCount = cnt;
        best = c;
        if (cnt === 2) break;
      }
    }
    if (!best) return null;
    const clue = best.isRow ? this.rowClues[best.idx] : this.colClues[best.idx];
    const n = this.extractLine(grid, best.isRow, best.idx, cells);
    const lineCells = Int8Array.from(cells.subarray(0, n));
    if (bestCount <= ENUM_CAP) {
      const placements = this.enumerate(lineCells, clue, bestCount);
      if (placements.length === bestCount) {
        // Order placements by likelihood under the line's fill ratios:
        // a placement's log-likelihood under the per-cell marginals.
        this.countTables(lineCells, clue);
        const ratio = this.ratio;
        const lr = new Float64Array(n);
        for (let p = 0; p < n; p++) {
          const r = ratio[p] < 0.01 ? 0.01 : ratio[p] > 0.99 ? 0.99 : ratio[p];
          lr[p] = Math.log(r / (1 - r));
        }
        const scored = placements.map((pl, i) => {
          let s = 0;
          for (let p = 0; p < n; p++) s += pl[p] === FILLED ? lr[p] : -lr[p];
          return { pl, i, s };
        });
        scored.sort((a, b) => b.s - a.s || a.i - b.i);
        // The child only needs the lines crossing the branched line.
        const childDirty = [];
        if (best.isRow) {
          for (let x = 0; x < W; x++) childDirty.push(H + x);
        } else {
          for (let y = 0; y < H; y++) childDirty.push(y);
        }
        for (const { pl } of scored) {
          const g2 = grid.slice();
          if (best.isRow) {
            const base = best.idx * W;
            for (let p = 0; p < n; p++) g2[base + p] = pl[p];
          } else {
            for (let p = 0; p < n; p++) g2[p * W + best.idx] = pl[p];
          }
          const r = this.search(g2, depth + 1, childDirty);
          if (r) return r;
        }
        return null;
      }
      // Enumeration disagreed with the count; fall through to cell branching.
    }
    // Branch on one cell: the unknown cell whose fill ratio is closest
    // to one half, most likely value first.
    this.countTables(lineCells, clue);
    const ratio = this.ratio;
    let pick = -1;
    let pickScore = Infinity;
    let pickRatio = 0.5;
    for (let p = 0; p < n; p++) {
      if (lineCells[p] !== UNKNOWN) continue;
      const d = Math.abs(ratio[p] - 0.5);
      if (d < pickScore) {
        pickScore = d;
        pick = p;
        pickRatio = ratio[p];
      }
    }
    if (pick < 0) return null;
    const order = pickRatio >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    const childDirty = best.isRow ? [best.idx, H + pick] : [pick, H + best.idx];
    for (const v of order) {
      const g2 = grid.slice();
      if (best.isRow) g2[best.idx * W + pick] = v;
      else g2[pick * W + best.idx] = v;
      const r = this.search(g2, depth + 1, childDirty);
      if (r) return r;
    }
    return null;
  }

  // Best-effort completion of a propagated grid: fill each unknown cell
  // by its row's fill ratio. Only used when the search budget runs out.
  greedyComplete(grid) {
    const W = this.W;
    const H = this.H;
    const cells = this.cells;
    for (let y = 0; y < H; y++) {
      const n = this.extractLine(grid, true, y, cells);
      let unk = false;
      for (let p = 0; p < n; p++) {
        if (cells[p] === UNKNOWN) {
          unk = true;
          break;
        }
      }
      if (!unk) continue;
      const lineCells = Int8Array.from(cells.subarray(0, n));
      if (this.analyze(lineCells, this.rowClues[y]) < 0) continue;
      const f = this.forced;
      for (let p = 0; p < n; p++) {
        if (f[p] !== UNKNOWN && lineCells[p] === UNKNOWN) grid[y * W + p] = f[p];
      }
      const line2 = Int8Array.from(grid.subarray(y * W, y * W + n));
      try {
        this.countTables(line2, this.rowClues[y]);
      } catch (e) {
        if (e !== BUDGET) throw e;
        break;
      }
      const ratio = this.ratio;
      for (let p = 0; p < n; p++) {
        if (grid[y * W + p] === UNKNOWN) grid[y * W + p] = ratio[p] > 0.5 ? FILLED : EMPTY;
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    return grid;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    this.workLimit = work + WORK_PER_INSTANCE;
    this.stats.workStart = work;
    try {
      const r = this.search(grid, 0, null);
      if (r) {
        this.stats.solvedBySearch = true;
        this.stats.workEnd = work;
        return r;
      }
    } catch (e) {
      if (e !== BUDGET) throw e;
    }
    this.stats.solvedBySearch = false;
    try {
      return this.greedyComplete(grid);
    } catch (e) {
      if (e !== BUDGET) throw e;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
      return grid;
    } finally {
      this.stats.workEnd = work;
    }
  }
}

// === CORE END ===

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rows, cols };
}

function main() {
  const ids = readdirSync(IN_DIR)
    .sort()
    .filter((d) => /^i\d{3}$/.test(d));
  for (const id of ids) {
    try {
      const p = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
      const solver = new Solver(p.W, p.H, p.rows, p.cols);
      const grid = solver.solve();
      const out = [];
      for (let y = 0; y < p.H; y++) {
        let s = '';
        for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === FILLED ? '#' : '.';
        out.push(s);
      }
      mkdirSync(join(OUT_DIR, id), { recursive: true });
      writeFileSync(join(OUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
    } catch {
      // Never let one instance stop the set; an unwritten instance simply
      // scores 0, and the remaining instances are still answered.
    }
  }
}

main();
