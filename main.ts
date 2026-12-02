// Nonogram solver: exact line solving by prefix/suffix DP, constraint
// propagation over rows and columns, and deterministic backtracking search
// over whole-line placements (with a single-cell fallback). The search is
// bounded by fixed work budgets, never by the clock, so two executions
// produce byte-identical output. Node 22, standard library only.
//
// Usage in the grader: node /bot/main.ts reads /input/<id>/puzzle.txt and
// writes /output/<id>/solution.txt. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
// (the names the local grader sets) override the paths for local testing
// only; they change no behaviour.

import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR =
  process.env.MAKEFUN_INPUT_DIR ?? process.env.INPUT_DIR ?? '/input';
const OUTPUT_DIR =
  process.env.MAKEFUN_OUTPUT_DIR ?? process.env.OUTPUT_DIR ?? '/output';
const DEBUG = process.env.DEBUG === '1';

// Work budgets (deterministic counters, not time). One unit is roughly one
// line solve or one placement-enumeration step. Sized so the whole set
// stays well inside the 60 s wall budget on the grader's 1 CPU: the
// practice puzzles that solve need under 12,000 work each, while the ones
// that do not need over 2,000,000, so a lower cap costs no solves and
// buys wall-time headroom for a harder final draw.
const WORK_PER_PUZZLE = 100000;
const WORK_GLOBAL = 600000;

let globalWork = 0;

type Puzzle = { id: string; w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  let idx = 0;
  while (idx < lines.length && lines[idx].trim() === '') idx++;
  const parts = lines[idx++].trim().split(/\s+/);
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const readClue = (): number[] => {
    const line = (lines[idx++] ?? '').trim();
    if (line === '' || line === '0') return [];
    return line.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < h; r++) rows.push(readClue());
  const cols: number[][] = [];
  for (let c = 0; c < w; c++) cols.push(readClue());
  return { id, w, h, rows, cols };
}

// Exact line solver. known: 0 unknown, 1 filled, 2 empty.
// Returns deductions per cell (0 none, 1 filled, 2 empty), or null on
// contradiction. Uses prefix/suffix feasibility DP, O(n*k). The DP tables
// live in module-level flat buffers reused across calls (single-threaded,
// no reentrancy) so the hot path allocates almost nothing.
let slPref = new Uint8Array(0);
let slSuff = new Uint8Array(0);
let slBadFill = new Int32Array(0);
let slBadEmpty = new Int32Array(0);
let slDiff = new Int32Array(0);

function solveLine(known: Int8Array, clues: number[]): Int8Array | null {
  const n = known.length;
  const k = clues.length;
  const stride = k + 1;
  const size = (n + 1) * stride;
  if (slPref.length < size) {
    slPref = new Uint8Array(size * 2);
    slSuff = new Uint8Array(size * 2);
  }
  if (slBadFill.length < n + 1) {
    slBadFill = new Int32Array((n + 1) * 2);
    slBadEmpty = new Int32Array((n + 1) * 2);
    slDiff = new Int32Array((n + 1) * 2);
  }
  const pref = slPref;
  const suff = slSuff;
  const badFill = slBadFill;
  const badEmpty = slBadEmpty;
  const diff = slDiff;
  pref.fill(0, 0, size);
  suff.fill(0, 0, size);
  diff.fill(0, 0, n + 1);
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (known[i] === 2 ? 1 : 0);
    badEmpty[i + 1] = badEmpty[i] + (known[i] === 1 ? 1 : 0);
  }
  const canFill = (a: number, b: number): boolean => badFill[b] - badFill[a] === 0;

  // pref[i][j]: first j blocks fit in cells [0, i); flat index i*stride+j.
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * stride] = pref[(i - 1) * stride] && known[i - 1] !== 1 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clues[j - 1];
    for (let i = 0; i <= n; i++) {
      let ok = 0;
      if (i > 0 && pref[(i - 1) * stride + j] && known[i - 1] !== 1) ok = 1;
      if (i >= c && canFill(i - c, i)) {
        const s = i - c;
        if (s === 0) {
          if (pref[j - 1]) ok = 1;
        } else if (known[s - 1] !== 1 && pref[(s - 1) * stride + j - 1]) {
          ok = 1;
        }
      }
      pref[i * stride + j] = ok;
    }
  }
  // suff[i][j]: last j blocks fit in cells [i, n).
  suff[n * stride] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suff[i * stride] = suff[(i + 1) * stride] && known[i] !== 1 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clues[k - j];
    for (let i = n; i >= 0; i--) {
      let ok = 0;
      if (i < n && suff[(i + 1) * stride + j] && known[i] !== 1) ok = 1;
      if (i + c <= n && canFill(i, i + c)) {
        const e = i + c;
        if (e === n) {
          if (suff[n * stride + j - 1]) ok = 1;
        } else if (known[e] !== 1 && suff[(e + 1) * stride + j - 1]) {
          ok = 1;
        }
      }
      suff[i * stride + j] = ok;
    }
  }
  if (!pref[n * stride + k]) return null;

  const out = new Int8Array(n);
  // Can each cell be filled? For each block, mark every start position
  // that can host it, then cover its range with a difference array.
  for (let j = 0; j < k; j++) {
    const c = clues[j];
    for (let s = 0; s + c <= n; s++) {
      if (!canFill(s, s + c)) continue;
      const beforeOk =
        s === 0 ? pref[j] === 1 : known[s - 1] !== 1 && pref[(s - 1) * stride + j] === 1;
      if (!beforeOk) continue;
      const e = s + c;
      const afterOk =
        e === n
          ? suff[n * stride + k - j - 1] === 1
          : known[e] !== 1 && suff[(e + 1) * stride + k - j - 1] === 1;
      if (!afterOk) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let cover = 0;
  for (let p = 0; p < n; p++) {
    cover += diff[p];
    const canF = cover > 0;
    let canE = false;
    if (known[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (pref[p * stride + j] && suff[(p + 1) * stride + k - j]) {
          canE = true;
          break;
        }
      }
    }
    if (!canF && !canE) return null;
    if (canF && !canE) out[p] = 1;
    else if (canE && !canF) out[p] = 2;
    else out[p] = 0;
  }
  return out;
}

// Count consistent placements of a line (capped), and for each cell how
// many of them have it filled. Same prefix/suffix DP as solveLine, but
// counting instead of boolean feasibility. Returns null when no placement
// is consistent.
const COUNT_CAP = 1000000;

// Reusable flat buffers for countLine (same single-threaded rationale).
let clPref = new Float64Array(0);
let clSuff = new Float64Array(0);
let clBadFill = new Int32Array(0);
let clDiff = new Float64Array(0);

function countLine(
  known: Int8Array,
  clues: number[],
): { total: number; filled: Float64Array } | null {
  const n = known.length;
  const k = clues.length;
  const stride = k + 1;
  const size = (n + 1) * stride;
  if (clPref.length < size) {
    clPref = new Float64Array(size * 2);
    clSuff = new Float64Array(size * 2);
  }
  if (clBadFill.length < n + 1) {
    clBadFill = new Int32Array((n + 1) * 2);
    clDiff = new Float64Array((n + 1) * 2);
  }
  const pref = clPref;
  const suff = clSuff;
  const badFill = clBadFill;
  const diff = clDiff;
  pref.fill(0, 0, size);
  suff.fill(0, 0, size);
  diff.fill(0, 0, n + 1);
  for (let i = 0; i < n; i++) badFill[i + 1] = badFill[i] + (known[i] === 2 ? 1 : 0);
  const canFill = (a: number, b: number): boolean => badFill[b] - badFill[a] === 0;
  const cap = (x: number): number => (x > COUNT_CAP ? COUNT_CAP : x);

  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * stride] = known[i - 1] !== 1 ? pref[(i - 1) * stride] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clues[j - 1];
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && known[i - 1] !== 1) v += pref[(i - 1) * stride + j];
      if (i >= c && canFill(i - c, i)) {
        const s = i - c;
        if (s === 0) {
          if (j === 1) v += 1;
        } else if (known[s - 1] !== 1) {
          v += pref[(s - 1) * stride + j - 1];
        }
      }
      pref[i * stride + j] = cap(v);
    }
  }
  suff[n * stride] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suff[i * stride] = known[i] !== 1 ? suff[(i + 1) * stride] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clues[k - j];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && known[i] !== 1) v += suff[(i + 1) * stride + j];
      if (i + c <= n && canFill(i, i + c)) {
        const e = i + c;
        if (e === n) {
          if (j === 1) v += 1;
        } else if (known[e] !== 1) {
          v += suff[(e + 1) * stride + j - 1];
        }
      }
      suff[i * stride + j] = cap(v);
    }
  }
  const total = pref[n * stride + k];
  if (total === 0) return null;
  for (let j = 0; j < k; j++) {
    const c = clues[j];
    for (let s = 0; s + c <= n; s++) {
      if (!canFill(s, s + c)) continue;
      const before =
        s === 0 ? (j === 0 ? 1 : 0) : known[s - 1] !== 1 ? pref[(s - 1) * stride + j] : 0;
      if (before === 0) continue;
      const e = s + c;
      const after =
        e === n
          ? k - j - 1 === 0
            ? 1
            : 0
          : known[e] !== 1
            ? suff[(e + 1) * stride + k - j - 1]
            : 0;
      if (after === 0) continue;
      const prod = cap(before * after);
      diff[s] += prod;
      diff[e] -= prod;
    }
  }
  const filled = new Float64Array(n);
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    filled[p] = run;
  }
  return { total, filled };
}

// Enumerate all placements of a line consistent with `known`, stopping
// after `cap` placements. Returns the placements found and whether the
// enumeration was cut short (meaning at least `cap` exist).
function enumPlacements(
  known: Int8Array,
  clues: number[],
  cap: number,
  workTick: () => boolean,
): { placements: Int8Array[]; truncated: boolean } {
  const n = known.length;
  const k = clues.length;
  const placements: Int8Array[] = [];
  let truncated = false;
  // suffix minimum length still needed after block j
  const minAfter: number[] = new Array<number>(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) {
    minAfter[j] = minAfter[j + 1] + clues[j] + (j + 1 < k ? 1 : 0);
  }
  const cur = new Int8Array(n).fill(2);
  const rec = (j: number, pos: number): void => {
    if (truncated) return;
    if (!workTick()) {
      truncated = true;
      return;
    }
    if (j === k) {
      for (let i = pos; i < n; i++) {
        if (known[i] === 1) return;
        cur[i] = 2;
      }
      placements.push(cur.slice());
      if (placements.length >= cap) truncated = true;
      return;
    }
    const c = clues[j];
    const last = n - c - minAfter[j + 1] - (j + 1 < k ? 1 : 0);
    for (let s = pos; s <= last; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (known[i] === 1) {
          ok = false;
          break;
        }
        cur[i] = 2;
      }
      if (!ok) break;
      for (let i = s; i < s + c; i++) {
        if (known[i] === 2) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      // The cell right after any block must be empty (gap or trailing).
      if (s + c < n && known[s + c] === 1) continue;
      for (let i = s; i < s + c; i++) cur[i] = 1;
      // The cell after the block is always empty (gap or trailing), and
      // must be written explicitly: otherwise a stale value from an
      // earlier sibling branch leaks into the recorded placement.
      if (s + c < n) cur[s + c] = 2;
      rec(j + 1, s + c + 1);
      if (truncated) return;
    }
  };
  rec(0, 0);
  return { placements, truncated };
}

class Solver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array; // 0 unknown, 1 filled, 2 empty
  work = 0;
  nodes = 0;
  lineSolves = 0;

  constructor(p: Puzzle) {
    this.w = p.w;
    this.h = p.h;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.w * p.h);
  }

  private tick(): boolean {
    this.work++;
    globalWork++;
    return this.work <= WORK_PER_PUZZLE && globalWork <= WORK_GLOBAL;
  }

  private rowKnown(r: number): Int8Array {
    return this.grid.slice(r * this.w, r * this.w + this.w);
  }

  private colKnown(c: number): Int8Array {
    const out = new Int8Array(this.h);
    for (let r = 0; r < this.h; r++) out[r] = this.grid[r * this.w + c];
    return out;
  }

  private isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === 0) return false;
    }
    return true;
  }

  // Propagate line deductions until fixpoint. Returns 'ok', 'conflict'
  // or 'budget'. With a seed, only those lines (plus lines their changes
  // cascade to) are re-solved; the rest of the grid must already be
  // propagated. This makes single-cell trials (probing, cell branches)
  // far cheaper than a full re-solve.
  private propagate(seed?: number[]): 'ok' | 'conflict' | 'budget' {
    const total = this.h + this.w;
    const queue: number[] = [];
    const inQueue = new Uint8Array(total);
    const ids = seed ?? Array.from({ length: total }, (_, i) => i);
    for (const i of ids) {
      queue.push(i);
      inQueue[i] = 1;
    }
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      inQueue[id] = 0;
      if (!this.tick()) return 'budget';
      const isRow = id < this.h;
      const known = isRow ? this.rowKnown(id) : this.colKnown(id - this.h);
      const clues = isRow ? this.rows[id] : this.cols[id - this.h];
      this.lineSolves++;
      const ded = solveLine(known, clues);
      if (ded === null) return 'conflict';
      for (let p = 0; p < known.length; p++) {
        if (ded[p] === 0 || known[p] !== 0) continue;
        if (isRow) {
          this.grid[id * this.w + p] = ded[p];
          const cid = this.h + p;
          if (!inQueue[cid]) {
            queue.push(cid);
            inQueue[cid] = 1;
          }
        } else {
          this.grid[p * this.w + id - this.h] = ded[p];
          const rid = p;
          if (!inQueue[rid]) {
            queue.push(rid);
            inQueue[rid] = 1;
          }
        }
      }
    }
    return 'ok';
  }

  // Trial: set one cell and propagate on a scratch copy of the grid.
  // Returns the propagation outcome; the real grid is untouched.
  private trial(cellIdx: number, value: 1 | 2): 'ok' | 'conflict' | 'budget' {
    const saved = this.grid.slice();
    this.grid[cellIdx] = value;
    const r = Math.floor(cellIdx / this.w);
    const c = cellIdx % this.w;
    const st = this.propagate([r, this.h + c]);
    this.grid.set(saved);
    return st;
  }

  // One probing pass: try both values of a few cells in the most
  // constrained lines. If one value contradicts, the other is forced:
  // apply it, propagate for real and report progress. Returns 'none'
  // when no cell could be forced this pass.
  private probePass(): 'none' | 'progress' | 'conflict' | 'budget' | 'solved' {
    const lines: { isRow: boolean; idx: number; unknowns: number }[] = [];
    const scan = (isRow: boolean, idx: number): void => {
      const known = isRow ? this.rowKnown(idx) : this.colKnown(idx);
      let u = 0;
      for (let i = 0; i < known.length; i++) if (known[i] === 0) u++;
      if (u > 0) lines.push({ isRow, idx, unknowns: u });
    };
    for (let r = 0; r < this.h; r++) scan(true, r);
    for (let c = 0; c < this.w; c++) scan(false, c);
    if (lines.length === 0) return 'none';
    lines.sort((a, b) => a.unknowns - b.unknowns);
    const cells: number[] = [];
    for (const ln of lines.slice(0, 12)) {
      const known = ln.isRow ? this.rowKnown(ln.idx) : this.colKnown(ln.idx);
      for (let p = 0; p < known.length; p++) {
        if (known[p] === 0) {
          cells.push(ln.isRow ? ln.idx * this.w + p : p * this.w + ln.idx);
          break;
        }
      }
    }
    for (const cellIdx of cells) {
      let st = this.trial(cellIdx, 1);
      if (st === 'budget') return 'budget';
      if (st === 'conflict') {
        this.grid[cellIdx] = 2;
        const r = Math.floor(cellIdx / this.w);
        const c = cellIdx % this.w;
        const st2 = this.propagate([r, this.h + c]);
        if (st2 === 'conflict' || st2 === 'budget') return st2;
        if (this.isSolved()) return 'solved';
        return 'progress';
      }
      st = this.trial(cellIdx, 2);
      if (st === 'budget') return 'budget';
      if (st === 'conflict') {
        this.grid[cellIdx] = 1;
        const r = Math.floor(cellIdx / this.w);
        const c = cellIdx % this.w;
        const st2 = this.propagate([r, this.h + c]);
        if (st2 === 'conflict' || st2 === 'budget') return st2;
        if (this.isSolved()) return 'solved';
        return 'progress';
      }
    }
    return 'none';
  }

  private search(seed?: number[]): boolean {
    this.nodes++;
    let status = this.propagate(seed);
    if (status === 'conflict' || status === 'budget') return false;
    if (this.isSolved()) return true;

    // Probing: force cells whose one value contradicts, before branching.
    for (let round = 0; round < 12; round++) {
      const pr = this.probePass();
      if (pr === 'conflict' || pr === 'budget') return false;
      if (pr === 'solved') return true;
      if (pr === 'none') break;
    }
    if (this.isSolved()) return true;

    // Branch choice by placement counting (cheap DP, no enumeration):
    // among the lines with the fewest unknowns, pick the one with the
    // fewest consistent placements. If it has few placements, branch over
    // the whole line; otherwise branch on its most evenly split cell,
    // trying the majority value first.
    const candidates: { isRow: boolean; idx: number; unknowns: number }[] = [];
    const scan = (isRow: boolean, idx: number): void => {
      const known = isRow ? this.rowKnown(idx) : this.colKnown(idx);
      let u = 0;
      for (let i = 0; i < known.length; i++) if (known[i] === 0) u++;
      if (u > 0) candidates.push({ isRow, idx, unknowns: u });
    };
    for (let r = 0; r < this.h; r++) scan(true, r);
    for (let c = 0; c < this.w; c++) scan(false, c);
    if (candidates.length === 0) return false;
    candidates.sort((a, b) => a.unknowns - b.unknowns);
    const shortlist = candidates.slice(0, 8);

    let bestTotal = Infinity;
    let bestIsRow = true;
    let bestIdx = -1;
    let bestFilled: Float64Array | null = null;
    let bestKnown: Int8Array | null = null;
    let bestClues: number[] | null = null;
    for (const cand of shortlist) {
      if (!this.tick()) return false;
      const known = cand.isRow ? this.rowKnown(cand.idx) : this.colKnown(cand.idx);
      const clues = cand.isRow ? this.rows[cand.idx] : this.cols[cand.idx];
      const cl = countLine(known, clues);
      if (cl === null) return false;
      if (cl.total > 1 && cl.total < bestTotal) {
        bestTotal = cl.total;
        bestIsRow = cand.isRow;
        bestIdx = cand.idx;
        bestFilled = cl.filled;
        bestKnown = known;
        bestClues = clues;
      }
    }
    if (bestIdx < 0 || bestKnown === null || bestClues === null || bestFilled === null) {
      return false;
    }

    const saved = this.grid.slice();
    const overBudget = (): boolean =>
      this.work > WORK_PER_PUZZLE || globalWork > WORK_GLOBAL;

    if (bestTotal <= 64) {
      const ep = enumPlacements(bestKnown, bestClues, 65, () => this.tick());
      if (!ep.truncated && ep.placements.length >= 2) {
        for (const pl of ep.placements) {
          this.grid.set(saved);
          if (bestIsRow) {
            for (let p = 0; p < this.w; p++) this.grid[bestIdx * this.w + p] = pl[p];
          } else {
            for (let p = 0; p < this.h; p++) this.grid[p * this.w + bestIdx] = pl[p];
          }
          if (this.search()) return true;
          if (overBudget()) {
            this.grid.set(saved);
            return false;
          }
        }
        this.grid.set(saved);
        return false;
      }
    }

    // Most evenly split unknown cell of the chosen line.
    let cell = -1;
    let cellBalance = Infinity;
    for (let p = 0; p < bestKnown.length; p++) {
      if (bestKnown[p] !== 0) continue;
      const bal = Math.abs(bestFilled[p] - bestTotal / 2);
      if (bal < cellBalance) {
        cellBalance = bal;
        cell = p;
      }
    }
    if (cell < 0) {
      this.grid.set(saved);
      return false;
    }
    const r = bestIsRow ? bestIdx : cell;
    const c = bestIsRow ? cell : bestIdx;
    const tryFilledFirst = bestFilled[cell] >= bestTotal / 2;
    for (const v of tryFilledFirst ? [1, 2] : [2, 1]) {
      this.grid.set(saved);
      this.grid[r * this.w + c] = v;
      if (this.search([r, this.h + c])) return true;
      if (overBudget()) {
        this.grid.set(saved);
        return false;
      }
    }
    this.grid.set(saved);
    return false;
  }

  solve(): boolean {
    const ok = this.search();
    if (!ok) {
      // Best effort: leave a well-formed grid (unknowns as empty).
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] === 0) this.grid[i] = 2;
      }
    }
    return ok;
  }

  verify(): boolean {
    const runCheck = (cells: number[], clues: number[]): boolean => {
      const runs: number[] = [];
      let cur = 0;
      for (const v of cells) {
        if (v === 1) cur++;
        else if (cur > 0) {
          runs.push(cur);
          cur = 0;
        }
      }
      if (cur > 0) runs.push(cur);
      if (runs.length !== clues.length) return false;
      for (let i = 0; i < runs.length; i++) if (runs[i] !== clues[i]) return false;
      return true;
    };
    for (let r = 0; r < this.h; r++) {
      const cells: number[] = [];
      for (let c = 0; c < this.w; c++) cells.push(this.grid[r * this.w + c]);
      if (!runCheck(cells, this.rows[r])) return false;
    }
    for (let c = 0; c < this.w; c++) {
      const cells: number[] = [];
      for (let r = 0; r < this.h; r++) cells.push(this.grid[r * this.w + c]);
      if (!runCheck(cells, this.cols[c])) return false;
    }
    return true;
  }

  toText(): string {
    const lines: string[] = [];
    for (let r = 0; r < this.h; r++) {
      let s = '';
      for (let c = 0; c < this.w; c++) {
        s += this.grid[r * this.w + c] === 1 ? '#' : '.';
      }
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

function main(): void {
  const ids = readdirSync(INPUT_DIR)
    .filter((d) => /^i\d+$/.test(d))
    .sort();
  const puzzles: Puzzle[] = ids.map((id) =>
    parsePuzzle(id, readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
  );
  // Smallest first: cheap puzzles bank work for the hard ones.
  const order = [...puzzles].sort((a, b) => a.w * a.h - b.w * b.h);
  let solved = 0;
  for (const p of order) {
    const solver = new Solver(p);
    const ok = solver.solve();
    const verified = ok && solver.verify();
    if (verified) solved++;
    const outDir = join(OUTPUT_DIR, p.id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), solver.toText(), 'utf8');
    if (DEBUG) {
      console.error(
        `${p.id} ${p.w}x${p.h} solved=${ok} verified=${verified} ` +
          `nodes=${solver.nodes} lineSolves=${solver.lineSolves} work=${solver.work}`,
      );
    }
  }
  if (DEBUG) {
    console.error(`solved ${solved}/${puzzles.length} globalWork=${globalWork}`);
  }
}

main();
