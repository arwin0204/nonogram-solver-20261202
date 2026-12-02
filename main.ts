// Nonogram solver — original implementation written for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty (nonogram-solver-01-run-20261202).
// Node 22 stdlib only. Deterministic: no clock, no randomness, no environment reads;
// every search cut-off is by counted work, so two runs on the same set agree byte for byte.
//
// Method:
//   1. Exact line solving by forward/backward dynamic programming over each row/column:
//      every placement of the clue's blocks consistent with the known cells is weighed,
//      cells forced in all placements are settled, a line with no placement is a contradiction.
//   2. Propagation to a fixed point over a queue of dirty lines.
//   3. Probing: when propagation stalls, every unknown cell is tried both ways (with
//      propagation seeded from that cell's row and column only). A value that contradicts
//      is ruled out and the surviving trial's deductions are adopted; when both values
//      survive, the cells both trials agree on are adopted. Only deductions true in
//      every solution are ever adopted. Passes repeat until nothing moves.
//   4. Depth-first search branching on whole lines: the line with the fewest consistent
//      placements is enumerated and each placement is tried in turn.
//
// Grid cells: 0 = unknown, 1 = filled, 2 = empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work budget: counted in line-solve calls, never in wall time, so the
// program is deterministic. Tuned so the whole 10-puzzle set finishes far
// inside the 60 s wall on one CPU.
// ---------------------------------------------------------------------------
let work = 0;
// Global cap on counted line solves for the whole set. A puzzle also gets
// its own cap (a share of what is left), so one hard puzzle cannot starve
// the rest of the set.
const WORK_LIMIT = 450000;
let curLimit = WORK_LIMIT;

function workLeft(): boolean {
  return work < curLimit;
}

// A puzzle's share of the remaining work: at least 90,000 line solves (a
// real chance at a hard puzzle), at most a third of what is left, so later
// puzzles keep a share too.
function puzzleCap(): number {
  const remaining = WORK_LIMIT - work;
  return Math.max(90000, Math.floor(remaining / 3));
}

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text: string) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]!));
  return { width: width!, height: height!, rows, cols };
}

// ---------------------------------------------------------------------------
// Reusable scratch buffers for the line DP, allocated once per puzzle and
// shared by every clone (all use is sequential, so sharing is safe).
// ---------------------------------------------------------------------------
class Scratch {
  fillPref: Int32Array;
  emptyPref: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Float64Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  lineBuf: Int8Array;
  outBuf: Int8Array;
  constructor(maxLen: number, maxBlocks: number) {
    const W = maxLen + 1;
    const K = maxBlocks + 1;
    this.fillPref = new Int32Array(W);
    this.emptyPref = new Int32Array(W);
    this.fwd = new Uint8Array(K * W);
    this.bwd = new Uint8Array(K * W);
    this.cnt = new Float64Array(K * W);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(W);
    this.lineBuf = new Int8Array(maxLen);
    this.outBuf = new Int8Array(maxLen);
  }
}

const COUNT_CAP = 100000;

interface LineInfo {
  placements: number; // consistent placements, capped at COUNT_CAP
  unknown: number; // unknown cells in the line
}

// Exact line solve. `line`/`out` are views of length n; `sc` holds scratch.
// `count` selects whether placement counting runs (only needed when choosing
// a branching line). Returns false on contradiction, true otherwise; forced
// cells are written into `out` (UNKNOWN where not forced).
function solveLineInto(
  line: Int8Array,
  clue: number[],
  out: Int8Array,
  sc: Scratch,
  info: LineInfo,
  count: boolean,
): boolean {
  work++;
  const n = line.length;
  const k = clue.length;
  const W = n + 1;
  const { fillPref, emptyPref, fwd, bwd, cnt, canEmpty, fillMark } = sc;
  for (let i = 0; i < n; i++) {
    fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFill = (a: number, b: number) => fillPref[b]! - fillPref[a]! === 0;
  const noEmpty = (a: number, b: number) => emptyPref[b]! - emptyPref[a]! === 0;

  // fwd[j*W+i]: first j blocks fit inside [0, i).
  fwd.fill(0, 0, (k + 1) * W);
  for (let i = 0; i <= n; i++) fwd[i] = noFill(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (ok === 0 && s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (fwd[s] === 1) ok = 1;
        } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
          ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W + n] !== 1) return false;

  // bwd[j*W+i]: blocks j..k-1 fit inside [i, n).
  bwd.fill(0, 0, (k + 1) * W);
  for (let i = 0; i <= n; i++) bwd[k * W + i] = noFill(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (ok === 0 && e <= n && noEmpty(i, e)) {
        if (j === k - 1) {
          if (bwd[k * W + e] === 1) ok = 1;
        } else if (e < n && line[e] !== FILLED && bwd[next + e + 1] === 1) {
          ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  if (count) {
    // Placement count (capped).
    cnt.fill(0, 0, (k + 1) * W);
    for (let i = 0; i <= n; i++) cnt[i] = noFill(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= n; i++) {
        let c = 0;
        if (line[i - 1] !== FILLED) c += cnt[base + i - 1]!;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) {
            c += cnt[s]!;
          } else if (s >= 1 && line[s - 1] !== FILLED) {
            c += cnt[prev + s - 1]!;
          }
        }
        cnt[base + i] = c > COUNT_CAP ? COUNT_CAP : c;
      }
    }
    info.placements = Math.min(COUNT_CAP, cnt[k * W + n]!);
  } else {
    info.placements = 0;
  }

  // canEmpty[c]: some placement leaves cell c empty.
  canEmpty.fill(0, 0, n);
  for (let c = 0; c < n; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // fillMark: difference array of block coverage over all placements.
  fillMark.fill(0, 0, W);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W + e] === 1
          : e < n && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillMark[s] = fillMark[s]! + 1;
      fillMark[e] = fillMark[e]! - 1;
    }
  }
  let unk = 0;
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += fillMark[c]!;
    if (line[c] !== UNKNOWN) {
      out[c] = line[c]!;
      continue;
    }
    unk++;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (f && !e) out[c] = FILLED;
    else if (e && !f) out[c] = EMPTY;
    else out[c] = UNKNOWN;
  }
  info.unknown = unk;
  return true;
}

// ---------------------------------------------------------------------------
// Enumerate every placement of `clue` consistent with `line`.
// Returns an array of Int8Array placements (FILLED/EMPTY per cell), or null
// when there are more than `cap` of them. Deterministic order: leftmost first.
// ---------------------------------------------------------------------------
function enumeratePlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] | null {
  const n = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const starts = new Int32Array(k);
  // Minimum tail length from block j: blocks j..k-1 plus separators.
  const tailMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) tailMin[j] = tailMin[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);

  function rec(j: number, minStart: number): boolean {
    if (out.length > cap) return false;
    if (j === k) {
      for (let i = minStart; i < n; i++) if (line[i] === FILLED) return true;
      const p = new Int8Array(n).fill(EMPTY);
      for (let b = 0; b < k; b++) {
        for (let i = 0; i < clue[b]!; i++) p[starts[b]! + i] = FILLED;
      }
      out.push(p);
      return true;
    }
    const len = clue[j]!;
    const maxStart = n - tailMin[j]!;
    for (let s = minStart; s <= maxStart; s++) {
      if (j > 0 && line[s - 1] === FILLED) continue;
      let bad = false;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          bad = true;
          break;
        }
      }
      if (bad) continue;
      // Cells before the block, from minStart to s-1, must hold no FILLED.
      for (let i = minStart; i < s; i++) {
        if (line[i] === FILLED) {
          bad = true;
          break;
        }
      }
      if (bad) continue;
      starts[j] = s;
      if (!rec(j + 1, s + len + 1)) return false;
    }
    return true;
  }
  rec(0, 0);
  return out.length > cap ? null : out;
}

// ---------------------------------------------------------------------------
// Solver state: grid + propagation queue. Clones share the puzzle, the clues
// and the scratch buffers (all use is sequential).
// ---------------------------------------------------------------------------
class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array;
  sc: Scratch;
  info: LineInfo = { placements: 0, unknown: 0 };

  constructor(p: { width: number; height: number; rows: number[][]; cols: number[][] }, sc?: Scratch) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(p.width * p.height);
    if (sc) {
      this.sc = sc;
    } else {
      let maxBlocks = 0;
      for (const c of p.rows) maxBlocks = Math.max(maxBlocks, c.length);
      for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
      this.sc = new Scratch(Math.max(p.width, p.height), maxBlocks);
    }
  }

  clone(): Solver {
    const s = new Solver(
      { width: this.width, height: this.height, rows: this.rows, cols: this.cols },
      this.sc,
    );
    s.grid.set(this.grid);
    return s;
  }

  // Extract line `idx` into the scratch line buffer; returns [length, unknownCount].
  extract(isRow: boolean, idx: number): [number, number] {
    const { width, height, grid, sc } = this;
    let unk = 0;
    if (isRow) {
      const off = idx * width;
      for (let i = 0; i < width; i++) {
        const v = grid[off + i]!;
        sc.lineBuf[i] = v;
        if (v === UNKNOWN) unk++;
      }
      return [width, unk];
    }
    for (let i = 0; i < height; i++) {
      const v = grid[i * width + idx]!;
      sc.lineBuf[i] = v;
      if (v === UNKNOWN) unk++;
    }
    return [height, unk];
  }

  // Commit outBuf into the grid line; returns the number of newly set cells
  // and records their positions in changedBuf (only those perpendicular
  // lines need re-solving).
  changedBuf: Int32Array = new Int32Array(0);
  changedCount = 0;

  commit(isRow: boolean, idx: number, len: number): number {
    const { width, grid, sc } = this;
    if (this.changedBuf.length < len) this.changedBuf = new Int32Array(len);
    let set = 0;
    if (isRow) {
      const off = idx * width;
      for (let i = 0; i < len; i++) {
        if (grid[off + i] === UNKNOWN && sc.outBuf[i] !== UNKNOWN) {
          grid[off + i] = sc.outBuf[i]!;
          this.changedBuf[set++] = i;
        }
      }
    } else {
      for (let i = 0; i < len; i++) {
        const p = i * width + idx;
        if (grid[p] === UNKNOWN && sc.outBuf[i] !== UNKNOWN) {
          grid[p] = sc.outBuf[i]!;
          this.changedBuf[set++] = i;
        }
      }
    }
    this.changedCount = set;
    return set;
  }

  // Solve one line. Returns 'ok' | 'contradiction' | 'changed'.
  // With peek=true the grid is not modified; info is still filled in.
  // Lines with no unknown cells are skipped (they were verified when set).
  solveLine(isRow: boolean, idx: number, peek: boolean, count: boolean): string {
    const [len, unk] = this.extract(isRow, idx);
    if (unk === 0) {
      this.info.unknown = 0;
      this.info.placements = 1;
      return 'ok';
    }
    const line = this.sc.lineBuf.subarray(0, len);
    const out = this.sc.outBuf.subarray(0, len);
    const clue = isRow ? this.rows[idx]! : this.cols[idx]!;
    const ok = solveLineInto(line, clue, out, this.sc, this.info, count);
    if (!ok) return 'contradiction';
    if (peek) return 'ok';
    const set = this.commit(isRow, idx, len);
    return set > 0 ? 'changed' : 'ok';
  }

  unknownCount(): number {
    let c = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) c++;
    return c;
  }

  // Apply a full placement (FILLED/EMPTY per cell) to a line.
  applyPlacement(isRow: boolean, idx: number, p: Int8Array): void {
    const { width, grid } = this;
    if (isRow) {
      const off = idx * width;
      for (let i = 0; i < p.length; i++) grid[off + i] = p[i]!;
    } else {
      for (let i = 0; i < p.length; i++) grid[i * width + idx] = p[i]!;
    }
  }

  // Propagate to a fixed point. When `seedRow`/`seedCol` are given, only that
  // row and column start dirty (a trial after setting one cell); otherwise
  // every line starts dirty. Returns 'solved' | 'stuck' | 'contradiction'.
  propagate(seedRow = -1, seedCol = -1): string {
    const { width, height } = this;
    const rowDirty = new Uint8Array(height);
    const colDirty = new Uint8Array(width);
    const q: number[] = [];
    if (seedRow < 0) {
      for (let y = 0; y < height; y++) {
        rowDirty[y] = 1;
        q.push(y);
      }
      for (let x = 0; x < width; x++) {
        colDirty[x] = 1;
        q.push(height + x);
      }
    } else {
      rowDirty[seedRow] = 1;
      colDirty[seedCol] = 1;
      q.push(seedRow, height + seedCol);
    }
    let head = 0;
    while (head < q.length) {
      if (!workLeft()) return 'stuck';
      const code = q[head++]!;
      const isRow = code < height;
      const idx = isRow ? code : code - height;
      if (isRow) {
        if (!rowDirty[idx]) continue;
        rowDirty[idx] = 0;
      } else {
        if (!colDirty[idx]) continue;
        colDirty[idx] = 0;
      }
      const r = this.solveLine(isRow, idx, false, false);
      if (r === 'contradiction') return 'contradiction';
      if (r === 'changed') {
        if (isRow) {
          for (let k = 0; k < this.changedCount; k++) {
            const x = this.changedBuf[k]!;
            if (!colDirty[x]) {
              colDirty[x] = 1;
              q.push(height + x);
            }
          }
        } else {
          for (let k = 0; k < this.changedCount; k++) {
            const y = this.changedBuf[k]!;
            if (!rowDirty[y]) {
              rowDirty[y] = 1;
              q.push(y);
            }
          }
        }
      }
    }
    return this.unknownCount() === 0 ? 'solved' : 'stuck';
  }

  // The line with the fewest consistent placements above 1, among lines with
  // unknown cells. Returns null when every line is forced or fully known.
  mostConstrainedLine(): { isRow: boolean; idx: number; placements: number } | null {
    const { width, height } = this;
    let best: { isRow: boolean; idx: number; placements: number } | null = null;
    for (let y = 0; y < height; y++) {
      if (this.solveLine(true, y, true, true) === 'contradiction') return null;
      if (this.info.unknown === 0) continue;
      const p = this.info.placements;
      if (p > 1 && (best === null || p < best.placements)) {
        best = { isRow: true, idx: y, placements: p };
        if (p === 2) return best;
      }
    }
    for (let x = 0; x < width; x++) {
      if (this.solveLine(false, x, true, true) === 'contradiction') return null;
      if (this.info.unknown === 0) continue;
      const p = this.info.placements;
      if (p > 1 && (best === null || p < best.placements)) {
        best = { isRow: false, idx: x, placements: p };
        if (p === 2) return best;
      }
    }
    return best;
  }

  // Line solving with one cell set, on a clone: the clone and its status.
  // The trial's propagation is seeded from the cell's row and column only.
  trial(cell: number, value: number): { grid: Int8Array; status: string } {
    const t = this.clone();
    t.grid[cell] = value;
    const y = Math.floor(cell / this.width);
    const x = cell % this.width;
    const status = t.propagate(y, x);
    return { grid: t.grid, status };
  }
}

// ---------------------------------------------------------------------------
// Probing: line solving, then every unknown cell tried filled and empty; a
// value that contradicts is ruled out and the surviving trial's deductions
// are adopted; when both survive, the cells both trials agree on are
// adopted. Passes repeat until a full pass moves nothing.
// Returns 'solved' | 'stuck' | 'contradiction'.
// ---------------------------------------------------------------------------
function probe(s: Solver): string {
  let r = s.propagate();
  if (r !== 'stuck') return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < s.grid.length; cell++) {
      if (!workLeft()) return 'stuck';
      if (s.grid[cell] !== UNKNOWN) continue;
      const a = s.trial(cell, FILLED);
      if (a.status === 'solved') {
        s.grid.set(a.grid);
        return 'solved';
      }
      const b = s.trial(cell, EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') {
        s.grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return 'contradiction';
      }
      let changed = false;
      if (a.status === 'contradiction') {
        s.grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        s.grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < s.grid.length; i++) {
          if (s.grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            s.grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          r = s.propagate();
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return s.unknownCount() === 0 ? 'solved' : 'stuck';
}

// ---------------------------------------------------------------------------
// Depth-first search with probing at every node, branching on whole lines:
// the most constrained line is enumerated and each placement is tried in turn.
// Returns true when `s` holds a full solution.
// ---------------------------------------------------------------------------
const BRANCH_CAP = 512;

function search(s: Solver): boolean {
  if (!workLeft()) return false;
  const pr = probe(s);
  if (pr === 'solved') return true;
  if (pr === 'contradiction') return false;
  if (!workLeft()) return false;
  const line = s.mostConstrainedLine();
  if (line === null) return s.unknownCount() === 0;
  // Enumerate the line's placements and branch on each.
  const [len] = s.extract(line.isRow, line.idx);
  const cur = new Int8Array(s.sc.lineBuf.subarray(0, len));
  const clue = line.isRow ? s.rows[line.idx]! : s.cols[line.idx]!;
  const placements = enumeratePlacements(cur, clue, BRANCH_CAP);
  if (placements !== null && placements.length > 1) {
    for (const p of placements) {
      if (!workLeft()) return false;
      const t = s.clone();
      t.applyPlacement(line.isRow, line.idx, p);
      if (search(t)) {
        s.grid.set(t.grid);
        return true;
      }
    }
    return false;
  }
  // Fallback: too many placements — branch on the line's first unknown cell.
  const { width, height, grid } = s;
  let cell = -1;
  if (line.isRow) {
    const off = line.idx * width;
    for (let i = 0; i < width; i++) {
      if (grid[off + i] === UNKNOWN) {
        cell = off + i;
        break;
      }
    }
  } else {
    for (let i = 0; i < height; i++) {
      const p = i * width + line.idx;
      if (grid[p] === UNKNOWN) {
        cell = p;
        break;
      }
    }
  }
  if (cell < 0) return s.unknownCount() === 0;
  for (const v of [FILLED, EMPTY]) {
    if (!workLeft()) return false;
    const t = s.clone();
    t.grid[cell] = v;
    if (search(t)) {
      s.grid.set(t.grid);
      return true;
    }
  }
  return false;
}

function solvePuzzle(p: { width: number; height: number; rows: number[][]; cols: number[][] }): Int8Array {
  const s = new Solver(p);
  curLimit = Math.min(WORK_LIMIT, work + puzzleCap());
  search(s);
  curLimit = WORK_LIMIT;
  return s.grid;
}

function gridText(p: { width: number; height: number }, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const grid = solvePuzzle(p);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(p, grid));
  }
}

main();
