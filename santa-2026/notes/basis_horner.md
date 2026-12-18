# basis_horner: shared-basis / Horner solver

Key: `basis_horner`.

- `rust/basis_horner/`: Rust core (`src/search.rs` holds the search, `src/main.rs` the batch
  driver, validation and dead-code elimination). Build:
  `CARGO_TARGET_DIR=build/basis_horner/target bin/capped 3G cargo build --release -j 4 --manifest-path rust/basis_horner/Cargo.toml`
- `src/basis_horner.py`: the harness wrapper. It runs the binary on one puzzle, validates the
  program, and returns the shorter of that program and `src/greedy.py`'s, so it is never worse
  than greedy.
- `src/basis_horner_exp.py`: batch experiment driver with a per-family report.
- `build/basis_horner/bench.sh <lines-file> [k=v ...]`: quick A/B test that reports per-puzzle
  costs, the total and CPU seconds. The sample files are `p30.txt` (30 practice puzzles, 6 per
  family), `s40.txt` (every 25th scored puzzle) and `ind3.txt`/`ind6.txt` (independent family).
  Every parameter in `Params` (search.rs) can be overridden as `key=value`.

## Algorithm

The core is a greedy loop over targets. Each step does the following:

1. **Levels.** It builds L0 (the distinct register values), L1 (every `a op b` over L0) and L2
   (every `L1 op L0`, capped at 2M entries), stored in one open-addressing hash map
   (value → cost and provenance) plus a sorted array. Memory is bounded by `l2_cap`: about
   170 MB RSS per process.
2. **Scan.** Every remaining target is queried with `q_full`:
   - `q_one`: `t = u op w` with w in L0 or L1 and u looked up. This finds every cost ≤ 3
     expression plus the L2 op L1 forms (cost 4).
   - `q_horner`: the **radix/Horner step** `t = Y*X + Z` or `t = Y*X - Z`. The multiplier X
     comes from the registers (cost 0) or L1 (cost 1). The quotient is shifted by
     `shifts`, and Y and Z are found by lookup or by recursion (`depth`), so the recursion is a
     Horner chain over a shared multiplier basis. L1 multipliers get one less recursion depth
     (`l1_pen`).
   - The scan is **branch-and-bound across targets**. Targets are visited in stale-estimate
     order, and each query only has to reach the current best cost + 1, so ties are kept and
     the selection is unchanged. Misses record the bound as a lower bound. This was 1.75x
     faster than unbounded scans.
3. **Deep stage**, when the best scan cost is ≥ 5. The top `deep_k`=4 candidates are queried
   with a depth-3 Horner, a two-sum over all level values (`A ± B`) and a nearest-value
   residual search. Each query only has to beat the incumbent.
4. **Fallback.** If no target is solvable, `q_chain` runs: a greedy Horner chain that peels
   `Y*X ± Z` (Z a cheap lookup), picking the step with the lowest cost per removed bit, until Y
   is a lookup. Binary-from-1 is the last resort; it is now hit only in degenerate cases.
5. **Emission.** The chosen expression tree is emitted with register allocation. All
   intermediates stay in registers.

The shared basis is managed through registers, not a fixed table:

- **Basis phase** (`basis_n`=8). Before any target is built, the register file is grown one op at
  a time with values below 2^`small_bits` (=2^14). Each new value is the one-op value that most
  increases the number of distinct small values reachable in one op.
- **Small-value protection** (`small_keep`=32). Eviction is LRU, but the large registers are
  evicted first as long as at most 32 registers hold small values. This keeps L1 and L2 dense
  at small magnitudes, which is where the Horner digits Z and quotients Y live.

Tie-break `order=1`: among equal-cost targets, the largest is built first.

After solving, a backward-liveness **dead-code elimination** pass runs (it saves almost
nothing; the program has almost no dead code).

## Results

| version | practice total | scored total | notes |
|---|---|---|---|
| greedy.py | 47,337 | 232,064 | baseline |
| old MITM core (resumed state) | 87,302 | - | binary fallback blew up on large targets |
| + Horner query, chain fallback, small protection, basis phase | 33,931 | - | |
| + branch-and-bound, scan off, l1_pen=1, depth_deep=3 | 33,969 | 166,387 | 17 min at 4 procs |
| + order=1 (largest first on ties) | 33,622 | 165,007 | 16:43 at 4 procs, max 30 s/puzzle |
| subs/basis_horner.csv = per-puzzle min of the two scored runs above | - | **163,906** | validated with src/validate.py |

Final practice per family (ops/puzzle, greedy in brackets): independent 252.1 (358.6),
mixed 206.3 (289.9), shared 151.5 (221.4), multiplicative 114.8 (148.5), tiny 3.4 (3.4; the
wrapper picks greedy there when it ties or wins). Greedy wins or ties on only ~30 scored puzzles,
all tiny.

Ops per target by target size on a 40-puzzle scored sample: 20-bit 3.4, 30-bit 4.2,
40-bit 5.9, 50-bit 7.4, 60-bit 9.8.

## What worked

- Horner chain fallback instead of binary-from-1: about −20% on puzzles with 57-60-bit targets.
- **Basis design via the register file** (protecting small values, plus the basis phase): −13%
  and then another −13% on the independent family. Before this, the register file filled with
  21-40-bit intermediates, and the L2 density in the 14-24-bit range (where digits live) was
  about 0.1%.
- Branch-and-bound across targets: same quality, 1.75x faster.
- l1_pen=1 with depth_deep=3: faster and better on 60-bit targets than depth 2 at full breadth.
- order=1: −0.8% on the scored sample.

## What did not work (or gave < 1%)

- Range-scan Horner (Y anywhere in a window `[(t - 2^z)/X, (t + 2^z)/X]`, Z looked up). No gain,
  so it is off by default (`zbits=0`).
- Complete cost-3 sub-lookups for Y and Z (`sub_l1=1`): no gain at 20x the CPU.
- Heavier deep search (deep_k=12, depth 4, no L1 penalty): −1% at most.
- Lazy (stale) target re-evaluation: +2% worse.
- Keeping built targets in registers (`keep_targets=1`): helps the multiplicative family
  slightly, but is worse overall.
- A portfolio of 7 parameter variants (per-puzzle minimum): only −1.6% for 7x the time.
- basis_n 4 or 16, small_keep 24, small_bits 12 or 16: each worse than the defaults by 0.5-2%.
- A hidden pairwise structure check on the independent family (t_j ≈ k*t_i, t_i ± t_j ≈ t_k):
  none. Those targets really are random.

## Where the remaining gap is

The X*Y ± Z search with a dense small basis saturates at about 6 ops per 40-bit target and
about 10 per 60-bit target. The information bound is about 4.5 and 6.5. Neither deeper search
nor complete cost-3 lookups closes this, so the gap is not in the search inside this
expression family. Closing it needs either expression forms that use much larger reachable
sets (for example two-product MITM `t = X1*Y1 ± X2*Y2` with hashed product tables), or the
generator structure of the shared, multiplicative and mixed families (hidden shared
intermediates). The leader's ~131 ops per puzzle against our ~166 is consistent with the
latter.
