# backward_pool: shared-pool backward MITM solver

Key: `backward_pool`. Rust core in `rust/backward_pool/src/main.rs` (no crates.io dependencies),
built with `CARGO_TARGET_DIR=build/backward_pool/target bin/capped 3G cargo build --release`.
The wrapper `src/backward_pool.py` pipes `limit / starts / targets` lines to the binary and parses
`op i j d` lines back. `BP_BIN` overrides the binary path (scored runs use a frozen copy in
`build/backward_pool/frozen/` so rebuilding during a run is safe), and `BP_ARGS` passes extra flags.
Debug helpers in `build/backward_pool/`:
- `one.py`: run ids with validation.
- `verbose.py`: per-round diagnostics.
- `bench.py all "<flags>" ...`: full-practice A/B over flag sets, 4 procs, per-family totals.
- `--calib R`: cost vs bit-length table at round R.

## Algorithm (final, v5)

Greedy over targets with a shared pool. Each round does the following.

1. **Pool**: the live register values (at most 48).
2. **Forward table F**: every value reachable from the pool in <= kf instructions, with parent
   pointers. The table is open addressing with a 1-byte-per-slot Bloom prefilter, sized from a byte
   budget (default 64 MB, about 1.3M entries).
   - Levels are built by pairs (i, j) with i + j = k - 1, plus x o x.
   - The level size is estimated before building, and a level that will not fit is skipped, so
     kf adapts: kf is about 5-7 for 1-5 start values and 2 once the pool is full.
   - The table never grows beyond its budget (peak RSS about 45 MB per process).
3. **Cheap exact search, every remaining target**: backward inverses
   t = x o y (x in L0 or L1) and the chain t = p o (q o y), probing y in F. This is the exact
   minimum for those shapes, up to kf+2.
4. **Product window** (when nothing costs <= 4): t = a*b +- z.
   - a is in L0 or L1, b ranges over the sorted F in the window [(t-W)/a, (t+W)/a], and z is
     probed in F. W = min(2^32, t>>8).
   - This finds most 6-op plans for 40-bit targets.
   - Plans are cached per target as flattened steps and re-validated against the pool (all leaf
     operands still in registers). They are re-searched every 4 rounds.
5. **Selection**: the target whose plan has the fewest new instructions.
   - Ties go to the largest target (`tie`), plus a small bonus for target bit-length (`mu`).
   - Larger targets first gave -1.0%.
6. **Deep fallback** (no plan from 3-4): recursive decomposition of the smallest remaining target.
   - Candidates are t = f +- d (16 nearest F values on each side, from the sorted F) and
     t = x*q +- r (x over all F levels, q = t/x floor or ceil).
   - Candidates are scored by exact F cost, or else by a bit-length model
     `max(kf+1, 1 + bits/b)`. `b` adapts to the pool: b = 0.7 * log2|F| / kf, capped at 6.5.
   - The top 6 are refined with a cheap exact search of their parts.
   - **Lookahead**: at depth 0-1 the best 6 refined candidates are fully expanded recursively
     (memoised per round), and the one with the fewest distinct new values wins.
7. **Execute** the plan with online register allocation.
   - Free register first. Otherwise evict among values not needed later in the plan: by
     coarse size class first (largest values first, `leading_zeros/4`), then LRU.
   - Start values are never evicted.
8. **Finish**: after all targets, dead-code elimination by backward register liveness (keeps the
   first producer of each target).
9. **Restarts**: up to 8 runs within 2.2 s (a run always finishes).
   - Run 1 is deterministic. Later runs add noise to the selection keys and cycle the eviction
     policy and the cost-model slope (`diverse`).
   - The shortest program is kept.

All arithmetic is u64 with u128 products and checked sums against value_limit.

## Results

| version | change | practice total | scored total |
|---|---|---|---|
| v1 (previous run) | arena + DFS greedy | 39,956 (1 timeout) | - |
| v2a | forward table F <= 2 + backward inverses | 36,040 | - |
| v2b | evict largest value first | 35,575 | - |
| v3 | product window + plan cache, fallback tuning | 35,272 | 172,958 |
| v4 | dynamic cost model, lookahead, tie/mu, restarts, evict classes | 33,657 | **165,212** |
| v5 | no cost-5 search inside deep, diverse restarts | 33,578-33,699 (restart timing noise) | 165,146 |
| final | per-puzzle min of own v4 + v5 scored runs | - | **164,511** |

Greedy baseline: 47,337 practice / 232,064 scored. Scored v5 run: 10.9 min wall at 4 procs (2,572 CPU-s), max
7.9 s for one puzzle, zero failures. `subs/backward_pool.csv` = per-puzzle min of v4 and v5 (164,511, validated).

Per family on practice (ops/puzzle, ops/target), v5:

| family | n | ops/puzzle | ops/target |
|---|---|---|---|
| independent | 45 | 252.5 | 8.69 |
| mixed | 48 | 204.6 | 7.24 |
| multiplicative | 40 | 113.8 | 3.92 |
| shared | 51 | 155.1 | 5.54 |
| tiny | 16 | 3.1 | 1.19 |

(greedy baseline: 358.6 / 289.9 / 148.5 / 221.4 / 3.4 ops/puzzle; practice total 33,699 vs 47,337.)

## Findings

- **The value limit is the main constraint.** value_limit is just above the largest target, so a
  pool of large values gives few forward values (90k instead of about 1M), because products
  overflow. Pool composition matters more than search depth.
  - Evicting the largest values first: -1.3%.
  - Keeping values near sqrt(limit): +20% (bad); small values are needed for corrections.
- **Steady-state cost per target** with a full pool: about 1 + bits/6.5 instructions. That is
  ~6 for 40 bits, ~8 for 50 and ~10 for 60. The first target from 1-3 start values costs
  15-30 instructions.
- **No exploitable short structure.** With F complete to cost 7 from the start values, no target
  of an independent puzzle has a plan with cost <= 12. Almost no target is within 3 ops of the
  other targets.
- **Exact cost-5 shapes are rare.** L2 o L2, L1 -> pool -> F2 and three pool chains hit
  essentially never at the top level. They matter only for sub-targets inside the fallback (3%
  better on 60-bit puzzles, but 3x the time), and diverse restarts recover that at lower cost.
- **The cost model drives the fallback.** The first fixed estimate (about 4.5 for any value not
  in F) peeled bits off slowly: 60-bit targets cost 20-27 instructions. A bit-length model fixed
  that (-30% on those puzzles). Making the slope depend on the pool size gave another -2.6% to
  -4.3%.

## What did not work

- Partial level-3 forward table (biased truncation): worse and 5-10x slower.
- Materialised top-range cost-3 set (f3) with window probes: same plans as the product window,
  3-4 s slower per puzzle.
- Window products in the fallback (b nearest t/a with a remainder estimate): no gain.
- Random basis investment (5-20 upfront mid-size values): worse.
- Cost-5 search for every target every round: no gain at 3x the time.
- A product window with a in L2 and b in L1 (to find 7-op plans for 50-bit targets): L1 is too
  sparse near t/a, so it found nothing.
- A bonus for plans that leave mid-size values in the pool (`lam`): worse when combined with tie.
- Wider windows or iteration caps for the product window, longer restart budgets (3 s vs 2.2 s):
  within noise.

## Where the remaining gap is

Against the Kaggle leader (about 4.86 ops/target), we are at about 6.1 ops/target on scored (164,511 / 26,898). The
gap is concentrated on 50-60-bit targets, where we pay 8-10 ops per target. A full pool gives
|F<=2| of about 2^18, so these plans combine 3-4 "F units", and exact search beyond cost 5 does not
fit the time budget (4.8 s/puzzle).

Promising directions not done:
- An incremental (cross-round) forward table, so that level 3 or partial level 4 becomes
  affordable. Evictions are rare under evict-largest, so stale entries could be re-validated
  lazily.
- A two-level MITM where sub-targets are chosen to be shared by several targets.
- A beam over the start phase, which costs 15-30 instructions for the first target.
