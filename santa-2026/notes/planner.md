# planner: whole-puzzle planner (levels + product MITM + lifetime-based wide pool)

Key: `planner`.

- `rust/planner/`: Rust crate, no crates.io dependencies.
  - `src/levels.rs`: forward levels (every value reachable from the pool in at most k instructions),
    open-addressing table with a Bloom bitmap, radix-sorted value array. Memory is bounded by an
    entry cap fixed at construction (`cap`, default 1.6M entries, about 150-200 MB per process).
  - `src/search.rs`: per-target search (one-op joins, two-pointer sums, product sweep, bounded
    recursion, guaranteed fallback).
  - `src/engine.rs`: value-level planning with exact lifetimes, register assignment, DCE, validation.
  - `src/main.rs`: stdin/stdout driver (limit / start values / targets / `key=value` options).
- `src/planner.py`: harness wrapper (`PLANNER_OPTS` passes options, `PLANNER_BIN` selects a frozen binary).
- `build/planner/`: `bench.py` (A/B bench over practice or scored subsets with per-family totals and
  a cumulative per-puzzle best), `one.sh` (one puzzle, verbose), `merge_planner_runs.py` (per-puzzle
  minimum of the planner's own runs), `frozen/` (binaries used for the long runs), `runs/` (run
  outputs and logs), `src_backup_v1/` (sources of the 48-register engine, v1).

Build: `CARGO_TARGET_DIR=build/planner/target bin/capped 3G cargo build --release -j 8 --manifest-path rust/planner/Cargo.toml`.
Run: `timeout 60m bin/capped 12G ../.venv/bin/python -I src/run_solver.py planner scored subs/planner.csv --procs 16`.

## Algorithm

1. **Levels.** Each round the pool (see 5) is expanded into levels L0 (pool), L1 (pool op pool),
   L2 (L1 op pool, plus doubling and squaring of L1) and deeper while the estimated size fits the cap
   (small pools reach level 5-7). A level that does not fit is filled until the cap is hit when it is
   at most 4x too large (`partial_ratio`). Every entry keeps one derivation, its cost and a tie-break
   weight.
2. **Search per target** (`Search::solve`), all exact with respect to the levels S:
   - `q1`: t = x op y with y among the cheapest ~20k entries and x anywhere in S (six inverse forms).
   - `two_ptr`: t = x + y and t = x - y with both anywhere in S (two pointers on the sorted array).
   - **Product sweep**: every pair A <= B in S with |t - A*B| <= cmax, by one monotone pointer over
     the sorted array (O(|S|) plus the pairs). The correction C = |t - A*B| is looked up in S, so this
     finds every plan A*B +- C with A, B, C at any level, i.e. costs up to 2+2+2+2 = 8 in one pass.
     The same pass scans the additive window t = B +- C.
   - **Recursion** (depth 1): the pairs whose correction is not in S, plus division-descent
     candidates t = A*X +- r (A cheap, r in S, X = t div A), are ranked by a bit-length estimate and
     the best 12 are solved recursively (q1 + sweep on the sub-value).
   - A Horner descent guarantees a plan when nothing is found (tiny pools only).
3. **Scores.** A plan's score is `cost * 65536 + weight`; the weight is the total bit length of the
   new values. Among equal-cost plans the one creating smaller values wins. This matters: -1.1% with
   the 48-value pool and -2.5% with the wide pool.
4. **Target choice.** Every uncovered target is searched each round with a shared bound (branch and
   bound across targets); the cheapest wins, ties go to the largest target.
5. **Lifetime-based wide pool (the main gain).** The program is planned at value level. A value
   stays usable as long as keeping it alive from its last use until now never needs more than 48
   registers at any step (an occupancy count per step is maintained). The pool is therefore every
   value that can still be extended, not the 48 values that happen to sit in registers; it is ranked
   (bases of linked targets, then small values, then recently used) and cut to 96 values (`wide`).
   Registers are assigned at the end by a linear scan over the exact lifetimes, which cannot fail
   because the occupancy never exceeded 48. If a plan needs too many old values at once, the value
   that failed is blacklisted for one round and the round is planned again (rare).
   Measured on programs planned with 120 registers: the number of values that are actually read
   again is at most 48 at every step for most puzzles, so almost nothing is lost by the real limit.
6. **Relations.** Targets u < v with v = m*u +- d and bits(m) + bits(d) at least 12 bits below
   bits(v) are linked; a built target with unbuilt linked targets is ranked first in the pool
   (shared family: -2%).
7. **Seeding** (big-start puzzles only, max start value > 64): 0.15 * n_targets one-instruction
   small values chosen by one-op coverage, before any target (-0.9% on the independent family).
8. Dead-code elimination and a full replay check run in the binary before it prints.

## Results

Practice (200 puzzles, ops/puzzle; ops/target in brackets):

| solver | total | independent | mixed | multiplicative | shared | tiny |
|---|---|---|---|---|---|---|
| greedy | 47,337 | 358.6 | 289.9 | 148.5 | 221.4 | 3.4 |
| archaeology (best single before) | 33,399 | 247.8 | 204.0 | 116.4 | 152.0 | 3.2 |
| best of the four earlier solvers per puzzle | 32,933 | 246.5 | 201.9 | 112.3 | 149.1 | 3.1 |
| planner v1 (48-register pool) | 32,018 | 241.3 | 195.9 | 111.9 | 141.8 | 3.2 |
| planner v3 (lifetime-based wide pool) | **30,191** | 223.9 (7.71) | 184.0 (6.51) | 108.6 (3.74) | 135.0 (4.82) | 3.2 (1.42) |

After `src/postopt.py`, the practice output goes from 30,191 to 29,791 (-1.3%).

Scored set (1000 puzzles, every file validated with `src/validate.py`, zero failures in every run):

| file | total | what it is |
|---|---|---|
| best single earlier solver (`subs/archaeology.csv`) | 163,817 | |
| per-puzzle best of the four earlier solvers | 160,905 | |
| `build/planner/runs/scored_planner_v1.csv` | 157,324 | planner v1, 48-register pool |
| `build/planner/runs/scored_planner_v2.csv` | 148,896 | lifetime-based wide pool |
| `build/planner/runs/scored_planner_v2b.csv` | 149,123 | same, `trunc_mode=1 cmargin=8 noise=0.3 seed=7` |
| `build/planner/runs/scored_planner_v4.csv` | 148,102 | final defaults (`dd_cap` 20000), one run |
| `subs/planner.csv` | **147,104** | per-puzzle minimum of the four runs above |
| `subs/postopt_planner.csv` | **144,339** | postopt passes over `subs/planner.csv` and over each run, per-puzzle minimum |
| `subs/postopt_planner_<solver>.csv` | 159,630-165,030 | postopt over the four earlier solvers' outputs |
| `subs/best.csv` (`src/merge_best.py`) | **144,155** | per-puzzle best over everything |

`merge_best` wins by source: postopt_planner 648, planner 218, postopt (greedy + postopt) 40,
postopt_planner_backward_pool 31, postopt_planner_archaeology 31, postopt_planner_forward_mitm 20,
postopt_planner_basis_horner 11, backward_pool 1.

Scored result by class (`subs/planner.csv` against the per-puzzle best of the four earlier solvers):
independent with 40/50/60-bit targets -8.1% / -10.4% / -10.5% (6.01 / 7.40 / 8.91 ops per target);
small-start with 40/50/60-bit targets -6.7% / -9.7% / -11.0% (4.53 / 5.31 / 7.02); puzzles whose
targets stay below 30 bits are level or slightly worse before postopt (postopt then gains 4-8% there
and under 0.5% on the large-target classes).

Runtime and memory: the final configuration needs about 17 CPU-seconds per scored puzzle (18.5 min
wall at 16 procs, max 50 s for one puzzle while the machine was shared with postopt jobs), 167 MB
peak RSS per process (table capped at 1.6M entries). That is about 70 min at 4 procs, above the
original 20-minute guideline; v1 (`build/planner/frozen/planner_v1`, 157,324) is the fast profile
at about 6.7 CPU-seconds per puzzle. Every run, build and bench went through `bin/capped` and
`timeout`; nothing was OOM-killed.

## What worked (50-puzzle practice subset, total ops)

| step | total |
|---|---|
| best of the four earlier solvers | 8,375 |
| v0: levels + q1 + sweep + recursion depth 2, largest-first eviction | 8,322 |
| depth 1, cmargin 12 (2x faster, same quality) | 8,273 |
| + relation links protect bases (full half set: 16,868 -> 16,739) | |
| + tie-break weights (half set: 16,739 -> 16,552) | 8,097 |
| + lifetime-based pool, wide = 96 | 7,653 |
| + division descent over all of L1 (`dd_cap` 20000) | 7,619 |

## What did not work

- Heavier search: recursion depth 2 with 48/16 candidates is 0.7% better for 8x the time; 64
  candidates at depth 1: no gain. The plan family is saturated for a given pool.
- Seeding small-start puzzles (any amount or size): worse. Seeds only help big-start puzzles.
- Keeping built targets in registers (`keep_bits`): no gain or worse.
- One-step lookahead across targets (choose the plan whose new values make other targets cheaper,
  forms t' = v op y and t' = (v op p) op y): 16,552 -> 16,528, noise.
- Richness-credit eviction (evict the pool value that the fewest level values depend on): no gain.
- Eviction bucket sizes 2/4/16, pool ranking by recency only: noise.
- Larger level tables (cap 4M-8M), truncated level 3 for 48-value pools: at most 0.8% for 2-5x time.
- Pools wider than 96 (128, 160, 255), also with caps raised: no gain; 72 is 1.8% worse.
- Unlimited registers on top of the lifetime model (120-register experiment build): no gain, so
  the 48-register limit no longer costs anything measurable.
- A weight on lifetime extension (prefer recently used values): no gain or worse.
- Noise restarts: seven runs give -1.5% per-puzzle best, about 0.3% per extra run. The driver has
  a time-budgeted restart loop (`restart_s`, `restart_noise`, `restart_max`; off by default):
  40 s per puzzle gives -0.3% for 70% more time.
- Filling a truncated level with the smallest x first (`trunc_mode=1`): -0.1%, noise.

## Generator and theory notes

- Entropy bound for private expression trees over a pool of R values: a k-instruction tree has
  k+1 leaves, so about (k+1)*log2(R) + 2k bits. With R = 48 that is 7.6 bits per instruction, about
  7 instructions for a 48-bit target and 8-9 for 60 bits; the earlier solvers and v1 sit 0.5-1.3
  above it. Widening the usable pool to about 96 values is what moved the result (60-bit targets:
  9-10 -> 8-9 instructions).
- Shared family: targets are m*(B + a) + b with B another target (or a hidden cluster centre),
  m a small smooth number that recurs across targets (509, 4*509, 30*509; 127, 14*127, 28*127),
  and small a, b. Medium-tier examples decode completely (practice_0006: 143^2 and 71 are hidden
  bases; practice_0024: 1296 and 320).
- Multiplicative family: targets are products of small hidden values +- tiny offsets; a full pool
  already builds them in about 3 instructions, so the cost is dominated by the early rounds.
- Independent family: random targets; nothing to exploit but pool quality.

## Remaining gap and next steps

`subs/best.csv` is 144,155 against the leaders' 130,600 (leaderboard read on 2026-11-19): 10.4% to go.

What the experiments say about where it is:

- **Not in the per-target search.** Eight times the search effort gives 0.7%.
- **Not in the register limit any more.** With lifetimes, 120 registers give the same result as 48.
- **Not in a wider pool or bigger tables** as they are built now: 96 -> 255 values and 1.6M -> 8M
  entries give under 1%.
- So the remaining gain must come from programs that are not "one private expression tree per target
  over the current pool": intermediates chosen because several targets need them. Evidence that this
  exists: postopt (which re-derives single values from all values of the program, in any order) still
  finds 4-8% on puzzles with targets below 30 bits, and greedy + postopt beats the planner on 40
  scored puzzles of that kind.

Most promising next steps, in the order I would try them:

1. **Joint helper selection (shared intermediates by design).** For every target keep the list of
   near-miss plans (the sweep already enumerates them: thousands of (A, B, C) per target) and pick
   multipliers A or products A*B that occur in the lists of several targets, then build them once.
   The public notebooks named in the Kaggle forum ("Shared Helpers + Chain Resynthesis", "Joint
   Recipes for Large Puzzles") point the same way; their content needs a signed-in browser to read.
2. **Recover the hidden small values of the structured families.** Linked targets decompose as
   m*(B + a) + b; the multipliers m share factors across targets (509, 127, 31589 in practice_0015).
   Factor the m of all links at the start, build the common factors once and rank them first in the
   pool. The shared and mixed families are about 60% of the scored total.
3. **Re-plan pass over the finished program** with the planner's own search instead of postopt's
   three-instruction limit: remove a target's private nodes, plan it again from every value of the
   program that does not depend on it, and place it right after its last operand (lifetimes make the
   register check exact). Postopt gains under 0.5% on 40-60-bit targets because its moves are too
   short there.
4. **First rounds.** The first target still costs 12-13 instructions and the next three 8-9; about
   6% of a large puzzle. A short beam over the first two or three targets (full rollouts are
   affordable only there) is the natural tool.
5. **Small puzzles** (targets below 30 bits, about 10% of the total): an exact or beam search over
   whole programs; the tables are tiny, so several hundred restarts per puzzle are affordable.
