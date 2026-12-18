# archaeology: generator study + backward-inversion solver

Module `src/archaeology.py` -> Rust crate `rust/archaeology/` (binary `archaeology`, probe binary `probe`).
Build: `CARGO_TARGET_DIR=build/archaeology/target bin/capped 3G cargo build --release -j 4 --manifest-path rust/archaeology/Cargo.toml`.
Probe scripts live in `build/archaeology/*.py` (classify, stats, horner, lattice/lattice2, gcdtest, depth,
depth_inc, relprobe, percost, bypos, fam). Engine options go through `ARCH_OPTS="k=v ..."`; `ARCH_TRACE=1` prints each
chosen plan as an expression tree (cheap leaves shown as `value~cost`), `ARCH_TIME=1` prints a time breakdown.

## 1. What the generator looks like (practice set, 200 labelled puzzles)

| family | start values | targets | lim / max target | divisible by a start value (obs / chance) |
|---|---|---|---|---|
| independent | 3-8 values, **large** (median max 1429, always > 300) | 47-50 bits, one narrow band | 1.37 | 11 / 11 (pure chance) |
| mixed | 2-5 values, small (max <= 64) | 30-51 bits, wide spread | 2.06 | 512 / 405 |
| multiplicative | small | 16-38 bits, geometric spread, smooth numbers, squares (727^2, 919^2) | 2.43 | 767 / 435 |
| shared | small | 28-50 bits, near-pairs/clusters (differences of a few hundred) | 2.19 | 914 / 472 |
| tiny | 1-3 values | <= 16 | 1.18 | - |

* `lower_bound` is just the number of targets not already among the start values.
* **The family can be recognised on the scored set without labels**: max start value > 64 <=> independent
  (practice: 45/45 vs 0/155). Scored: 242 big-start puzzles, 758 small-start.
* **Independent targets are uniformly random numbers.** Divisibility by start values, evenness (0.50), the
  Horner residue test (t = +-s mod a for start values a, s: obs/exp 0.99) and the hidden-intermediate lattice test
  (below) are all at chance level. Exact search (`src/bin/probe.rs`) shows targets of 20 bits in a medium
  independent puzzle need >= 7 ops from the start values. There is nothing to invert. Only generic
  construction quality matters.
* **Mixed / multiplicative / shared targets come from growing hidden chains**: elevated divisibility (1.3-2x),
  evenness 0.57-0.65, and (multiplicative, shared) log-positions skewed low (geometric growth). But even in the
  medium tier most targets are > 3 ops from {start values + all smaller targets} (exact search), so the chains
  have many hidden intermediates and the targets are a sparse sample of them.
* Direct one-op relations to other targets are rare: t = u +- s or t = u*s +- s' (u another target, s, s' within two
  ops of the start values): shared 12%, multiplicative 18%, mixed 2%, independent 0%.
* Lattice test for a shared hidden intermediate (T_i = H*a_i + b_i => |T_i*y - T_j*x| small, best continued-fraction
  convergent with y <= 1000, score < 0.01), compared with a null of random targets of the same magnitudes:
  shared 18.1% vs 10.2% null, multiplicative 14.3% vs 10.6%, mixed 11.7% vs 9.8%, independent 9.9% vs 9.5%.
  The excess is almost all y = 1: T_i = x*T_j + delta with median delta ~ 13k. A solver picks these up
  automatically if old targets stay in registers and products c*q (q a pool value) are searched.
* Pairs sharing a large factor (gcd >= 1024) vs null: shared 1.28% vs 0.06%, multiplicative 0.99% vs 0.07%,
  mixed 0.22% vs 0.08%, independent at null. So hidden values H with T_i = H*a, T_j = H*b exist, but they
  cover only about 1% of pairs (~5 pairs per shared puzzle) and building H costs about as much as a target.
* Smoothness (largest prime < 2^20) is at null in every family (multiplicative targets are simply small).
* **Exact cost of each target from {start values + all other targets}** (engine exact search, cost <= 5,
  `ARCH_RELPROBE=1`): multiplicative 64% within 5 ops (2% <= 2, 8% = 3, 24% = 4, 29% = 5), shared 21%,
  mixed 5%, independent 0%. So mixed and independent targets are effectively random with respect to each other.
* Conclusion: the structure that is cheap to exploit (near-pairs, T_i ~ x*T_j) is already exploited by a
  pool-based search. Everything else behaves like random numbers, so the score is decided by the generic
  construction engine.

## 2. Algorithm (rust/archaeology)

Greedy over targets with a register machine (48 registers):

1. **Cheap set** per step from the live registers P: cost 0 = P, cost 1 = L1 = P op P, cost 2 = L2 = L1 op P
   (about 1M values at |P| = 48; the hash map stays bounded, ~60 MB peak).
2. **Exact**: cost <= 4 via (cheap) op (pool or L1) and cost 5 via L2 op L2 at the top level.
3. **Backward search (mode 1, `search.rs`)**: memoised branch-and-bound over three inversions:
   * A: t = v +- R, v a cheap neighbour of t, R recursive;
   * B: t = c*q +- R, c and q cheap (top level: all cheap c <= sqrt t, one monotone pointer over the sorted list), R recursive;
   * C: **division descent** t = c*X +- r, c cheap (top level: every cheap value), r cheap (cost <= 2) or 0, X = t div c recursive.
   Every recursive value is <= t/2. Depth-2 branching (top_k 12, beam 4), then greedy continuation.
   This replaced the old binary-chain fallback (1.5 ops/bit) that made first targets cost 25-60 ops.
4. **Target choice**: screen all uncovered targets with a cheap greedy search, then run the full search on the 2
   best and emit the cheapest.
5. **Eviction**: largest value first (in 8-bit buckets), LRU inside a bucket. Small values are what make residuals
   cheap; old large values (covered targets) are rarely needed again.
6. **Seeding** (big-start puzzles only): emit 4*(n_targets/30) one-op values (the median of L1) before the targets.

## 3. Results

| version | practice total | indep | mixed | mult | shared | scored |
|---|---|---|---|---|---|---|
| greedy baseline | 47,337 | 358.6 | 289.9 | 148.5 | 221.4 | 232,064 |
| resumed engine (after OOM fix) | 44,896 | 368.1 | 272.2 | 125.1 | 200.1 | - |
| + mode-1 search (division descent) | 36,240 | 284.5 | 218.3 | 120.8 | 158.3 | 176,179 |
| + largest-first eviction, top-level C over all | 33,726 | 255.7 | 203.8 | 115.8 | 152.0 | - |
| + seeding (big-start), faster screening | 33,399 | 247.8 | 204.0 | 116.4 | 152.0 | **163,817** |

Final scored run: 163,817, 0 failures, 10:15 wall at 4 procs (max 11.2 s/puzzle), peak < 300 MB per engine.
Scored split: big-start with >= 20 targets 215 puzzles at 8.11 ops/target, small-start with >= 20 targets 635
puzzles at 5.55 ops/target, few-target puzzles 3.6-5.4 ops/target.
Average op cost by build order (practice, puzzles with >= 20 targets): small-start 9.9, 4.5, 4.9, 4.8, ... ;
big-start 20.0 (including 4 seeds), 10.9, 9.3, 8.7, 8.5, then about 8.

Where the gap is: for random 45-50 bit targets with a full 48-register pool, cheap sets are concentrated at
small magnitudes, so additive meet-in-the-middle only works near t. A realistic per-target frontier is about 7
ops, and we are at 7-8 (independent 8.1-8.5, mixed 7.2). The cost <= 6 probe found no cheaper plan for any late
target. If the leader (130.8k) is near 7/target on the big-start quarter, the small-start puzzles would need about
4.2-4.8 ops/target against our 5.55. That only seems possible through structure in the small-start families
(shared/multiplicative clusters) or a far better pool plan, not through a better per-target search.

## 4. What did not work

* LRU eviction with start values protected and one-op-recomputable values evicted first: +4% (worse).
* Evicting the smallest value first: +60% (catastrophic). Keeping values that some uncovered target is close to a
  multiple of: no effect.
* Lazy-greedy target choice with stale costs: worse (stale costs are upper bounds, not lower bounds).
* Wider/deeper search (top_k 24, beam 6, depth 3, extra depth for small pools): <= 1%.
* Cost-<=6 probe ((x op p) op w, x in L2, w cheap) on late targets: never beat the chosen 7-8 op plan, so per-target
  plans are near the frontier of these decomposition families; remaining gains must come from global pool planning.
* Seeding small-start puzzles (median, largest or spread one-op values): noise.
* Division descent with a recursive remainder (t = c*X +- R, both recursive), everywhere or only for small pools: 0%.
* Eviction keeping values already used as operands: +0.6-1% (worse).
* Product search over pool and one-op values only at the top level (`top_b_all=0`): 30% faster, +0.3% ops (a
  speed knob if the budget gets tight).

## 5. Bug fixed on resume

The previous run's engine OOMed (4 GB in 2 s): `fallback()` built the binary-method plan with
`Plan::op(ADD, acc.clone(), acc)`, doubling the tree at every bit (2^60 nodes). Plans now use `Rc` sharing and
the pool collection is memoised; peak memory per engine is ~60-250 MB.
