# postopt: program post-optimizer

Takes any valid submission and shrinks each program while keeping it valid. The search core is Rust
(`rust/postopt`, built into `build/postopt/target`). `src/postopt.py` is the driver.

```bash
PY=/home/ryrl/projects/competition/.venv/bin/python
# CLI: optimize any submission (the set is picked from the ids: scored_* or practice_*)
timeout 40m bin/capped 4G $PY -I src/postopt.py <in.csv> <out.csv> [--procs 4] [--per-op 0.018 | --per-op 0 --budget SEC] [--ids a,b] [--log file]
# Harness module: solve(row) = greedy.solve(row), then the post-optimizer
timeout 40m bin/capped 4G $PY -I src/run_solver.py postopt practice subs/practice_postopt.csv --procs 4
```

Safety: every input program is checked first. Every Rust result is re-validated with
`validate.check_program`, and the 128 KiB cell limit is checked too. The input program is kept
unless the result is valid **and strictly shorter**. So `postopt` can be chained on its own output
(or on `subs/best.csv`), and each pass can only lower the score.

## Algorithm (Rust core)

1. **Value DAG.** The program is simulated, and each distinct value becomes one node (op, two
   operand nodes) from its first derivation. Recomputed values are deduplicated and writes that
   never feed a target are dropped. This alone takes greedy from 232,064 to 227,644 (-1.9%).
2. **Local re-synthesis** (the main gain). For a needed node x, `exclusive(x)` counts the nodes that
   become dead if x's derivation is dropped. We look for a new derivation of x from *usable* values,
   meaning needed nodes that are not descendants of x, using at most `min(ex+1, 3)` new
   instructions:
   - k=1: `x = a op b` (pair table plus an inverse scan of the pool);
   - k=2: `x = (a op b) op c` and `x = w+w`, `w*w`;
   - k=3: `x = (a op b) op (c op d)`.

   The pair table is a hash over all ops on usable pool pairs. Its size is capped at 4M entries
   (`MAX_PAIR_ENTRIES`, about 160 MB) so memory stays bounded. Up to 96 candidates are scored
   exactly by re-counting the DAG. The best few are then scored by **emitted length** under the
   current schedule variant. The search stops at the first perfect emission, because
   length >= count always holds. Moves that do not change the length (neutral moves) are accepted,
   which lets the DAG drift between equal-cost structures.
3. **Iterated local search.** After convergence (6 idle passes, then 2 after a kick) the search
   restarts from the best DAG (always when the current length is more than 2 above best, else 25%
   of the time). It then kicks with 1 to 3 random rewrites that may worsen the count by up to 2, and
   descends again. It stops early once the DAG reaches the lower bound (one op per non-start target).
4. **Emission and register allocation.** List scheduling (pressure-aware, or input order) plus
   DFS schedules per target order are tried, with and without pinning start values. Allocation
   evicts by furthest next use divided by rematerialization cost, and rematerializes evicted values
   recursively. The shortest program that passes an internal simulator is kept. The emitted length
   is above the DAG count by only 52 ops over all 1000 scored puzzles.
5. **Time budget** is proportional to input length: 0.018 s per instruction, clamped to
   0.3 to 15 s, with puzzles processed largest first. Each Rust process runs a chunk of 8 puzzles,
   and at most `--procs` processes run at once (threads in Python). Peak RSS is about 64 MB in all.

## Results

| set | input (greedy) | postopt | reduction |
|---|---|---|---|
| scored (1000) | 232,064 | 196,221 (pass 1, 0.016 s/op, 15.5 min at 4 procs) | -15.45% |
| scored, pass 2 on its own output | 196,221 | **194,219** (0.018 s/op, 14.75 min) = `subs/postopt.csv` | -16.31% in total |
| practice (200) | 47,337 | 39,968 to 40,300 (one pass; varies with machine load); `subs/practice_postopt.csv` = 40,210 | -15.0 to -15.6% |

Practice, ops per puzzle (greedy -> postopt, one pass): independent 358.6 -> 315.5,
mixed 289.9 -> 249.1, multiplicative 148.5 -> 117.5, shared 221.4 -> 177.7, tiny 3.4 -> 3.1.
The multiplicative family (-21%) and the shared family (-20%) gain most. The independent
family gains least (-12%).

Harness check: `run_solver.py postopt practice --ids <8 ids>` gives failures=0 and at most 7.5 s per puzzle
(greedy plus postopt).

## What worked (20 or 40 puzzle practice samples)

- The original engine (DCE plus 1 to 3 instruction re-synthesis, fixed 3 s): -11.1%.
- Stopping candidate emission at the first perfect emission, and scoring candidates with a single
  emission variant (the full set of 4 is re-run only now and then): roughly 3 to 4x more search
  per second, giving -14.0% at 3 s.
- Iterated local search with kicks: about +1 point over plain descent.
- A per-puzzle budget proportional to program length, instead of a flat 3 s: full practice -15.6%.
- More time still helps, but slowly: 3 s gives -13.2% and 6 s gives -14.3% (20-puzzle sample).

## What did not work

- The 3-instruction chain form `x = ((a op b) op d) op c` (`POSTOPT_FORM4`): no gain, costs time.
- Tuning the ILS knobs (kick slack 1 or 3, idle passes 1 or 4, restore slack 0 or 5, more kick
  moves): all within noise or worse. One kick move looked 0.3% better on 40 puzzles, but was not
  better on the full practice set.
- **Shared-intermediate joint move** (`POSTOPT_JOINT=1`): create one new value w that lets several
  nodes be re-derived as `w op c` at once. It fires rarely and was 0.3 to 1.3% worse on the sample,
  even when acceptance also required a strictly shorter emission. It is off by default.
- Estimate for a k=4 re-derivation of targets: pool values are spread roughly log-uniformly, so the
  expected number of 4-instruction derivations `x = P1 op (P2 op c)` per target is about 2^-12. An
  exhaustive search would cost seconds per target, so it was not built.

## Where the remaining gap is

After postopt, programs average about 196 ops per scored puzzle against the leader's 131. The
average private chain is about 4.7 instructions per target, and a local re-synthesis of at most 3
instructions rarely shortens chains of 5 or more. The gap is structural: the constructor has to
choose shared intermediates (bases or Horner chains reused across targets). Postopt is the final
polish on top of a better constructor. Run it on `subs/best.csv` (or any other agent's output)
whenever that improves. Being time-bounded, results vary by about 0.5% with machine load. Chaining
passes (`postopt.py subs/postopt.csv ...`) keeps improving slowly.

## Tuning knobs (env, for experiments)

`POSTOPT_IDLE_PASSES_FIRST`, `POSTOPT_IDLE_PASSES_KICKED`, `POSTOPT_RESTORE_SLACK`,
`POSTOPT_KICK_MOVES_MIN`, `POSTOPT_KICK_MOVES_SPREAD`, `POSTOPT_KICK_SLACK`, `POSTOPT_NO_ILS`,
`POSTOPT_JOINT`, `POSTOPT_FORM4`, `POSTOPT_DEBUG` (profiling to stderr / `--log`), and
`POSTOPT_PER_OP` (the budget used by `solve()`). Sample script: `build/postopt/tune.sh <label> ENV=VAL`.
