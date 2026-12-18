# forward_mitm: forward closure + meet-in-the-middle, with lookahead

Module `src/forward_mitm.py` (thin wrapper) runs the Rust core `rust/forward_mitm`
(`build/forward_mitm/target/release/forward_mitm`) over a plain-text stdin/stdout protocol:
line 1 is value_limit, line 2 is the start values, line 3 is the targets, and line 4 holds
optional `key=value` params (`FORWARD_MITM_PARAMS` env). Output is one `op i j d` per line.
Build: `CARGO_TARGET_DIR=build/forward_mitm/target bin/capped 3G cargo build --release --bin forward_mitm --manifest-path rust/forward_mitm/Cargo.toml`.

## Algorithm

State: the 48 registers (live set P), the program so far and the uncovered targets.

1. **Forward closure** (rebuilt from the live set, skipped when the live set is unchanged):
   L0 = P, L1 = P op P (all four ops), L2 = L1 op P plus squares and doubles of L1. Each node
   stores its derivation and its "new node" ids (at most 2), so a plan's cost counts distinct
   new values (shared sub-derivations are counted once). The table is an open-addressing u64
   map with 2^21 slots and a Bloom pre-filter. It is capped at 70% load (`MAX_NODES`), so
   memory per process is bounded (about 60 MB) and it degrades by truncating L2.
2. **Cheap covers first**: any uncovered target whose fast plan costs at most `fast_th`
   (3) is built immediately. Fast plan: t in the map, or t = y op u with y in P∪L1 and u in the
   map (hash lookups over the inverses t-y, t+y, y-t, t/y, t*y, y/t).
3. Otherwise the smallest remaining target goes to `build_rec(t)`, which gathers **choices**:
   - Exact: best of fast, deep (two-pointer sums/differences over the sorted closure,
     division, and m*q±r with m, q, r all in the closure).
   - Fb (fallback): t = m*q ± r with m in the closure; q and r are built recursively, ranked by
     a bit-length cost estimate refined with the fast cost.
   - Near: the near-miss scan. For each a in the sorted closure and op in {+, -, *}, monotone
     two pointers find the b making p = a op b closest to t. Then t = p ± r and r is built
     recursively.
4. **Lookahead** (`look_k`=4 at depth 0): the 4 best choices by estimate are each built for
   real, from a snapshot of registers, program, remaining set and pins. The cheapest outcome
   is kept. Ties break toward the outcome whose live pool has the smaller mean bit length
   (`tie_w`=0.9).
   The estimate for a value fast search can't find is `3 + max(0, bits-14)/6` (`unk_*`),
   +1 in est_cost.
5. **Registers**: when all 48 are full, the evicted value is the unprotected, unpinned one
   with the smallest key `last_use + C - 10*bits(value)`, with covered targets evicted first
   and start values last (`evict=4`). Keeping small and mid-size values (not big covered
   targets) makes the closure far more useful.

## Results (total ops; practice = 200 puzzles, mostly hard tier)

| version | practice | indep | mixed | mult | shared | tiny | scored |
|---|---|---|---|---|---|---|---|
| greedy baseline | 47,337 | 358.6 | 289.9 | 148.5 | 221.4 | 3.4 | 232,064 |
| v1 (closure + m*q±r fallback) | 39,913 | 325.8 | 239.3 | 121.6 | 173.5 | 3.2 | 190,381 |
| v2 (+near scan, lookahead 4, size-aware eviction) | 35,104 | 263.0 | 210.6 | 117.4 | 165.0 | 3.2 | 171,744 |
| v3 (+pool tie-break, steeper estimate, near=8) | 34,619 | 256.7 | 208.8 | 116.4 | 163.4 | 3.2 | 170,225 |
| subs/forward_mitm.csv = per-puzzle min(v2, v3) | | | | | | | **169,302** |

Runtime (v3): practice 2.5 min and scored 12.1 min at `--procs 4` (machine shared, load
about 13), max 10.9 s per puzzle. Peak RSS is about 50 MB per solver process.

40-puzzle hard subset (`build/forward_mitm/subset.txt`, `build/forward_mitm/sweep.sh`):
v1 9,409; +near 9,236; +look_k=3 8,700; look_k=6 8,606; +evict covered targets first 8,470;
+evict by magnitude (w=10) 8,005; window scan off 8,025 (13% faster); look_k=4 8,066;
+tie-break 8,008; unk_rate 6 and free bits 14: 7,921; near=8: 7,907 (faster).

## Findings about the puzzles

- Exact iterative deepening (`src/bin/probe.rs`): on hard independent puzzles, no target has a
  chain of 6 or fewer ops from the start values alone. Medium-tier targets are 4-6 op chains,
  usually `X*Y ± small`, and close targets share a hidden intermediate (3538, 3566 and 3577
  all come from 3570 = 17*(14*15)).
- Forward closure from S alone (all values within 5 ops, `src/bin/probe3.rs`): hard targets
  still cost 13-16 ops each without sharing. The solver gets 8-9 by reusing the live pool.
- Leave-one-out (`src/bin/probe2.rs`): independent and mixed targets are not within 5 ops of
  S ∪ (other targets). Multiplicative targets mostly are (4-5). So there is no cheap
  target-to-target chain to exploit in the hard independent and mixed families.
- With a real 48-value pool and a full 2-op forward set (6M values), 24 of 25 remaining
  48-bit targets need more than 5 ops, so about 6 is a floor for those and we spend about 9.
- Measured cost to build a sub-value vs its bit size (bits:cost) is roughly 16:4, 24:3.5,
  32:8, 40:7.5, 48:9.5, 56:13.

## What did not help

- Parameter tweaks (topk, fast_th, near width, exact_bias): ±1.5%.
- Lookahead at depth 2: 8,601 vs 8,606 at about 3x the time.
- Mixing candidate kinds in the lookahead set (look_mix): no change.
- Descending or random target order: 3% and 1% worse. Keeping targets in registers
  (evict=2): 8% worse.
- Dead-code elimination (`src/forward_mitm_dce.py`): the programs have no dead instructions.
- A read-reuse bonus in eviction (evict_u): no change.
- Portfolio of 5 parameter variants, best per puzzle: only 0.8% (0.3% for best of 2), at
  2-5x the time.
- Hash table 2^21 vs 2^20 slots: about 3% speed, same result.
- No shared factors among targets: pairwise gcds, also after removing small offsets.

## Where the remaining gap is

Scored ops per target by max target size: about 3.9 up to 32 bits, 6.0 at 40, 7.5 at 48
and 9.7 at 56 (v1 numbers; v3 is about 11% lower on the big ones). Puzzles with 40-56 bit
targets are 765 of 1000 and about 90% of the total. A 48-bit target costs about 8-9: a near
or m*q±r step plus one or two 20-28 bit sub-values at about 4 each. An optimistic MITM bound
from a real pool puts 24-bit values near 3 (we spend 4), and 48-bit targets need more than
5. The leader (130,798) implies about 5 ops per target on the big puzzles. That needs either
generator structure we haven't found (none of the probes found any for the independent or
mixed families) or a much stronger global search: a per-target MITM that covers cost-6
programs, which needs F3-sized tables (about 1e8) or beam search over residuals.
Next things to try: (1) a beam over the residual decomposition tree instead of greedy
recursion plus a single-level lookahead; (2) choosing the target order by simulated cost;
(3) building a dedicated multi-scale basis early (values at 2^12, 2^24, 2^36) to feed the
near-miss scan.
