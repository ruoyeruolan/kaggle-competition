# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Solver code for the Kaggle competition **Santa 2026 – The Elf Calculator** (https://www.kaggle.com/competitions/santa-2026). This is pure combinatorial optimization; there is no ML. For each of 1,000 puzzles, emit the shortest straight-line program that produces every target number. Score = total instruction count across all puzzles (lower is better). There is one leaderboard, with no public/private split. **A single invalid program rejects the whole submission**, so always validate before submitting. The final deadline is 2027-01-28 23:59 UTC.

### Calculator rules (the solver contract)
- 48 registers (0–47). `starting_values` fill registers 0..n-1; all other registers start undefined and may only be read after being written.
- An instruction is `["op", i, j, d]` with op ∈ `+ - * /`. Both sources are read before `d` is written. `i == j` and `d ∈ {i, j}` are allowed.
- Every result, intermediates included, must be a positive integer ≤ the puzzle's `value_limit` (≤ 1e18). `-` requires first > second. `/` must divide exactly. Products of two ≤60-bit values overflow u64, so Rust code must use u128 or checked math before the limit check.
- A target counts as covered the moment its value appears in any register, including at the start. Overwriting it later is fine.
- Limits: at most 4,096 instructions and at most 128 KiB of JSON per program cell.

## Environment and commands

The Python venv lives one level up, shared by competition projects: `/home/ryrl/projects/competition/.venv` (Python 3.12, prompt name `competition`). It has sympy, numpy, gmpy2, numba and the `kaggle` CLI. Run commands from the repo root and use `-I` (isolated mode):

```bash
PY=../.venv/bin/python

# Run a solver module over a set and validate every program (writes a submission CSV).
# run_solver refuses to start outside a memory-capped cgroup; bin/capped <MemoryMax> provides one.
bin/capped 4G $PY -I src/run_solver.py <module> practice subs/practice_<module>.csv --procs 4
bin/capped 4G $PY -I src/run_solver.py <module> scored   subs/<module>.csv          --procs 4
# Quick test on specific puzzles
bin/capped 2G $PY -I src/run_solver.py <module> practice /tmp/x.csv --ids practice_0001,practice_0005

# Validate a full submission (prints "VALID score N" or the first failing id)
$PY -I src/validate.py data/raw/puzzles.csv subs/best.csv

# Merge: per puzzle keep the shortest valid program across all subs/*.csv -> subs/best.csv
$PY -I src/merge_best.py

# Build a Rust core (each crate builds into build/<key>/target)
CARGO_TARGET_DIR=build/<key>/target bin/capped 3G cargo build --release --manifest-path rust/<key>/Cargo.toml

# Submit (needs ~/.kaggle/kaggle.json and accepted competition rules)
../.venv/bin/kaggle competitions submit -c santa-2026 -f subs/best.csv -m "<msg>"
```

## Architecture

- **Harness (shared; don't modify casually):**
  - `src/validate.py`: `check_program()` is the single source of truth for the rules above. It reproduces the sample submission's 1,490,379 exactly.
  - `src/run_solver.py`: imports a solver module from `src/`, runs `solve(row)` in a process pool, and validates each program. On a crash or invalid program it falls back to that puzzle's `sample_submission.csv` program, so the output is always submittable. It prints a `failures=` count, which must be 0.
  - `src/merge_best.py`: builds an ensemble across solvers by taking the per-puzzle minimum. Any solver that wins even a few puzzles therefore improves `subs/best.csv`.
- **Solver interface:** a module `src/<key>.py` exposing `solve(row: dict) -> list[[op,i,j,d]]`. `row` holds the raw CSV string columns (`starting_values`/`targets` are JSON strings). Practice rows also carry `family`, `design_tier` and `lower_bound`.
- **Rust cores:** `rust/<key>/` holds one standalone crate per design (archaeology, forward_mitm, backward_pool, basis_horner, postopt; a combined `planner` is planned). The matching `src/<key>.py` is a thin wrapper that runs the release binary over a plain-text stdin/stdout protocol (see `src/archaeology.py`). Probe scripts and debug output go in `build/<key>/`, and design notes in `notes/<key>.md`.
- `src/greedy.py` is the pure-Python baseline (232,064 scored).
- **Data:** `data/raw/` holds the extracted `santa-2026.zip`. Treat it as read-only input. `practice_puzzles.csv` (200 puzzles, labelled families: independent / shared / multiplicative / mixed / tiny) is for fast iteration and per-family analysis. `puzzles.csv` is the scored set.

## Project rules

- **Compiled code must be Rust, never C or C++** (the user's explicit choice). Python glue is fine.
- **Cap memory on every heavy run.** This WSL box has 30 GB. On 2026-11-19, four solver workers at 6–8 GB each triggered the OOM killer, and systemd then killed the entire tmux scope, including Claude. Run heavy jobs through `bin/capped <MemoryMax> <cmd>`, which starts a systemd scope with that MemoryMax and no swap, so an OOM kills only that job. `run_solver.py` enforces this by refusing to run without a cgroup memory limit. Rust engines should bound their own tables to a byte budget instead of relying on the kill. Wrap long runs in `timeout`, because a multiprocessing Pool hangs if one of its workers is OOM-killed. All `bin/capped` jobs share `santa2026.slice`. Its total limit is a runtime setting that is lost on reboot; restore it with `systemctl --user set-property --runtime santa2026.slice MemoryMax=18G MemorySwapMax=0`. `bin/oom_guard.sh` is a watchdog: when free memory drops below 3 GiB it SIGKILLs the largest process whose working directory or command line is inside santa-2026, never Claude, tmux, shells or other projects. It logs to `build/oom_guard.log`, and `--dry-run` shows which process it would pick.
- When several agents work in parallel, each one touches only files named with its own key (`src/<key>*.py`, `rust/<key>/`, `build/<key>/`, `subs/*<key>.csv`, `notes/<key>.md`), and they split the 24 cores (`--procs 4` each).
- Kaggle pages render with JavaScript. Plain web fetches return only the page title, so read them with the box browser tools.
