"""Solver 'planner': thin wrapper around the Rust whole-puzzle planner in rust/planner.

solve(row) sends the puzzle to the release binary as plain text on stdin (limit / start values /
targets / options) and parses "op i j d" lines from stdout. PLANNER_OPTS passes engine options
(e.g. "depth=2 topk=16"); PLANNER_BIN overrides the binary (frozen copies for long runs).
"""
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("PLANNER_BIN") or os.path.join(ROOT, "build", "planner", "target", "release", "planner")
TIMEOUT_S = 900


def run_engine(start, targets, limit, opts=""):
    inp = f"{limit}\n{' '.join(map(str, start))}\n{' '.join(map(str, targets))}\n{opts}\n"
    res = subprocess.run([BIN], input=inp, capture_output=True, text=True, timeout=TIMEOUT_S)
    if res.returncode != 0:
        raise RuntimeError(f"planner engine failed ({res.returncode}): {res.stderr[-2000:]}")
    prog = []
    for line in res.stdout.splitlines():
        op, i, j, d = line.split()
        prog.append([op, int(i), int(j), int(d)])
    return prog


def solve(row):
    start = json.loads(row["starting_values"])
    targets = json.loads(row["targets"])
    limit = int(row["value_limit"])
    return run_engine(start, targets, limit, os.environ.get("PLANNER_OPTS", ""))
