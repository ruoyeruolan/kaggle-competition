"""Solver 'archaeology': thin wrapper around the Rust search core in rust/archaeology.

solve(row) sends the puzzle to the release binary as plain text on stdin and parses
"op i j d" lines from stdout. Extra engine options can be set via ARCH_OPTS env var
(e.g. "depth=3 top_k=16").
"""
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "archaeology", "target", "release", "archaeology")
TIMEOUT_S = 600


def run_engine(start, targets, limit, opts=""):
    inp = f"{limit}\n{' '.join(map(str, start))}\n{' '.join(map(str, targets))}\n{opts}\n"
    res = subprocess.run([BIN], input=inp, capture_output=True, text=True, timeout=TIMEOUT_S)
    if res.returncode != 0:
        raise RuntimeError(f"engine failed ({res.returncode}): {res.stderr[-2000:]}")
    prog = []
    for line in res.stdout.splitlines():
        op, i, j, d = line.split()
        prog.append([op, int(i), int(j), int(d)])
    return prog


def solve(row):
    start = json.loads(row["starting_values"])
    targets = json.loads(row["targets"])
    limit = int(row["value_limit"])
    return run_engine(start, targets, limit, os.environ.get("ARCH_OPTS", ""))
