"""Backward-decomposition / shared-pool solver. Search core is the Rust binary in rust/backward_pool."""
import json, os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("BP_BIN") or os.path.join(ROOT, "build", "backward_pool", "target", "release", "backward_pool")
ARGS = os.environ.get("BP_ARGS", "").split()
TIMEOUT_S = 300


def solve(row):
    start = json.loads(row["starting_values"]); targets = json.loads(row["targets"])
    inp = f"{int(row['value_limit'])}\n{' '.join(map(str, start))}\n{' '.join(map(str, targets))}\n"
    r = subprocess.run([BIN, *ARGS], input=inp, capture_output=True, text=True, timeout=TIMEOUT_S)
    if r.returncode != 0:
        raise RuntimeError(f"solver exit {r.returncode}: {r.stderr[-500:]}")
    prog = []
    for line in r.stdout.splitlines():
        op, i, j, d = line.split()
        prog.append([op, int(i), int(j), int(d)])
    return prog
