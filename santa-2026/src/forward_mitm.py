"""Forward closure + meet-in-the-middle solver (Rust core at rust/forward_mitm).

solve(row) pipes the puzzle to the release binary and parses "op i j d" lines back.
Set FORWARD_MITM_PARAMS="key=value ..." to pass tuning parameters to the binary.
"""
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARY = os.path.join(ROOT, "build", "forward_mitm", "target", "release", "forward_mitm")
TIMEOUT_SEC = 600


def solve(row):
    start = json.loads(row["starting_values"])
    targets = json.loads(row["targets"])
    limit = int(row["value_limit"])
    params = os.environ.get("FORWARD_MITM_PARAMS", "")
    text = f"{limit}\n{' '.join(map(str, start))}\n{' '.join(map(str, targets))}\n{params}\n"
    res = subprocess.run([BINARY], input=text, capture_output=True, text=True, timeout=TIMEOUT_SEC)
    if res.returncode != 0:
        raise RuntimeError(f"solver exited {res.returncode}: {res.stderr[-500:]}")
    prog = []
    for line in res.stdout.splitlines():
        op, i, j, d = line.split()
        prog.append([op, int(i), int(j), int(d)])
    return prog
