"""Program post-optimizer: shrink any valid submission while keeping every program valid.

CLI:  python -I src/postopt.py <in.csv> <out.csv> [--procs N] [--budget SEC] [--ids a,b]
      (the puzzle set is chosen from the ids: scored_* -> puzzles.csv, practice_* -> practice_puzzles.csv)
Harness: solve(row) = greedy baseline followed by the post-optimizer.

The search core is the Rust crate rust/postopt (built into build/postopt/target). Each Rust process
gets a chunk of puzzles as plain text on stdin and returns programs on stdout. Every returned program
is re-validated with validate.check_program; the input program is kept unless the result is valid and
strictly shorter.
"""
import argparse, csv, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from validate import check_program, MAX_CELL_BYTES  # noqa: E402

CRATE = os.path.join(ROOT, "rust", "postopt")
TARGET_DIR = os.path.join(ROOT, "build", "postopt", "target")
BINARY = os.path.join(TARGET_DIR, "release", "postopt")
PUZZLE_FILES = {"scored": "data/raw/puzzles.csv", "practice": "data/raw/practice_puzzles.csv"}
DEFAULT_BUDGET = 3.0  # seconds of search per puzzle (fixed budget mode)
DEFAULT_PER_OP = 0.018  # seconds of search per input instruction (proportional mode, the default)
MIN_BUDGET, MAX_BUDGET = 0.3, 15.0  # clamp of the per-puzzle budget in proportional mode
OPS = "+-*/"


def ensure_binary():
    if os.path.exists(BINARY):
        return
    env = dict(os.environ, CARGO_TARGET_DIR=TARGET_DIR)
    subprocess.run(["cargo", "build", "--release", "--quiet"], cwd=CRATE, env=env, check=True)


def load_puzzles(ids):
    sets = {i.split("_")[0] for i in ids}
    P = {}
    for s in sets:
        for r in csv.DictReader(open(os.path.join(ROOT, PUZZLE_FILES[s]))):
            P[r["id"]] = r
    return P


def puzzle_budget(prog, budget, per_op):
    if per_op > 0:
        return min(MAX_BUDGET, max(MIN_BUDGET, per_op * len(prog)))
    return budget


def encode(pid, row, prog, budget):
    start = json.loads(row["starting_values"]); targets = json.loads(row["targets"])
    out = [f"P {pid} {len(start)} {len(targets)} {len(prog)} {int(row['value_limit'])} {budget:.3f}",
           " ".join(map(str, start)), " ".join(map(str, targets))]
    out += [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    return "\n".join(out)


def decode(text):
    res, toks = {}, text.split("\n")
    k = 0
    while k < len(toks):
        line = toks[k].strip(); k += 1
        if not line:
            continue
        tag, pid, n = line.split()
        if tag != "R":
            raise ValueError(f"bad rust output line: {line!r}")
        prog = []
        for _ in range(int(n)):
            op, i, j, d = toks[k].split(); k += 1
            if op not in OPS:
                raise ValueError(f"bad op in rust output: {op!r}")
            prog.append([op, int(i), int(j), int(d)])
        res[pid] = prog
    return res


def run_rust(items, budget, per_op=0.0, log=None):
    """items: list of (pid, row, prog). Returns {pid: prog} (unvalidated)."""
    ensure_binary()
    payload = "\n".join(encode(pid, row, prog, puzzle_budget(prog, budget, per_op)) for pid, row, prog in items) + "\n"
    r = subprocess.run([BINARY, str(budget)], input=payload, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"postopt binary failed ({r.returncode}): {r.stderr[-2000:]}")
    if log is not None:
        log.write(r.stderr)
    return decode(r.stdout)


def pick_valid(row, old, new):
    """Return the shorter of old/new among the valid ones (old is assumed valid)."""
    if new is None or len(new) >= len(old):
        return old
    start = json.loads(row["starting_values"]); targets = json.loads(row["targets"])
    try:
        check_program(new, start, targets, int(row["value_limit"]))
    except ValueError as e:
        print(f"WARN {row['id']}: optimized program invalid ({e}); keeping input", file=sys.stderr)
        return old
    if len(json.dumps(new, separators=(",", ":")).encode()) > MAX_CELL_BYTES:
        return old
    return new


def optimize_rows(rows_progs, budget=DEFAULT_BUDGET, procs=4, chunk=8, log=None, per_op=0.0):
    """rows_progs: list of (row, prog). Returns list of programs in the same order."""
    items = sorted(((row["id"], row, prog) for row, prog in rows_progs), key=lambda t: -len(t[2]))  # longest first
    chunks = [items[k:k + chunk] for k in range(0, len(items), chunk)]
    out = {}
    with ThreadPoolExecutor(procs) as ex:
        for res in ex.map(lambda c: run_rust(c, budget, per_op, log), chunks):
            out.update(res)
    return [pick_valid(row, prog, out.get(row["id"])) for row, prog in rows_progs]


def solve(row):
    import greedy
    prog = greedy.solve(row)
    per_op = float(os.environ.get("POSTOPT_PER_OP", DEFAULT_PER_OP))
    return optimize_rows([(row, prog)], procs=1, per_op=per_op)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget", type=float, default=DEFAULT_BUDGET, help="fixed seconds per puzzle (with --per-op 0)")
    ap.add_argument("--per-op", type=float, default=DEFAULT_PER_OP, help="seconds per input instruction (0 = fixed budget)")
    ap.add_argument("--ids", default="")
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    sub = list(csv.DictReader(open(a.inp)))
    P = load_puzzles([r["id"] for r in sub])
    keep = set(a.ids.split(",")) if a.ids else None
    todo = [(P[r["id"]], json.loads(r["program"])) for r in sub if keep is None or r["id"] in keep]
    for row, prog in todo:  # input must be valid
        check_program(prog, json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"]))
    t0 = time.time()
    log = open(a.log, "w") if a.log else None
    new = dict(zip([row["id"] for row, _ in todo], optimize_rows(todo, a.budget, a.procs, log=log, per_op=a.per_op)))
    before = sum(len(p) for _, p in todo); after = sum(len(p) for p in new.values())
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for r in sub:
            prog = new.get(r["id"], json.loads(r["program"]))
            w.writerow([r["id"], json.dumps(prog, separators=(",", ":"))])
    print(f"postopt puzzles={len(todo)} before={before} after={after} "
          f"({100 * (before - after) / max(1, before):.2f}% less) secs={time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
