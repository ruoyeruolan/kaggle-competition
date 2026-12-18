"""Run a solver module over a puzzle set, validate every program, write a submission CSV.

Usage: python src/run_solver.py <module_in_src> <scored|practice> <out.csv> [--procs N] [--ids id1,id2]
A solver module must define solve(row: dict) -> list[[op, i, j, d]]; row has the CSV columns (strings).
Invalid or crashing programs fall back to the sample-submission program for that id, and are reported.
"""
import argparse, csv, importlib, json, os, sys, time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from validate import check_program  # noqa: E402

SETS = {"scored": "data/raw/puzzles.csv", "practice": "data/raw/practice_puzzles.csv"}
FALLBACK = {"scored": "data/raw/sample_submission.csv", "practice": None}
_mod = None


def _init(name):
    global _mod
    _mod = importlib.import_module(name)


def _one(row):
    t0 = time.time()
    try:
        prog = _mod.solve(row)
        n = check_program(prog, json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"]))
        return row["id"], prog, n, None, time.time() - t0
    except Exception as e:  # report, never swallow
        return row["id"], None, None, f"{type(e).__name__}: {e}", time.time() - t0


MEMORY_CAP_HELP = "run under bin/capped <MemoryMax> ... (e.g. bin/capped 4G ../.venv/bin/python -I src/run_solver.py ...)"


def memory_cap_bytes():
    """Return this process's cgroup memory.max in bytes, or None when uncapped."""
    try:
        rel = next(l.split("::", 1)[1].strip() for l in open("/proc/self/cgroup") if l.startswith("0::"))
        raw = open(f"/sys/fs/cgroup{rel}/memory.max").read().strip()
    except (OSError, StopIteration) as e:
        raise SystemExit(f"cannot read cgroup memory limit ({e}); {MEMORY_CAP_HELP}")
    return None if raw == "max" else int(raw)


def main():
    cap = memory_cap_bytes()
    if cap is None:
        raise SystemExit(f"refusing to run without a memory cap: {MEMORY_CAP_HELP}")
    print(f"memory cap {cap / 2**30:.1f} GiB")
    ap = argparse.ArgumentParser()
    ap.add_argument("module"); ap.add_argument("set", choices=SETS); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--ids", default="")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(ROOT, SETS[a.set]))))
    if a.ids:
        keep = set(a.ids.split(",")); rows = [r for r in rows if r["id"] in keep]
    fb = {}
    if FALLBACK[a.set]:
        fb = {r["id"]: json.loads(r["program"]) for r in csv.DictReader(open(os.path.join(ROOT, FALLBACK[a.set])))}
    with Pool(a.procs, initializer=_init, initargs=(a.module,)) as pool:
        res = pool.map(_one, rows, chunksize=1)
    total, bad, slow = 0, [], 0.0
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid, prog, n, err, dt in res:
            slow = max(slow, dt)
            if err:
                bad.append((pid, err))
                if pid not in fb:
                    continue
                prog = fb[pid]
            total += len(prog)
            w.writerow([pid, json.dumps(prog, separators=(",", ":"))])
    for pid, err in bad[:10]:
        print("FAIL", pid, err)
    print(f"module={a.module} set={a.set} puzzles={len(rows)} failures={len(bad)} total={total} max_sec_per_puzzle={slow:.1f}")


if __name__ == "__main__":
    main()
