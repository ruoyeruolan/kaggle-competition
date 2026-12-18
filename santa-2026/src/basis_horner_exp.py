"""Experiment driver for the basis_horner Rust core: batch-run a puzzle set, report per-family totals.

Usage: python -I src/basis_horner_exp.py <practice|scored> [--threads 4] [--ids a,b] [--save out.csv] [key=value ...]
"""
import argparse, collections, csv, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from basis_horner import BIN, to_line, parse_out  # noqa: E402
from validate import check_program  # noqa: E402

SETS = {"scored": "data/raw/puzzles.csv", "practice": "data/raw/practice_puzzles.csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set", choices=SETS); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ids", default=""); ap.add_argument("--save", default="")
    ap.add_argument("params", nargs="*")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(ROOT, SETS[a.set]))))
    if a.ids:
        keep = set(a.ids.split(",")); rows = [r for r in rows if r["id"] in keep]
    t0 = time.time()
    out = subprocess.run([BIN, str(a.threads), *a.params], input="\n".join(to_line(r) for r in rows) + "\n",
                         capture_output=True, text=True, check=True).stdout
    dt = time.time() - t0
    progs = dict(parse_out(l) for l in out.splitlines() if l.strip())
    fam = collections.defaultdict(list)
    total = 0
    for r in rows:
        p = progs[r["id"]]
        n = check_program(p, json.loads(r["starting_values"]), json.loads(r["targets"]), int(r["value_limit"]))
        total += n
        fam[r.get("family", "all")].append(n)
    print(f"total={total} puzzles={len(rows)} secs={dt:.1f} params={a.params}")
    print("  " + "  ".join(f"{k}:{sum(v)/len(v):.1f}" for k, v in sorted(fam.items())))
    if a.save:
        with open(a.save, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "program"])
            for r in rows:
                w.writerow([r["id"], json.dumps(progs[r["id"]], separators=(",", ":"))])


if __name__ == "__main__":
    main()
