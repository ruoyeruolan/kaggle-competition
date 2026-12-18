"""Merge submission CSVs: per puzzle keep the shortest program that validates. Writes subs/best.csv.

Usage: python src/merge_best.py [--set scored|practice] [csv ...]   (default: all subs/*.csv for scored)
"""
import argparse, csv, glob, json, os, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from validate import check_program  # noqa: E402

SETS = {"scored": "data/raw/puzzles.csv", "practice": "data/raw/practice_puzzles.csv"}

ap = argparse.ArgumentParser(); ap.add_argument("--set", default="scored", choices=SETS); ap.add_argument("files", nargs="*")
a = ap.parse_args()
out = os.path.join(ROOT, "subs", "best.csv" if a.set == "scored" else "best_practice.csv")
files = a.files or [f for f in glob.glob(os.path.join(ROOT, "subs", "*.csv")) if os.path.abspath(f) != out
                    and "practice" not in os.path.basename(f)]
P = {r["id"]: r for r in csv.DictReader(open(os.path.join(ROOT, SETS[a.set])))}
best, src = {}, {}
for fn in files + ([out] if os.path.exists(out) else []):
    for r in csv.DictReader(open(fn)):
        p = P.get(r["id"])
        if p is None:
            continue
        prog = json.loads(r["program"])
        if r["id"] in best and len(prog) >= len(best[r["id"]]):
            continue
        try:
            check_program(prog, json.loads(p["starting_values"]), json.loads(p["targets"]), int(p["value_limit"]))
        except ValueError:
            continue
        best[r["id"]] = prog; src[r["id"]] = os.path.basename(fn)
missing = set(P) - set(best)
if missing:
    raise SystemExit(f"missing valid programs for {len(missing)} ids, not writing")
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "program"])
    for pid in sorted(best):
        w.writerow([pid, json.dumps(best[pid], separators=(",", ":"))])
print("total", sum(map(len, best.values())), "->", out)
print("wins by source:", Counter(src.values()).most_common())
