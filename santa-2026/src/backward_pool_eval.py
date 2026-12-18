"""Per-family ops/puzzle of a practice submission (optionally compared with another)."""
import csv, json, sys, collections
P = {r["id"]: r for r in csv.DictReader(open("data/raw/practice_puzzles.csv"))}
def load(f):
    return {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(open(f))}
subs = [load(f) for f in sys.argv[1:]]
ids = sorted(set.intersection(*[set(s) for s in subs]))
fam = collections.defaultdict(list)
for i in ids: fam[P[i]["family"]].append(i)
for f, L in sorted(fam.items()):
    nt = sum(len(json.loads(P[i]["targets"])) for i in L)
    print(f"{f:15s} n={len(L):3d} " + "  ".join(f"{sum(s[i] for i in L)/len(L):7.1f} ({sum(s[i] for i in L)/nt:.2f}/t)" for s in subs))
print("TOTAL", "  ".join(str(sum(s[i] for i in ids)) for s in subs))
