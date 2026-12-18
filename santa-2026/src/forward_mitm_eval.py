"""Per-family ops/puzzle for a practice submission, optionally compared with another submission."""
import csv, json, sys, collections

def load(path):
    return {r["id"]: len(json.loads(r["program"])) for r in csv.DictReader(open(path))}

def main():
    P = {r["id"]: r for r in csv.DictReader(open("data/raw/practice_puzzles.csv"))}
    subs = [load(p) for p in sys.argv[1:]]
    fam = collections.defaultdict(lambda: [[] for _ in subs])
    for pid, r in P.items():
        for k, s in enumerate(subs):
            if pid in s:
                fam[r["family"]][k].append(s[pid])
    for f, lists in sorted(fam.items()):
        print(f"{f:15s}", "  ".join(f"{sum(l)/max(1,len(l)):7.1f} (n={len(l)})" for l in lists))
    print("total          ", "  ".join(f"{sum(s.values()):7d}" for s in subs))

main()
