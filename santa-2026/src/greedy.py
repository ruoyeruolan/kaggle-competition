"""Quick greedy baseline: build each target by shallow recursive decomposition over live register values."""
import csv, json, sys
from functools import lru_cache
from multiprocessing import Pool

N_REG = 48
DEPTH = 2


def est(x):
    # crude upper-bound-ish estimate for building x from scratch (binary method from 1)
    return x.bit_length() + bin(x).count("1") - 1


def solve(row):
    start = json.loads(row["starting_values"]); targets = json.loads(row["targets"]); limit = int(row["value_limit"])
    reg = [None] * N_REG; where = {}; clock = [0]; last = [0] * N_REG
    for i, v in enumerate(start):
        reg[i] = v; where.setdefault(v, i); last[i] = 0
    prog = []

    def touch(r): clock[0] += 1; last[r] = clock[0]

    def write(op, x, y, v, protect):
        i, j = where[x], where[y]
        touch(i); touch(j)
        free = [r for r in range(N_REG) if reg[r] is None]
        d = free[0] if free else min((r for r in range(N_REG) if reg[r] not in protect), key=lambda r: last[r])
        if reg[d] is not None and where.get(reg[d]) == d: del where[reg[d]]
        reg[d] = v; where[v] = d; touch(d); prog.append([op, i, j, d])

    def options(x, S):
        # yield (op, left, right) with left op right == x, using at least one value in S
        for a in S:
            if a < x:
                yield ("+", a, x - a)
                q, r = divmod(x, a)
                if q >= 2 and a >= 2:
                    if r == 0: yield ("*", a, q)
                    else: yield ("+*", (a, q), r)
                    if (q + 1) * a <= limit: yield ("-*", (a, q + 1), a - r)
            if x + a in S: yield ("-", x + a, a)
            if a > 1 and x * a in S: yield ("/", x * a, a)
        if x % 2 == 0: yield ("+", x // 2, x // 2)

    def cost(x, S, depth):
        if x in S: return 0
        if depth == 0 or x <= 0: return est(x) if x > 0 else 10**9
        best = est(x)
        for op, l, r in options(x, S):
            if op in ("+*", "-*"):
                (a, q) = l
                c = 2 + cost(q, S, depth - 1) + cost(r, S, depth - 1)
            else:
                c = 1 + cost(l, S, depth - 1) + cost(r, S, depth - 1)
            best = min(best, c)
        return best

    def build(x, protect):
        if x in where: return
        S = frozenset(where)
        best = None
        for op, l, r in options(x, S):
            if op in ("+*", "-*"):
                a, q = l; c = 2 + cost(q, S, DEPTH - 1) + cost(r, S, DEPTH - 1)
            else:
                c = 1 + cost(l, S, DEPTH - 1) + cost(r, S, DEPTH - 1)
            if best is None or c < best[0]: best = (c, op, l, r)
        if best is None or best[0] >= est(x) + 2:
            # fallback: binary method from 1
            if 1 not in where:
                v0 = next(iter(where)); write("/", v0, v0, 1, protect)
            acc = 1
            for bit in bin(x)[3:]:
                write("+", acc, acc, acc * 2, protect | {acc}); acc *= 2
                if bit == "1": write("+", acc, 1, acc + 1, protect | {acc}); acc += 1
            return
        _, op, l, r = best
        if op in ("+*", "-*"):
            a, q = l; p = a * q
            build(q, protect | {a, x}); build(r, protect | {a, q, x})
            write("*", a, q, p, protect | {r}); write("+" if op == "+*" else "-", p, r, x, protect)
        else:
            build(l, protect | {x}); build(r, protect | {l, x}); write(op, l, r, x, protect)

    for t in targets:
        build(t, frozenset())
    return prog


if __name__ == "__main__":
    rows = list(csv.DictReader(open(sys.argv[1])))
    with Pool(22) as pool:
        res = list(zip([r["id"] for r in rows], pool.map(solve, rows, chunksize=4)))
    w = csv.writer(open(sys.argv[2], "w", newline=""))
    w.writerow(["id", "program"])
    for i, p in res: w.writerow([i, json.dumps(p, separators=(",", ":"))])
    print("total", sum(len(p) for _, p in res))
