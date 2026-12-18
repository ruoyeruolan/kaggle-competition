"""Replay a submission against puzzles.csv using the Santa 2026 calculator rules and report the score."""
import csv, json, sys

MAX_INSTR = 4096
MAX_CELL_BYTES = 131072
N_REG = 48


def check_program(prog, start, targets, limit):
    if len(prog) > MAX_INSTR:
        raise ValueError(f"too many instructions: {len(prog)}")
    reg = [None] * N_REG
    for i, v in enumerate(start):
        reg[i] = v
    need = set(targets) - set(start)
    for k, ins in enumerate(prog):
        op, i, j, d = ins
        if op not in "+-*/" or not all(isinstance(x, int) and 0 <= x < N_REG for x in (i, j, d)):
            raise ValueError(f"step {k}: malformed {ins}")
        a, b = reg[i], reg[j]
        if a is None or b is None:
            raise ValueError(f"step {k}: undefined source {ins}")
        if op == "+": v = a + b
        elif op == "*": v = a * b
        elif op == "-":
            if a <= b: raise ValueError(f"step {k}: non-positive subtraction")
            v = a - b
        else:
            if a % b: raise ValueError(f"step {k}: inexact division")
            v = a // b
        if v > limit:
            raise ValueError(f"step {k}: {v} exceeds value_limit {limit}")
        reg[d] = v
        need.discard(v)
    if need:
        raise ValueError(f"{len(need)} targets not produced")
    return len(prog)


def main(puzzles_path, sub_path):
    P = {r["id"]: r for r in csv.DictReader(open(puzzles_path))}
    rows = list(csv.DictReader(open(sub_path)))
    ids = [r["id"] for r in rows]
    if sorted(ids) != sorted(P) or len(set(ids)) != len(ids):
        raise SystemExit("id set mismatch")
    total = 0
    for r in rows:
        if len(r["program"].encode()) > MAX_CELL_BYTES:
            raise SystemExit(f"{r['id']}: cell too large")
        p = P[r["id"]]
        try:
            total += check_program(json.loads(r["program"]), json.loads(p["starting_values"]),
                                   json.loads(p["targets"]), int(p["value_limit"]))
        except ValueError as e:
            raise SystemExit(f"{r['id']}: INVALID {e}")
    print("VALID score", total)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
