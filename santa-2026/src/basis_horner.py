"""basis_horner solver: thin wrapper around the Rust core in rust/basis_horner (see notes/basis_horner.md).

solve(row) runs the Rust binary on one puzzle, validates the program, and falls back to greedy if it is
not strictly better (never worse than src/greedy.py).
"""
import json, os, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "basis_horner", "target", "release", "basis_horner")
PARAMS = []  # key=value overrides for the Rust core
OPS = {"+", "-", "*", "/"}


def to_line(row):
    s = ",".join(str(v) for v in json.loads(row["starting_values"]))
    t = ",".join(str(v) for v in json.loads(row["targets"]))
    return f"{row['id']};{int(row['value_limit'])};{s};{t}"


def parse_out(line):
    pid, _cost, body = line.split(";", 2)
    prog = []
    for ins in body.split("|") if body else []:
        op, i, j, d = ins.split()
        if op not in OPS:
            raise ValueError(f"bad op {op!r} from rust core")
        prog.append([op, int(i), int(j), int(d)])
    return pid, prog


def solve(row):
    from validate import check_program
    out = subprocess.run([BIN, "1", *PARAMS], input=to_line(row) + "\n", capture_output=True, text=True, check=True).stdout
    _, prog = parse_out(out.strip())
    start, targets, lim = json.loads(row["starting_values"]), json.loads(row["targets"]), int(row["value_limit"])
    check_program(prog, start, targets, lim)
    if os.environ.get("BASIS_HORNER_NO_GREEDY") != "1":
        import greedy
        g = greedy.solve(row)
        try:
            check_program(g, start, targets, lim)
            if len(g) < len(prog):
                return g
        except ValueError:
            pass
    return prog
