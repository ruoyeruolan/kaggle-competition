"""Dead-instruction elimination for straight-line programs (shared by forward_mitm modules).

An instruction is live if it first produces a still-uncovered target, or if a later live
instruction reads the register value it wrote. Registers are re-simulated so dropping
instructions never changes which value a kept instruction reads.
"""


def eliminate_dead(prog, start, targets):
    """Return prog with dead instructions removed (iterated to a fixed point)."""
    tset = set(targets)
    while True:
        n = len(prog)
        # forward pass: producer of each register value read by each instruction
        writer = {}  # register -> instruction index currently held (None = start value)
        reads = []
        covered = set(v for v in start if v in tset)
        need = [False] * n
        reg = list(start) + [None] * (48 - len(start))
        for k, (op, i, j, d) in enumerate(prog):
            reads.append((writer.get(i), writer.get(j)))
            a, b = reg[i], reg[j]
            v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
            reg[d] = v
            writer[d] = k
            if v in tset and v not in covered:
                covered.add(v)
                need[k] = True
        for k in range(n - 1, -1, -1):
            if need[k]:
                for w in reads[k]:
                    if w is not None:
                        need[w] = True
        if all(need):
            return prog
        prog = [ins for k, ins in enumerate(prog) if need[k]]
