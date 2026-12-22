# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Fixed pool of block functions g(a,b): 7-node trees over {+,-,*} that are
(i) irreducible: not equal (up to a linear rescaling) to any tree of <= 5 nodes,
(ii) free of linear parts, (iii) pairwise weakly correlated.
pool[0] is the shared block; pool[1..3] are the block-specific ones."""
import numpy as np
from itertools import product

OPS = {"+": np.add, "-": np.subtract, "*": np.multiply}

def trees(Z, max_nodes):
    a, b = Z[:, 0], Z[:, 1]
    by = {1: [("a", a), ("b", b)]}
    for n in range(3, max_nodes + 1, 2):
        out = []
        for nl in range(1, n - 1, 2):
            nr = n - 1 - nl
            for (el, vl), (er, vr) in product(by.get(nl, []), by.get(nr, [])):
                for o, f in OPS.items():
                    out.append((f"({el}{o}{er})", f(vl, vr)))
        by[n] = out
    return by

def corr(u, v):
    if u.var() < 1e-9 or v.var() < 1e-9:
        return 1.0 if (u.var() < 1e-9 and v.var() < 1e-9) else 0.0
    return abs(np.corrcoef(u, v)[0, 1])

def build_pool(n=4, seed=7):
    Z = np.random.default_rng(0).uniform(-1, 1, (4000, 2))
    by = trees(Z, 7)
    small = [v for k in (1, 3, 5) for _, v in by[k] if v.var() > 1e-9]
    a, b = Z[:, 0], Z[:, 1]
    cands, seen = [], []
    for e, v in by[7]:
        if v.var() < 1e-3 or max(corr(v, a), corr(v, b)) > 0.05:
            continue
        if any(corr(v, s) > 0.99 for s in small):
            continue
        if any(corr(v, s) > 0.999 for s in seen):
            continue
        seen.append(v); cands.append((e, v))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cands))
    pool = []
    for i in order:
        e, v = cands[i]
        if all(corr(v, w) < 0.3 for _, w in pool):
            pool.append((e, v))
        if len(pool) == n:
            break
    return pool, len(cands)

if __name__ == "__main__":
    P, nc = build_pool()
    print("irreducible 7-node candidates:", nc)
    for e, v in P:
        print(e, "var", round(v.var(), 3))
    print(np.round(np.corrcoef([v for _, v in P]), 2))
