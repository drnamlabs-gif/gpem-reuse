# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""E2/E3: tree GP with and without one ADF on an additive target with a similarity dial.

Target: y = sum_{i=0}^{k-1} g_i(x_{3i}, x_{3i+1}, x_{3i+2}), k = 4 blocks of 3 inputs.
Every block function is an irreducible 7-node quadratic with no linear part.
Dial m = number of blocks that use the shared function G0 = (a*b)-(c*c); the other k-m blocks use
DISTINCT = [(c*a)+(b*b), (a+b)*(a+c), (a-b)*(c-a)].  m = 4: one module fits every block;
m = 1: every block is different.  Block difficulty is the same at every m.
Arms (same population, generations, evaluations, total node cap):
  plain : one tree over x0..x7
  adf   : ADF0(a0,a1,a2) branch + main tree that may call ADF0 (Koza 1994 style, fixed architecture)
Fitness: NMSE after linear scaling (Keijzer 2003) on 200 training points; test on 2000 points.
Run: python gp_reuse.py <arm> <m> <seed> [gens]
Output: one JSON line to results/gp/<arm>_<m>_<seed>.json with NMSE per generation, ADF call
count, and the mutation-effect probe (E3) on the final best program.
"""
import json, os, sys, time
import numpy as np

K, NVAR = 4, 12
FUN = {"+": 2, "-": 2, "*": 2}
POP, TOUR, PX, PM, ELITE = int(__import__("os").environ.get("POP", 1000)), 7, 0.9, 0.1, 1
CAP_TOTAL, CAP_ADF = 60, 20           # plain: main<=60 ; adf: adf<=20, main<=40
MAXD_INIT = 4

G0 = lambda a, b, c: a * b - c * c
DISTINCT = [lambda a, b, c: c * a + b * b, lambda a, b, c: (a + b) * (a + c), lambda a, b, c: (a - b) * (c - a)]

def block_fns(m):
    return [G0] * m + DISTINCT[:K - m]

def target(X, m):
    m = int(m)
    return sum(f(X[:, 3 * i], X[:, 3 * i + 1], X[:, 3 * i + 2]) for i, f in enumerate(block_fns(m)))

# ---------- trees as prefix lists ----------
def arity(t):
    return FUN.get(t, 3 if t == "A0" else 0)

def subtree_end(tr, i):
    need = 1
    while need:
        need += arity(tr[i]) - 1
        i += 1
    return i

def rand_tree(rng, depth, terms, funcs, full):
    if depth == 0 or (not full and rng.random() < 0.3):
        t = terms[rng.integers(len(terms))]
        return [round(float(rng.uniform(-1, 1)), 3)] if t == "C" else [t]
    f = funcs[rng.integers(len(funcs))]
    out = [f]
    for _ in range(arity(f)):
        out += rand_tree(rng, depth - 1, terms, funcs, full)
    return out

def depth(tr):
    best, stack = 0, []
    for t in tr:
        d = (stack.pop() if stack else 0)
        best = max(best, d)
        stack += [d + 1] * arity(t)
    return best

def evaluate(tr, env, adf=None):
    pos = 0
    def rec():
        nonlocal pos
        t = tr[pos]; pos += 1
        if isinstance(t, float):
            return np.full(env["n"], t)
        if t == "A0":
            u, v, w = rec(), rec(), rec()
            return evaluate(adf, {"n": env["n"], "a0": u, "a1": v, "a2": w})
        if t in FUN:
            u, v = rec(), rec()
            return u + v if t == "+" else (u - v if t == "-" else u * v)
        return env[t]
    return rec()

def nmse(p, y):
    if not np.all(np.isfinite(p)):
        return 1.0
    vp = p.var()
    if vp < 1e-12:
        return 1.0
    b = np.cov(p, y, bias=True)[0, 1] / vp
    a = y.mean() - b * p.mean()
    return float(min(1.0, ((a + b * p - y) ** 2).mean() / y.var()))

class Arm:
    def __init__(self, name):
        self.name = name
        xs = [f"x{j}" for j in range(NVAR)]
        self.main_terms = xs + ["C"]
        self.main_funcs = list(FUN) + (["A0"] if name == "adf" else [])
        self.adf_terms = ["a0", "a1", "a2", "C"]
        self.caps = {"main": CAP_TOTAL - (CAP_ADF if name == "adf" else 0), "adf": CAP_ADF}

    def branches(self):
        return ["main", "adf"] if self.name == "adf" else ["main"]

    def new_branch(self, rng, br, d, full):
        if br == "adf":
            return rand_tree(rng, d, self.adf_terms, list(FUN), full)
        return rand_tree(rng, d, self.main_terms, self.main_funcs, full)

    def predict(self, ind, env):
        return evaluate(ind["main"], env, ind.get("adf"))

def fitness(arm, ind, env, y):
    return nmse(arm.predict(ind, env), y)

def mutate_branch(arm, rng, tr, br):
    i = int(rng.integers(len(tr)))
    j = subtree_end(tr, i)
    new = tr[:i] + arm.new_branch(rng, br, int(rng.integers(0, 4)), False) + tr[j:]
    return new if len(new) <= arm.caps[br] and depth(new) <= 10 else tr

def cross_branch(arm, rng, t1, t2, br):
    i = int(rng.integers(len(t1))); j = subtree_end(t1, i)
    p = int(rng.integers(len(t2))); q = subtree_end(t2, p)
    new = t1[:i] + t2[p:q] + t1[j:]
    return new if len(new) <= arm.caps[br] and depth(new) <= 10 else t1

def pick_branch(arm, rng, ind):
    brs = arm.branches()
    w = np.array([len(ind[b]) for b in brs], float)
    return brs[int(rng.choice(len(brs), p=w / w.sum()))]

def count_calls(ind):
    return sum(1 for t in ind["main"] if t == "A0")

def probe(arm, rng, ind, env, y, n=300):
    """E3: distribution of fitness effects of single subtree mutations, per branch."""
    f0 = fitness(arm, ind, env, y)
    out = {}
    for br in arm.branches():
        d = []
        for _ in range(n):
            new = dict(ind); new[br] = mutate_branch(arm, rng, ind[br], br)
            if new[br] == ind[br]:
                continue
            d.append(fitness(arm, new, env, y) - f0)   # <0 = beneficial (NMSE falls)
        d = np.array(d)
        out[br] = {"n": int(len(d)), "p_benef": float((d < -1e-9).mean()) if len(d) else None,
                   "p_neutral": float((np.abs(d) <= 1e-9).mean()) if len(d) else None,
                   "median_abs": float(np.median(np.abs(d))) if len(d) else None,
                   "mean_abs_nonneutral": float(np.abs(d[np.abs(d) > 1e-9]).mean()) if (np.abs(d) > 1e-9).any() else None}
    return out

def run(arm_name, lam, seed, gens=100):
    rng = np.random.default_rng(seed)
    drng = np.random.default_rng(12345)          # same data for every run
    Xtr, Xte = drng.uniform(-1, 1, (500, NVAR)), drng.uniform(-1, 1, (2000, NVAR))
    ytr, yte = target(Xtr, lam), target(Xte, lam)
    etr = {"n": len(Xtr), **{f"x{j}": Xtr[:, j] for j in range(NVAR)}}
    ete = {"n": len(Xte), **{f"x{j}": Xte[:, j] for j in range(NVAR)}}
    arm = Arm(arm_name)
    pop = []
    for i in range(POP):                         # ramped half-and-half, depth 2..MAXD_INIT
        d, full = 2 + i % (MAXD_INIT - 1), bool(i % 2)
        ind = {}
        for br in arm.branches():
            t = arm.new_branch(rng, br, d if br == "main" else min(d, 3), full)
            while len(t) > arm.caps[br]:
                t = arm.new_branch(rng, br, d - 1, False)
            ind[br] = t
        pop.append(ind)
    fit = np.array([fitness(arm, p, etr, ytr) for p in pop])
    hist, evals, t0 = [], POP, time.time()
    for g in range(gens + 1):
        b = int(fit.argmin())
        hist.append({"g": g, "train": float(fit[b]), "test": fitness(arm, pop[b], ete, yte),
                     "calls": count_calls(pop[b]) if arm_name == "adf" else 0,
                     "size": sum(len(pop[b][x]) for x in arm.branches())})
        if g == gens:
            break
        new = [pop[b]]
        while len(new) < POP:
            def tour():
                c = rng.integers(POP, size=TOUR)
                return pop[int(c[fit[c].argmin()])]
            p1 = tour()
            br = pick_branch(arm, rng, p1)
            child = dict(p1)
            if rng.random() < PX:
                child[br] = cross_branch(arm, rng, p1[br], tour()[br], br)
            else:
                child[br] = mutate_branch(arm, rng, p1[br], br)
            new.append(child)
        pop = new
        fit = np.array([fitness(arm, p, etr, ytr) for p in pop]); evals += POP
    b = int(fit.argmin())
    return {"arm": arm_name, "m": lam, "seed": seed, "evals": evals, "secs": round(time.time() - t0, 1),
            "hist": hist, "best": {k: [str(t) for t in v] for k, v in pop[b].items()},
            "probe": probe(arm, np.random.default_rng(seed + 777), pop[b], etr, ytr)}

if __name__ == "__main__":
    arm_name, lam, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    gens = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    r = run(arm_name, lam, seed, gens)
    os.makedirs("results/gp", exist_ok=True)
    with open(f"results/gp/{arm_name}_{lam}_{seed}.json", "w") as f:
        json.dump(r, f)
    h = r["hist"][-1]
    print(arm_name, lam, seed, "train", round(h["train"], 4), "test", round(h["test"], 4), "calls", h["calls"], "secs", r["secs"])
