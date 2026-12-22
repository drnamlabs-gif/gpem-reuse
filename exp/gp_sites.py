# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""E2 (controlled): reuse vs local with the call sites fixed.

Prediction = sum_{i<K} T_i(x_{3i}, x_{3i+1}, x_{3i+2}).
  reuse : one tree T used at every site (T_i = T), a variation event changes all K sites
  local : K separate trees, a variation event changes one site
Same per-site node cap, same population, generations and evaluations. Target and data as in
gp_reuse.py (dial m = number of blocks that share G0).  The reuse arm cannot beat the floor
  F(m) = sum_i ||g_i - gbar||^2 / Var(y),  gbar = (1/K) sum_i g_i   (all sites see iid inputs),
which is the GP form of the identity in fisher_reuse.py.
Run: python gp_sites.py <arm> <m> <seed> [gens]
"""
import json, os, sys, time
import numpy as np
import gp_reuse as G

POP = int(os.environ.get("POP", 500))
TOUR, PX = 7, 0.9
CAP_SITE = 15
TERMS = ["a0", "a1", "a2", "C"]
FUNCS = list(G.FUN)

def site_envs(X):
    return [{"n": len(X), "a0": X[:, 3 * i], "a1": X[:, 3 * i + 1], "a2": X[:, 3 * i + 2]} for i in range(G.K)]

def predict(ind, envs):
    trees = ind if len(ind) == G.K else ind * G.K
    return sum(G.evaluate(t, e) for t, e in zip(trees, envs))

def new_tree(rng, d, full):
    t = G.rand_tree(rng, d, TERMS, FUNCS, full)
    while len(t) > CAP_SITE:
        t = G.rand_tree(rng, max(1, d - 1), TERMS, FUNCS, False)
    return t

def mutate(rng, t):
    i = int(rng.integers(len(t))); j = G.subtree_end(t, i)
    new = t[:i] + G.rand_tree(rng, int(rng.integers(0, 4)), TERMS, FUNCS, False) + t[j:]
    return new if len(new) <= CAP_SITE else t

def cross(rng, t1, t2):
    i = int(rng.integers(len(t1))); j = G.subtree_end(t1, i)
    p = int(rng.integers(len(t2))); q = G.subtree_end(t2, p)
    new = t1[:i] + t2[p:q] + t1[j:]
    return new if len(new) <= CAP_SITE else t1

def floor_nmse(m, n=200000):
    Z = np.random.default_rng(99).uniform(-1, 1, (n, 3))
    fs = [f(Z[:, 0], Z[:, 1], Z[:, 2]) for f in G.block_fns(m)]
    gbar = np.mean(fs, 0)
    X = np.random.default_rng(98).uniform(-1, 1, (n, G.NVAR))
    vy = G.target(X, m).var()
    # linear scaling can also absorb a constant offset, so remove the means
    return float(sum(((f - gbar) - (f - gbar).mean()).var() for f in fs) / vy)

def probe(rng, ind, envs, y, n=300):
    f0 = G.nmse(predict(ind, envs), y)
    d = []
    for _ in range(n):
        k = int(rng.integers(len(ind)))
        new = list(ind); new[k] = mutate(rng, ind[k])
        if new[k] == ind[k]:
            continue
        d.append(G.nmse(predict(new, envs), y) - f0)
    d = np.array(d)
    nz = np.abs(d) > 1e-9
    return {"n": int(len(d)), "p_benef": float((d < -1e-9).mean()), "p_neutral": float((~nz).mean()),
            "median_abs_nonneutral": float(np.median(np.abs(d[nz]))) if nz.any() else None}

def run(arm, m, seed, gens):
    rng = np.random.default_rng(seed)
    drng = np.random.default_rng(12345)
    Xtr, Xte = drng.uniform(-1, 1, (500, G.NVAR)), drng.uniform(-1, 1, (2000, G.NVAR))
    ytr, yte = G.target(Xtr, m), G.target(Xte, m)
    etr, ete = site_envs(Xtr), site_envs(Xte)
    ntrees = 1 if arm == "reuse" else G.K
    pop = [[new_tree(rng, 2 + (i + j) % 3, bool((i + j) % 2)) for j in range(ntrees)] for i in range(POP)]
    fit = np.array([G.nmse(predict(p, etr), ytr) for p in pop])
    hist, t0 = [], time.time()
    for g in range(gens + 1):
        b = int(fit.argmin())
        hist.append({"g": g, "train": float(fit[b]), "test": G.nmse(predict(pop[b], ete), yte)})
        if g == gens:
            break
        new = [pop[b]]
        while len(new) < POP:
            def tour():
                c = rng.integers(POP, size=TOUR)
                return pop[int(c[fit[c].argmin()])]
            p1 = tour(); k = int(rng.integers(ntrees))
            child = list(p1)
            child[k] = cross(rng, p1[k], tour()[k]) if rng.random() < PX else mutate(rng, p1[k])
            new.append(child)
        pop = new
        fit = np.array([G.nmse(predict(p, etr), ytr) for p in pop])
    b = int(fit.argmin())
    return {"arm": arm, "m": m, "seed": seed, "pop": POP, "gens": gens, "evals": POP * (gens + 1),
            "secs": round(time.time() - t0, 1), "floor": floor_nmse(m) if arm == "reuse" else 0.0,
            "hist": hist, "best": [" ".join(map(str, t)) for t in pop[b]],
            "probe": probe(np.random.default_rng(seed + 777), pop[b], etr, ytr)}

if __name__ == "__main__":
    arm, m, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    gens = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    r = run(arm, m, seed, gens)
    os.makedirs("results/sites", exist_ok=True)
    json.dump(r, open(f"results/sites/{arm}_{m}_{seed}.json", "w"))
    h = r["hist"]
    print(arm, m, seed, "test@25/50/100/end", [round(h[x]["test"], 4) for x in (25, 50, 100, -1)],
          "floor", round(r["floor"], 4), "secs", r["secs"])
