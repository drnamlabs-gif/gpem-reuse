# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""E1: reuse in Fisher's geometric model.

k sites, each needs a phenotype z_i in R^n close to its target t_i.
  local : genotype (z_1..z_k), a mutation perturbs one site
  reuse : genotype m, z_i = m for every site, a mutation perturbs all k sites at once
Error E = sum_i ||z_i - t_i||^2.  Identity: reuse error = k||m - tbar||^2 + k D,
D = (1/k) sum_i ||t_i - tbar||^2 (target dispersion).  Targets t_i = sqrt(rho) c + sqrt(1-rho) u_i.
Adaptive walk: (1+1) acceptance, isotropic Gaussian step, 1/5 success rule.
Writes results/fisher.json.
"""
import json, os, sys
import numpy as np

def walk(target_fn, x0, budget, sigma0, rng, record):
    x, e = x0.copy(), target_fn(x0)
    sigma, succ, out = sigma0, 0, {}
    for t in range(1, budget + 1):
        y = x + sigma * rng.standard_normal(x.shape)
        ey = target_fn(y)
        if ey <= e:
            x, e, succ = y, ey, succ + 1
        if t % 20 == 0:
            sigma *= 1.5 if succ / 20 > 0.2 else 0.82
            succ = 0
        if t in record:
            out[t] = e
    return out

def run(k, n, rho, budgets, seed):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(n)
    u = rng.standard_normal((k, n))
    T = np.sqrt(rho) * c + np.sqrt(1 - rho) * u          # targets
    tbar = T.mean(0)
    D = ((T - tbar) ** 2).sum(1).mean()
    z0 = np.zeros((k, n))
    rec = set(budgets)
    # reuse: one vector m used at all k sites
    er = walk(lambda m: ((m - T) ** 2).sum(), z0[0], max(budgets), 0.3, rng, rec)
    # local: each mutation hits one random site; equivalent to per-site walks with budget split
    el = {B: 0.0 for B in budgets}
    site_hits = rng.multinomial(max(budgets), [1 / k] * k)
    for i in range(k):
        bi = site_hits[i]
        recs = {B: int(round(B * bi / max(budgets))) for B in budgets}
        r = walk(lambda z: ((z - T[i]) ** 2).sum(), z0[i], max(1, bi), 0.3, rng, set(v for v in recs.values() if v > 0))
        for B in budgets:
            v = recs[B]
            el[B] += r.get(v, ((z0[i] - T[i]) ** 2).sum()) if v > 0 else ((z0[i] - T[i]) ** 2).sum()
    return {"D": D, "floor": k * D, "reuse": {B: er[B] for B in budgets}, "local": el}

if __name__ == "__main__":
    k, n = 4, 10
    budgets = [50, 100, 200, 400, 800, 1600, 3200]
    rhos = [1.0, 0.999, 0.99, 0.97, 0.9, 0.8, 0.6, 0.4, 0.2, 0.0]
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    res = []
    for rho in rhos:
        for s in range(seeds):
            r = run(k, n, rho, budgets, 1000 + s)
            res.append({"rho": rho, "seed": s, **r})
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/fisher.json", "w"))
    print("rho   " + "  ".join(f"B={B:5d}" for B in budgets) + "   (log10 local/reuse error; >0 = reuse wins)")
    for rho in rhos:
        rows = [x for x in res if x["rho"] == rho]
        vals = [np.mean([np.log10(max(x["local"][B], 1e-12) / max(x["reuse"][B], 1e-12)) for x in rows]) for B in budgets]
        print(f"{rho:4.2f}  " + "  ".join(f"{v:7.2f}" for v in vals))
