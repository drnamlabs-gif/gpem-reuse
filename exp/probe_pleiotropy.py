# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""E3: the same mutation applied at all k sites (pleiotropic, as in reuse) versus at one site.

For every final best program of the reuse arm (one tree T used at all K sites), draw subtree
mutations T -> T'. For each T' measure the change in training NMSE when
  all : every site uses T'          (what a module mutation does)
  one : one random site uses T', the other sites keep T   (what a local mutation does)
Prediction (Prop. 1): |effect_all| is about K times |effect_one| for small changes, and at the
reuse floor beneficial changes vanish for 'all' but not for 'one'.
Writes results/pleiotropy.json and prints a table.
"""
import glob, json
import numpy as np
import gp_reuse as G
import gp_sites as S

def parse(s):
    out = []
    for t in s.split():
        try:
            out.append(float(t))
        except ValueError:
            out.append(t)
    return out

drng = np.random.default_rng(12345)
Xtr = drng.uniform(-1, 1, (500, G.NVAR))
etr = S.site_envs(Xtr)
rows = []
for f in sorted(glob.glob("results/sites/reuse_*.json")):
    r = json.load(open(f))
    m, seed = r["m"], r["seed"]
    y = G.target(Xtr, m)
    T = parse(r["best"][0])
    base = [T] * G.K
    f0 = G.nmse(S.predict(base, etr), y)
    rng = np.random.default_rng(seed + 31)
    eall, eone = [], []
    for _ in range(400):
        T2 = S.mutate(rng, T)
        if T2 == T:
            continue
        eall.append(G.nmse(S.predict([T2] * G.K, etr), y) - f0)
        one = list(base); one[int(rng.integers(G.K))] = T2
        eone.append(G.nmse(S.predict(one, etr), y) - f0)
    eall, eone = np.array(eall), np.array(eone)
    nz = (np.abs(eall) > 1e-9) & (np.abs(eone) > 1e-9)
    rows.append({"m": m, "seed": seed, "nmse": f0, "n": int(len(eall)),
                 "p_benef_all": float((eall < -1e-9).mean()), "p_benef_one": float((eone < -1e-9).mean()),
                 "median_ratio_abs": float(np.median(np.abs(eall[nz]) / np.abs(eone[nz]))) if nz.any() else None})
json.dump(rows, open("results/pleiotropy.json", "w"))
print(" m  seeds  NMSE(T)   P(benef) all-sites  P(benef) one-site  median |all|/|one|")
for m in (4, 3, 2, 1):
    R = [x for x in rows if x["m"] == m]
    print(f" {m}  {len(R)}     {np.median([x['nmse'] for x in R]):.3f}     {np.median([x['p_benef_all'] for x in R]):.3f}"
          f"              {np.median([x['p_benef_one'] for x in R]):.3f}              {np.median([x['median_ratio_abs'] for x in R]):.2f}")
