# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Tables and figures for the reuse paper. Reads results/{fisher.json, sites/, gp/}; writes
results/summary.txt and ../paper/fig_*.pdf/png."""
import glob, json, os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "../paper"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
C_REUSE, C_LOCAL, C_FLOOR = "#2a6fdb", "#d1495b", "#555555"
lines = []
def say(s=""):
    print(s); lines.append(s)

def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]

# ---------------- E1 Fisher ----------------
F = json.load(open("results/fisher.json"))
budgets = sorted({int(b) for b in F[0]["reuse"]})
rhos = sorted({x["rho"] for x in F}, reverse=True)
say("E1 Fisher model, k=4, n=10, 5 seeds: mean log10(local error / reuse error) (>0 = reuse better)")
M = np.zeros((len(rhos), len(budgets)))
for i, r in enumerate(rhos):
    rows = [x for x in F if x["rho"] == r]
    for j, B in enumerate(budgets):
        M[i, j] = np.mean([np.log10(max(x["local"][str(B)], 1e-12) / max(x["reuse"][str(B)], 1e-12)) for x in rows])
    say(f"  rho={r:5.3f} " + " ".join(f"{v:6.2f}" for v in M[i]))

# ---------------- E2 controlled sites ----------------
S = load("results/sites/*.json")
ms = [4, 3, 2, 1]
gens = len(S[0]["hist"]) - 1
say("\nE2 controlled call sites (pop %d, %d generations, 5 seeds): final test NMSE, median [min,max]" % (S[0]["pop"], gens))
curves = {}
for m in ms:
    for arm in ("reuse", "local"):
        R = [r for r in S if r["m"] == m and r["arm"] == arm]
        H = np.array([[h["test"] for h in r["hist"]] for r in R])
        curves[(m, arm)] = H
    a, b = curves[(m, "reuse")][:, -1], curves[(m, "local")][:, -1]
    fl = [r["floor"] for r in S if r["m"] == m and r["arm"] == "reuse"][0]
    p = stats.mannwhitneyu(a, b).pvalue if len(a) and len(b) else float("nan")
    # crossover: first generation at which median local < median reuse (after reuse leads)
    med_r, med_l = np.median(curves[(m, "reuse")], 0), np.median(curves[(m, "local")], 0)
    cross = next((g for g in range(gens + 1) if med_l[g] < med_r[g]), None)
    say(f"  m={m}: reuse {np.median(a):.4f} [{a.min():.4f},{a.max():.4f}]  local {np.median(b):.4f} [{b.min():.4f},{b.max():.4f}]"
        f"  predicted reuse floor {fl:.4f}  MW p={p:.3g}  local overtakes reuse at gen {cross}")
    for g in (10, 25, 50, 100):
        say(f"      gen {g:3d}: reuse {np.median(curves[(m,'reuse')][:, g]):.4f}  local {np.median(curves[(m,'local')][:, g]):.4f}")

say("\nE3 mutation effects on the final best program (controlled arms): median over seeds")
for m in ms:
    for arm in ("reuse", "local"):
        P = [r["probe"] for r in S if r["m"] == m and r["arm"] == arm]
        say(f"  m={m} {arm:5s}: p_beneficial {np.median([p['p_benef'] for p in P]):.3f}  p_neutral {np.median([p['p_neutral'] for p in P]):.3f}"
            f"  median |effect| (non-neutral) {np.median([p['median_abs_nonneutral'] or 0 for p in P]):.4f}")

# ---------------- E4 full ADF ----------------
A = load("results/gp/*.json")
if A:
    say("\nE4 full ADF vs plain tree GP (evolved main, pop %d): final test NMSE median [min,max], ADF calls" % (A[0]["evals"] // len(A[0]["hist"])))
    for m in ms:
        a = np.array([r["hist"][-1]["test"] for r in A if r.get("m", r.get("lam")) == m and r["arm"] == "adf"])
        b = np.array([r["hist"][-1]["test"] for r in A if r.get("m", r.get("lam")) == m and r["arm"] == "plain"])
        c = [r["hist"][-1]["calls"] for r in A if r.get("m", r.get("lam")) == m and r["arm"] == "adf"]
        if len(a) and len(b):
            say(f"  m={m}: adf {np.median(a):.4f} [{a.min():.4f},{a.max():.4f}]  plain {np.median(b):.4f} [{b.min():.4f},{b.max():.4f}]"
                f"  MW p={stats.mannwhitneyu(a, b).pvalue:.3g}  calls {c}")
        P = [r["probe"] for r in A if r.get("m", r.get("lam")) == m and r["arm"] == "adf"]
        if P:
            say(f"        adf-branch mutations: p_benef {np.median([p['adf']['p_benef'] for p in P]):.3f}, median|eff| {np.median([p['adf']['median_abs'] for p in P]):.4f};"
                f"  main-branch: p_benef {np.median([p['main']['p_benef'] for p in P]):.3f}, median|eff| {np.median([p['main']['median_abs'] for p in P]):.4f}")

open("results/summary.txt", "w").write("\n".join(lines) + "\n")

# ---------------- Figures ----------------
# Fig 1: Fisher heat map of the reuse advantage
fig, ax = plt.subplots(figsize=(3.4, 2.6))
v = np.clip(M, -3, 3)
im = ax.imshow(v, cmap="RdBu", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(len(budgets)), [str(b) for b in budgets], rotation=45)
ax.set_yticks(range(len(rhos)), [f"{r:g}" for r in rhos])
ax.set_xlabel("budget B (mutations)"); ax.set_ylabel(r"similarity of site targets $\rho$")
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.9); cb.set_label(r"$\log_{10}$(local error / reuse error)")
ax.set_title("Reuse wins (blue) or loses (red)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_fisher.pdf"); fig.savefig(f"{OUT}/fig_fisher.png", dpi=200); plt.close(fig)

# Fig 2: GP curves, one panel per m
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True)
g = np.arange(gens + 1)
for ax, m in zip(axs, ms):
    for arm, col, lab in (("reuse", C_REUSE, "reuse (one shared tree)"), ("local", C_LOCAL, "local (one tree per site)")):
        H = curves[(m, arm)]
        ax.fill_between(g, H.min(0), H.max(0), color=col, alpha=0.15, lw=0)
        ax.plot(g, np.median(H, 0), color=col, lw=2, label=lab)
    fl = [r["floor"] for r in S if r["m"] == m and r["arm"] == "reuse"][0]
    ax.axhline(fl, color=C_FLOOR, ls="--", lw=1, label="predicted reuse floor")
    ax.set_title({4: "m = 4 (all sites alike)", 3: "m = 3", 2: "m = 2", 1: "m = 1 (all differ)"}[m], fontsize=8.5)
    ax.set_xlabel("generation")
    ax.set_ylim(-0.02, 0.9)
axs[0].set_ylabel("test NMSE (best program)")
axs[0].legend(fontsize=7, loc="upper right", frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_gp.pdf"); fig.savefig(f"{OUT}/fig_gp.png", dpi=200); plt.close(fig)
print("figures written")
