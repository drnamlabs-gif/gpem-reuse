# When Do Modules Help Genetic Programming? A Fisher Geometric Model of Code Reuse

Code and raw results for the paper "When Do Modules Help Genetic Programming? A Fisher Geometric Model of Code Reuse" (Nam H. Le).

| file | what |
|---|---|
| `exp/fisher_reuse.py` | E1: reuse vs local adaptation in Fisher's geometric model |
| `exp/gp_sites.py` | E2: controlled GP, one shared tree vs one tree per call site, dial m |
| `exp/probe_pleiotropy.py` | E3: same mutation applied at all sites vs one site |
| `exp/gp_reuse.py` | E4: Koza-style ADF vs plain tree GP, same total size cap |
| `exp/analyze.py` | tables (`exp/results/summary.txt`) and figures |

Reproduce: `cd exp && python fisher_reuse.py 5`, then the job list in `exp/jobs.txt`
(`xargs -P 6 -L 1 python < jobs.txt`), then `python probe_pleiotropy.py && python analyze.py`.
All runs are CPU-only and take a few minutes with 6 workers.

Requirements: Python 3 with numpy, scipy, matplotlib.
