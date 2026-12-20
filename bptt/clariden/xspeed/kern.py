"""Per-update GPU time of the engine kernels in Nsight Systems profiles (util/analyze.py's *_prof.json): the window
covers 4 updates (PROF_N), so every number is divided by 4.

  python3 kern.py A_prof.json [B_prof.json ...]
"""
import json
import sys
from pathlib import Path

N = 4
print(f"{'run':28s} {'busy':>7s} {'k_adjoint':>10s} {'k_pre':>8s} {'k_post':>8s} {'rest':>7s}   ms per update; us per launch")
for p in sys.argv[1:]:
    a = json.load(open(p))["all"]
    k = {t["name"]: t for t in a["top_kernels"]}
    busy = a["gpu_busy_ms"] / N
    eng = {n: k[n]["ms"] / N if n in k else float("nan") for n in ("k_adjoint", "k_pre", "k_post")}
    rest = busy - sum(v for v in eng.values() if v == v)
    us = " ".join(f"{n}={k[n]['mean_us']:.0f}" for n in eng if n in k)
    print(f"{Path(p).stem.replace('_prof', ''):28s} {busy:7.1f} {eng['k_adjoint']:10.1f} {eng['k_pre']:8.1f} {eng['k_post']:8.1f} {rest:7.1f}   {us}")
