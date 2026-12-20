"""Summary of an xspeed.sbatch run folder: seconds per update per arm (speed.json from util/speed.py), and from every
Nsight Systems profile (<phase>/<arm>_prof.json from util/analyze.py) the GPU time per update by kernel group and the
engine kernels' launches, mean duration, block size and registers.

  python3 summary.py RUN [JOB_LOG]      (JOB_LOG: the job's .out, for the bitwise verdicts)
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

R = Path(sys.argv[1])
UPDATES = 4  # PROF_N


def group(name):
    n = name.lower()
    if n.startswith("k_"):
        return name.split("(")[0].split("<")[0]
    if any(k in n for k in ("gemm", "nvjet", "kernel2", "xmma", "cutlass", "cublas")):
        return "matmul"
    if "memcpy" in n or "memset" in n:
        return "memcpy"
    return "xla/other"


if len(sys.argv) > 2:
    print("## bitwise")
    cur, diffs = None, []
    for line in Path(sys.argv[2]).read_text().splitlines():
        m = re.match(r"== (\S+) vs (\S+)", line)
        if m:
            cur, diffs = m.groups(), []
        elif cur and line.strip() in ("ALL BITWISE EQUAL", "NOT EQUAL"):
            print(f"{cur[0]:8s} vs {cur[1]:10s} {line.strip()}")  # (the verdict, then the arrays that differ)
            for d in diffs:
                print(f"    {d}")
            cur = None
        elif cur and "DIFFERENT" in line:
            diffs.append(line.strip())
    print()

sp = R / "speed.json"
if sp.exists():
    print("## seconds per update")
    rows = json.loads(sp.read_text())
    for r in sorted(rows, key=lambda r: (r["phase"], r["arm"])):
        print(f"{r['phase']:6s} {r['arm']:14s} {r['s_per_update']:.4f} s  updates {r['updates'][0]}-{r['updates'][1]}  "
              f"worlds {r['worlds']}  peak {r['peak_gb'] or 0:.1f} GB")
    print()

for pj in sorted(R.glob("*/*_prof.json")):
    try:
        d = json.loads(pj.read_text())
    except json.JSONDecodeError:
        print(f"{pj}: unreadable")
        continue
    if "all" not in d:
        print(f"{pj}: {d.get('error')}")
        continue
    a = d["all"]
    g = defaultdict(float)
    for k in a["top_kernels"]:
        g[group(k["name"])] += k["ms"]
    g["rest (outside top 15)"] = a["kernel_sum_ms"] - sum(k["ms"] for k in a["top_kernels"])
    print(f"## {pj.parent.name}/{pj.stem.replace('_prof', '')}: wall {a['wall_ms'] / UPDATES:.1f} ms/update, GPU busy "
          f"{a['gpu_busy_ms'] / UPDATES:.1f}, kernels {a['kernels'] // UPDATES}/update")
    for n, ms in sorted(g.items(), key=lambda x: -x[1]):
        print(f"   {n:24s} {ms / UPDATES:7.2f} ms/update")
    for k in a["top_kernels"]:
        if k["name"].startswith("k_"):
            print(f"   {k['name'][:40]:40s} n {k['n'] // UPDATES:5d}/update  mean {k['mean_us']:7.1f} us  grid {k['grid']} "
                  f"block {k['block']} regs {k['regs']} smem {k['smem']}")
    print()
