"""Summarise ncu_<name>.csv (--page details) and ncu_<name>_raw.csv per kernel.

Metric rows end before the rule columns, so csv.DictReader fills those with None:
every field is read through g() to treat None as "".
Usage: python3 ncu_sum.py DIR > ncu_sum.json
"""
import csv, json, sys
from pathlib import Path

D = Path(sys.argv[1])
WANT = {
    "Duration": "dur", "DRAM Throughput": "dram_pct", "Compute (SM) Throughput": "sm_pct",
    "Memory Throughput": "mem_pct", "L1/TEX Hit Rate": "l1_hit", "L2 Hit Rate": "l2_hit",
    "Registers Per Thread": "regs", "Theoretical Occupancy": "occ_theory",
    "Achieved Occupancy": "occ_achieved", "Block Limit Registers": "blk_lim_regs",
    "Warp Cycles Per Issued Instruction": "cyc_per_issue", "Issued Warp Per Scheduler": "issue_per_sched",
    "No Eligible": "no_eligible", "Active Warps Per Scheduler": "active_per_sched",
    "Eligible Warps Per Scheduler": "eligible_per_sched", "Waves Per SM": "waves",
    "Executed Ipc Active": "ipc",
}
STALL = "smsp__average_warps_issue_stalled_"


def g(row, k):
    return (row.get(k) or "").strip()


def num(s):
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return s


out = {}
for f in sorted(D.glob("ncu_*_raw.csv")):
    name = f.name[4:-8]
    det = list(csv.DictReader(open(D / f"ncu_{name}.csv")))
    k = {}
    for r in det:
        key = WANT.get(g(r, "Metric Name"))
        if key and g(r, "ID") == "0":
            k[key] = num(g(r, "Metric Value"))
            if key == "dur":
                k["dur_unit"] = g(r, "Metric Unit")
    r0 = det[0]
    k.update(kernel=g(r0, "Kernel Name").split("(")[0], block=g(r0, "Block Size"), grid=g(r0, "Grid Size"))
    k["rules"] = sorted({(g(r, "Rule Name"), num(g(r, "Estimated Speedup"))) for r in det
                         if g(r, "ID") == "0" and g(r, "Rule Name") and g(r, "Estimated Speedup")},
                        key=lambda x: -x[1] if isinstance(x[1], float) else 0)[:5]
    raw = list(csv.reader(open(f)))
    hdr, vals = raw[0], raw[2]  # row 1 holds units
    st = {c[len(STALL):].replace("_per_issue_active.ratio", ""): num(v)
          for c, v in zip(hdr, vals) if c.startswith(STALL)}
    st = {a: b for a, b in st.items() if isinstance(b, float)}
    tot = sum(st.values()) or 1.0
    k["stalls_top"] = [(a, round(b, 2), round(100 * b / tot, 1))
                       for a, b in sorted(st.items(), key=lambda x: -x[1])[:5]]
    out[name] = k
print(json.dumps(out, indent=1))
