"""Stage anatomy of an nsys report exported to SQLite (python stdlib only; runs on a login node).

    python nsys_breakdown.py REPORT.sqlite [--json OUT.json] [--top 12]

Each kernel / memcpy / memset is attributed by its GPU start time to the innermost NVTX range open at that moment
(the stage timers wait for the GPU at every stage edge, so a stage's GPU work lies inside its CPU range). Per stage:
wall time, GPU busy time (union of intervals), idle share, kernel count, mean kernel length, time by kernel class,
and the top kernels. The range "PROFILE" (the capture window) is the root; time outside any stage is "(none)".
"""
import argparse
import json
import re
import sqlite3
from collections import defaultdict

CLASSES = [  # first match wins; tested on the lower-cased demangled name
    ("engine backward (k_adjoint)", r"k_adjoint|_bwd|adjoint|vjp"),
    ("engine forward (k_pre/k_post/k_*_fwd)", r"^<unnamed>::k_|^k_[a-z_]*fwd|^k_[a-z]"),
    ("gemm", r"gemm|gemv|cutlass|xmma|nvjet|cublas|_mma|matmul|sm\d+_.*(?:tn|nt|nn|tt)\b"),
    ("rnn (cuDNN LSTM)", r"rnn|lstm|cudnn|persist"),
    ("triton/xla fusion", r"^triton|fusion|^loop_|^input_|^wrapped_|^reduce|^transpose|^convert|^copy_fusion"),
    ("torch elementwise/reduce", r"at::native|elementwise|vectorized|reduce_kernel|unrolled|indexselect|index_select|scatter|gather|cat"),
    ("optimizer", r"adam|multi_tensor|fused_adam"),
    ("physx", r"pxg|physx|px[a-z]|artic|solver|narrowphase|broadphase|contact|bvh|sap|integrat|constraint"),
]


def klass(name):
    n = name.lower()
    for c, rx in CLASSES:
        if re.search(rx, n):
            return c
    return "other"


def table_exists(cur, name):
    return cur.execute("select count(*) from sqlite_master where type='table' and name=?", (name,)).fetchone()[0] > 0


def union_len(iv):
    tot, cs, ce = 0, None, None
    for s, e in sorted(iv):
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if cs is not None:
        tot += ce - cs
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--json")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    cur = con.cursor()
    strings = dict(cur.execute("select id, value from StringIds"))
    # NVTX push/pop ranges (eventType 59) and start/end ranges (60)
    cols = [r[1] for r in cur.execute("pragma table_info(NVTX_EVENTS)")]
    tcol = "text" if "text" in cols else None
    q = "select start, end, %s, textId, globalTid from NVTX_EVENTS where eventType in (59, 60) and end is not null" % (
        tcol or "NULL")
    ranges = []
    for s, e, t, tid, gt in cur.execute(q):
        name = t if t else strings.get(tid, "?")
        ranges.append((s, e, name, gt))
    # XLA's own per-thunk / per-module NVTX ranges are not stages
    ranges = [r for r in ranges if not (r[2].startswith("Thunk") or "#hlo_op" in r[2] or r[2].startswith("XlaModule")
                                        or r[2].startswith("jit_") or r[2].startswith("Xla") or r[2].startswith("cub::"))]
    prof = [r for r in ranges if r[2] == "PROFILE"]
    win = (min(r[0] for r in prof), max(r[1] for r in prof)) if prof else None
    stages = sorted([r for r in ranges if r[2] != "PROFILE"], key=lambda r: (r[0], -r[1]))
    # GPU activities
    acts = []
    if table_exists(cur, "CUPTI_ACTIVITY_KIND_KERNEL"):
        kc = [r[1] for r in cur.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
        nm = "demangledName" if "demangledName" in kc else "shortName"
        for s, e, n in cur.execute(f"select start, end, {nm} from CUPTI_ACTIVITY_KIND_KERNEL"):
            acts.append((s, e, "k", strings.get(n, str(n))))
    for tb, lab in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
        if table_exists(cur, tb):
            for s, e in cur.execute(f"select start, end from {tb}"):
                acts.append((s, e, "m", lab))
    if win:
        acts = [x for x in acts if win[0] <= x[0] <= win[1]]
    acts.sort()
    # innermost range containing a time: ranges sorted by start; sweep with a stack
    st = defaultdict(lambda: {"wall_ns": 0, "n_ranges": 0, "iv": [], "by_class": defaultdict(int),
                              "by_kernel": defaultdict(lambda: [0, 0]), "n_kernels": 0, "k_ns": 0})
    for s, e, n, g in stages:
        if win and not (win[0] <= s <= win[1]):
            continue
        st[n]["n_ranges"] += 1
    # exclusive wall per stage: wall minus nested children
    stack = []
    excl = defaultdict(int)
    for s, e, n, g in stages:
        if win and not (win[0] <= s <= win[1]):
            continue
        while stack and stack[-1][1] <= s:
            stack.pop()
        if stack:
            excl[stack[-1][2]] -= (e - s)
        excl[n] += (e - s)
        stack.append((s, e, n))
    open_ = []
    order = sorted([r for r in stages if not win or win[0] <= r[0] <= win[1]], key=lambda r: r[0])
    ri = 0
    for x in acts:
        t = x[0]
        while ri < len(order) and order[ri][0] <= t:
            open_.append(order[ri])
            ri += 1
        open_ = [r for r in open_ if r[1] > t]
        name = min(open_, key=lambda r: r[1] - r[0])[2] if open_ else "(none)"
        d = st[name]
        d["iv"].append((x[0], x[1]))
        if x[2] == "k":
            c = klass(x[3])
            d["n_kernels"] += 1
            d["k_ns"] += x[1] - x[0]
        else:
            c = x[3]
        d["by_class"][c] += x[1] - x[0]
        kk = d["by_kernel"][x[3][:90]]
        kk[0] += x[1] - x[0]
        kk[1] += 1
    tot_wall = (win[1] - win[0]) if win else 0
    out = {"window_ms": tot_wall / 1e6, "stages": {}}
    for n, d in st.items():
        busy = union_len(d["iv"])
        wall = excl.get(n, 0) if n != "(none)" else max(tot_wall - sum(v for v in excl.values()), 0)
        out["stages"][n] = {
            "wall_ms": wall / 1e6, "n_ranges": d["n_ranges"], "gpu_busy_ms": busy / 1e6,
            "idle_frac": (1 - busy / wall) if wall > 0 else None, "n_kernels": d["n_kernels"],
            "mean_kernel_us": (d["k_ns"] / d["n_kernels"] / 1e3) if d["n_kernels"] else None,
            "by_class_ms": {c: v / 1e6 for c, v in sorted(d["by_class"].items(), key=lambda kv: -kv[1])},
            "top_kernels": [(k, v[0] / 1e6, v[1]) for k, v in sorted(d["by_kernel"].items(), key=lambda kv: -kv[1][0])[:a.top]],
        }
    print(f"window {out['window_ms']:.1f} ms")
    for n, d in sorted(out["stages"].items(), key=lambda kv: -kv[1]["wall_ms"]):
        idle = f"{100 * d['idle_frac']:.0f}%" if d["idle_frac"] is not None else "-"
        mk = f"{d['mean_kernel_us']:.1f}" if d["mean_kernel_us"] else "-"
        print(f"\n== {n}: wall {d['wall_ms']:.1f} ms ({d['n_ranges']} ranges), GPU busy {d['gpu_busy_ms']:.1f} ms, idle {idle}, "
              f"{d['n_kernels']} kernels, mean {mk} us")
        print("   classes: " + ", ".join(f"{c} {v:.1f}" for c, v in list(d["by_class_ms"].items())[:8]))
        for k, v, c in d["top_kernels"]:
            print(f"   {v:9.2f} ms {c:7d}x  {k}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
