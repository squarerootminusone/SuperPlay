"""Low-level summary of an nsys sqlite export over the trainer's PROFILE range, per stage (the NVTX ranges of the stage
timers inside it) and overall: GPU busy and idle, gaps between kernels, kernel sizes, stream concurrency, launch
latency, CUDA graphs, copies, syncs, GPU metrics (DRAM, SM, occupancy) and device memory. JSON on stdout.

  python analyze.py run.sqlite > run_prof.json
"""
import json
import sqlite3
import sys
from collections import defaultdict


def q(db, sql, args=()):
    try:
        return db.execute(sql, args).fetchall()
    except sqlite3.Error:
        return []


def tables(db):
    return {r[0] for r in q(db, "select name from sqlite_master where type='table'")}


def cols(db, t):
    return {r[1] for r in q(db, f"pragma table_info({t})")}


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def union(iv):
    """Merged intervals of [(s, e)], sorted."""
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def overlap_time(iv):
    """Time during which at least two of the intervals run at once."""
    ev = sorted([(s, 1) for s, e in iv] + [(e, -1) for s, e in iv])
    t, n, last = 0, 0, None
    for x, d in ev:
        if n >= 2 and last is not None:
            t += x - last
        n += d
        last = x
    return t


def inside(t, ranges):
    for s, e in ranges:
        if s <= t < e:
            return True
    return False


def main(path):
    db = sqlite3.connect(path)
    T = tables(db)
    S = dict(q(db, "select id, value from StringIds"))
    nv = q(db, "select start, end, coalesce(text, (select value from StringIds where id = textId)) from NVTX_EVENTS "
               "where end is not null")
    prof = [(s, e) for s, e, t in nv if t == "PROFILE"]
    if not prof:
        print(json.dumps({"error": "no PROFILE range"}))
        return
    p0, p1 = prof[0]
    stages = defaultdict(list)
    for s, e, t in nv:
        if t and t != "PROFILE" and s >= p0 and e <= p1:
            stages[t].append((s, e))
    kc = cols(db, "CUPTI_ACTIVITY_KIND_KERNEL")
    gcol = "graphNodeId" if "graphNodeId" in kc else "NULL"
    K = q(db, f"select start, end, streamId, correlationId, shortName, gridX*gridY*gridZ, blockX*blockY*blockZ, "
              f"registersPerThread, staticSharedMemory + dynamicSharedMemory, {gcol} from CUPTI_ACTIVITY_KIND_KERNEL "
              f"where start >= ? and end <= ?", (p0, p1))
    rt = {}
    for s, e, nid, cid in q(db, "select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME "
                                "where start >= ? and start <= ?", (p0 - 10**9, p1)):
        rt[cid] = (s, e, S.get(nid, "?"))
    M = q(db, "select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where start >= ? and end <= ?", (p0, p1))
    kinds = dict(q(db, "select id, name from ENUM_CUDA_MEMCPY_OPER")) if "ENUM_CUDA_MEMCPY_OPER" in T else {}
    MS = q(db, "select start, end, bytes from CUPTI_ACTIVITY_KIND_MEMSET where start >= ? and end <= ?", (p0, p1))
    gm_names = dict(q(db, "select metricId, metricName from TARGET_INFO_GPU_METRICS")) if "GPU_METRICS" in T else {}
    GM = q(db, "select timestamp, metricId, value from GPU_METRICS where timestamp >= ? and timestamp <= ?", (p0, p1)) \
        if gm_names else []

    def summary(ranges):
        wall = sum(e - s for s, e in ranges)
        ks = [k for k in K if inside(k[0], ranges)]
        iv = [(k[0], k[1]) for k in ks]
        u = union(iv)
        busy = sum(e - s for s, e in u)
        gaps = [u[i + 1][0] - u[i][1] for i in range(len(u) - 1)]
        dur = [k[1] - k[0] for k in ks]
        small = [d for d in dur if d < 10_000]
        by = defaultdict(lambda: [0, 0, None, None, None, None])
        for k in ks:
            b = by[S.get(k[4], "?")]
            b[0] += 1; b[1] += k[1] - k[0]; b[2], b[3], b[4], b[5] = k[5], k[6], k[7], k[8]
        top = sorted(by.items(), key=lambda x: -x[1][1])[:15]
        lat = defaultdict(list)
        for k in ks:
            r = rt.get(k[3])
            if r:
                lat[r[2]].append(k[0] - r[0])
        api = defaultdict(lambda: [0, 0])
        for cid, (s, e, n) in rt.items():
            if inside(s, ranges):
                api[n][0] += 1; api[n][1] += e - s
        cp = defaultdict(lambda: [0, 0, 0])
        for s, e, b, kd in M:
            if inside(s, ranges):
                c = cp[kinds.get(kd, str(kd))]; c[0] += 1; c[1] += b; c[2] += e - s
        ms = [(e - s, b) for s, e, b in MS if inside(s, ranges)]
        gmv = defaultdict(list)
        for t, mid, v in GM:
            if inside(t, ranges):
                gmv[gm_names.get(mid, str(mid))].append(v)
        ng = sum(1 for k in ks if k[9] is not None)
        return {
            "wall_ms": wall / 1e6, "gpu_busy_ms": busy / 1e6, "idle_pct": 100 * (1 - busy / wall) if wall else None,
            "kernels": len(ks), "kernel_sum_ms": sum(dur) / 1e6, "kernel_mean_us": sum(dur) / len(dur) / 1e3 if dur else None,
            "kernel_p50_us": (pct(dur, 50) or 0) / 1e3, "kernel_p90_us": (pct(dur, 90) or 0) / 1e3,
            "small_lt10us_share": len(small) / len(dur) if dur else None, "small_lt10us_ms": sum(small) / 1e6,
            "streams": len({k[2] for k in ks}), "concurrent_ms": overlap_time(iv) / 1e6,
            "gaps": {"n": len(gaps), "sum_ms": sum(gaps) / 1e6, "p50_us": (pct(gaps, 50) or 0) / 1e3,
                     "p90_us": (pct(gaps, 90) or 0) / 1e3, "p99_us": (pct(gaps, 99) or 0) / 1e3,
                     "gt100us_n": sum(g > 100_000 for g in gaps), "gt100us_ms": sum(g for g in gaps if g > 100_000) / 1e6},
            "graph_kernels_share": ng / len(ks) if ks else None,
            "graph_kernel_ms": sum(k[1] - k[0] for k in ks if k[9] is not None) / 1e6,
            "launch_latency_us": {n: {"n": len(v), "p50": pct(v, 50) / 1e3, "p90": pct(v, 90) / 1e3, "p99": pct(v, 99) / 1e3}
                                  for n, v in lat.items()},
            "api": {n: {"n": c, "ms": t / 1e6} for n, (c, t) in sorted(api.items(), key=lambda x: -x[1][1])[:15]},
            "memcpy": {n: {"n": c, "MB": b / 1e6, "ms": t / 1e6, "GBps": b / t if t else None} for n, (c, b, t) in cp.items()},
            "memset": {"n": len(ms), "MB": sum(b for _, b in ms) / 1e6, "ms": sum(d for d, _ in ms) / 1e6},
            "gpu_metrics": {n: {"mean": sum(v) / len(v), "p90": pct(v, 90), "n": len(v)} for n, v in gmv.items()},
            "top_kernels": [{"name": n, "n": c, "ms": t / 1e6, "mean_us": t / c / 1e3, "grid": g, "block": b, "regs": r,
                             "smem": sm} for n, (c, t, g, b, r, sm) in top],
        }

    out = {"profile_ms": (p1 - p0) / 1e6, "all": summary([(p0, p1)]),
           "stages": {n: summary(r) for n, r in sorted(stages.items(), key=lambda x: -sum(e - s for s, e in x[1]))}}
    if "CUDA_GPU_MEMORY_USAGE_EVENTS" in T:
        c = cols(db, "CUDA_GPU_MEMORY_USAGE_EVENTS")
        if {"start", "bytes", "memoryOperationType"} <= c:
            cur = peak = 0
            for s, b, op in q(db, "select start, bytes, memoryOperationType from CUDA_GPU_MEMORY_USAGE_EVENTS order by start"):
                cur += b if op == 0 else -b
                peak = max(peak, cur)
            out["device_alloc_peak_GB"] = peak / 1e9
    if "OSRT_API" in T:
        os_ = q(db, "select nameId, count(*), sum(end - start) from OSRT_API where start >= ? and start <= ? group by nameId "
                    "order by 3 desc limit 12", (p0, p1))
        out["osrt"] = [{"name": S.get(n, "?"), "n": c, "ms": t / 1e6} for n, c, t in os_]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
