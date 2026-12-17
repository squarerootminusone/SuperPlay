"""Where the GPU waits for the host: idle gaps inside the trainer's PROFILE range of an nsys sqlite export, and what the
CPU was doing during them (CPU / Python sampling, when the report has it). JSON on stdout.

  python gaps.py run.sqlite > run_gaps.json

GPU busy = union of kernel, memcpy and memset intervals. A gap is idle time between busy intervals. For CPU samples the
script prints the schema of every sampling table it finds, then the most frequent frames (inclusive: any depth) of the
samples taken inside gaps of at least MIN_GAP_US, and over the whole range.
"""
import json
import sqlite3
import sys
from collections import Counter

MIN_GAP_US = 50


def q(db, sql, args=()):
    try:
        return db.execute(sql, args).fetchall()
    except sqlite3.Error as e:
        return [("ERR", str(e))]


def main(path):
    db = sqlite3.connect(path)
    tabs = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    out = {"tables_sampling": {}}
    r = q(db, "select start, end from NVTX_EVENTS e left join StringIds s on e.textId = s.id "
              "where coalesce(e.text, s.value) = 'PROFILE'") if "NVTX_EVENTS" in tabs else []
    if not r or r[0][0] == "ERR":
        t0, t1 = 0, 1 << 62
    else:
        t0, t1 = r[0]
    out["window_ms"] = (t1 - t0) / 1e6 if t1 < 1 << 62 else None
    iv = []
    for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if t in tabs:
            iv += [(a, b) for a, b in db.execute(f"select start, end from {t} where end > ? and start < ?", (t0, t1))]
    iv.sort()
    busy, gaps, cur = 0, [], None
    for a, b in iv:
        a, b = max(a, t0), min(b, t1)
        if cur is None:
            if a > t0:
                gaps.append((t0, a))
            cur = [a, b]
        elif a <= cur[1]:
            cur[1] = max(cur[1], b)
        else:
            busy += cur[1] - cur[0]
            gaps.append((cur[1], a))
            cur = [a, b]
    if cur:
        busy += cur[1] - cur[0]
        if cur[1] < t1:
            gaps.append((cur[1], t1))
    big = [g for g in gaps if g[1] - g[0] >= MIN_GAP_US * 1000]
    out["gpu_busy_ms"] = busy / 1e6
    out["gaps_total_ms"] = sum(b - a for a, b in gaps) / 1e6
    out["gaps_ge_%dus" % MIN_GAP_US] = {"n": len(big), "ms": sum(b - a for a, b in big) / 1e6}
    out["largest_gaps_ms"] = sorted([round((b - a) / 1e6, 3) for a, b in gaps], reverse=True)[:40]
    # the largest gaps placed in time (ms from the window's start), to line them up with stages
    out["largest_gaps_at"] = [[round((a - t0) / 1e6, 2), round((b - a) / 1e6, 3)]
                              for a, b in sorted(gaps, key=lambda g: g[0] - g[1])[:40]]
    # sampling tables: schema and row counts
    for t in sorted(tabs):
        if any(k in t.upper() for k in ("SAMPL", "CALLCHAIN", "PYTHON", "COMPOSITE", "BACKTRACE")):
            cols = [c[1] for c in db.execute(f"pragma table_info({t})")]
            n = db.execute(f"select count(*) from {t}").fetchone()[0]
            out["tables_sampling"][t] = {"cols": cols, "rows": n}
    # CPU samples (COMPOSITE_EVENTS + SAMPLING_CALLCHAINS) and Python samples, whichever exist
    sym = dict(db.execute("select id, value from StringIds")) if "StringIds" in tabs else {}
    for ev_t, cc_t in (("COMPOSITE_EVENTS", "SAMPLING_CALLCHAINS"), ("PYTHON_SAMPLING_EVENTS", "PYTHON_SAMPLING_CALLCHAINS")):
        if ev_t not in tabs or cc_t not in tabs:
            continue
        ecols = [c[1] for c in db.execute(f"pragma table_info({ev_t})")]
        ccols = [c[1] for c in db.execute(f"pragma table_info({cc_t})")]
        tcol = "start" if "start" in ecols else ("timestamp" if "timestamp" in ecols else None)
        scol = "symbol" if "symbol" in ccols else ("functionName" if "functionName" in ccols else None)
        if tcol is None or scol is None or "id" not in ecols or "id" not in ccols:
            out[ev_t] = {"skipped": "unknown columns", "ecols": ecols, "ccols": ccols}
            continue
        samples = db.execute(f"select id, {tcol} from {ev_t} where {tcol} between ? and ?", (t0, t1)).fetchall()
        frames = {}
        for sid, s in db.execute(f"select id, {scol} from {cc_t}"):
            frames.setdefault(sid, []).append(sym.get(s, str(s)))
        bs = [g[0] for g in big]
        import bisect
        in_gap, all_c, n_gap = Counter(), Counter(), 0
        for sid, t in samples:
            fr = set(frames.get(sid, []))
            all_c.update(fr)
            i = bisect.bisect_right(bs, t) - 1
            if i >= 0 and big[i][0] <= t < big[i][1]:
                in_gap.update(fr)
                n_gap += 1
        out[ev_t] = {"samples": len(samples), "samples_in_gaps": n_gap,
                     "top_in_gaps": in_gap.most_common(60), "top_all": all_c.most_common(40)}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
