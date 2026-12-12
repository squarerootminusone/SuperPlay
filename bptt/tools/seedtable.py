"""One line per setting, seeds pooled: python tools/seedtable.py RUNS_DIR [RUNS_DIR ...] [--json OUT]

Run directories are a<angle>_<setting>_s<seed>. Per setting and angle: seeds, final success (mean, min, max over
seeds), time (s) and updates to the first evaluation with success >= 80 % (median over the seeds that got there, and
how many did), the best success, median milliseconds per update, updates done, and the actor gradient norm (median
over the second half of training)."""
import json
import os
import re
import sys

import numpy as np


def load(p):
    rows = [json.loads(l) for l in open(p + "/log.jsonl") if l.strip().startswith("{")] if os.path.exists(p + "/log.jsonl") else []
    rows = [r for r in rows if "update_s" in r and "update" in r]
    f = p + "/eval_handplay_engine.json"
    ev = json.load(open(f))["results"] if os.path.exists(f) else {}
    return rows, [ev[k] for k in sorted(ev, key=int)]


def at_update(ev, u):
    """Success at the last evaluation at or before update u (None if training stopped before u)."""
    if not ev or ev[-1]["update"] < u:
        return None
    return [e for e in ev if e["update"] <= u][-1]["success"]


def first(ev, thr, key):
    for e in ev:
        if e["success"] >= thr:
            return e[key]
    return None


def main():
    a = sys.argv[1:]
    out = None
    if "--json" in a:
        i = a.index("--json"); out = a[i + 1]; del a[i:i + 2]
    runs = {}
    for root in a:
        for d in sorted(os.listdir(root)):
            m = re.match(r"a(\d+)_(.+)_s(\d+)$", d)
            if not m or not os.path.isdir(os.path.join(root, d)):
                continue
            rows, ev = load(os.path.join(root, d))
            if not ev:
                continue
            key = (int(m.group(1)), m.group(2), os.path.basename(root.rstrip("/")))
            half = rows[len(rows) // 2:]
            runs.setdefault(key, []).append(dict(
                seed=int(m.group(3)), last=ev[-1]["success"], best=max(e["success"] for e in ev),
                s200=at_update(ev, 200), s400=at_update(ev, 400),
                t80=first(ev, 0.8, "wall_s"), u80=first(ev, 0.8, "update"), t95=first(ev, 0.95, "wall_s"),
                ms=1000 * float(np.median([r["update_s"] for r in rows])) if rows else None,
                updates=rows[-1]["update"] if rows else 0,
                gnorm=float(np.median([r["grad_norm"] for r in half if "grad_norm" in r])) if half else None,
                done=os.path.exists(os.path.join(root, d, "DONE"))))
    recs = []
    print("%-7s %-5s %-24s %5s  %-17s %-12s %-12s %6s %6s %7s %6s %9s" % (
        "round", "angle", "setting", "seeds", "final mean[min,max]", "t80 s (n)", "u80 (n)", "s@200", "s@400", "ms/upd", "upd", "gnorm"))
    for (ang, name, rnd), rs in sorted(runs.items(), key=lambda x: (x[0][0], x[0][2], x[0][1])):
        last = [r["last"] for r in rs]
        t80 = [r["t80"] for r in rs if r["t80"] is not None]
        u80 = [r["u80"] for r in rs if r["u80"] is not None]
        med = lambda x: float(np.median(x)) if x else None
        rec = dict(round=rnd, angle=ang, setting=name, seeds=len(rs), final=float(np.mean(last)), final_min=min(last),
                   final_max=max(last), t80=med(t80), t80_n=len(t80), u80=med(u80), u80_n=len(u80),
                   best=float(np.mean([r["best"] for r in rs])), ms=med([r["ms"] for r in rs if r["ms"]]),
                   updates=med([r["updates"] for r in rs]), gnorm=med([r["gnorm"] for r in rs if r["gnorm"]]),
                   s200=float(np.mean([r["s200"] for r in rs])) if all(r["s200"] is not None for r in rs) else None,
                   s400=float(np.mean([r["s400"] for r in rs])) if all(r["s400"] is not None for r in rs) else None,
                   runs=rs)
        recs.append(rec)
        f = lambda x, s="%.0f": "-" if x is None else s % x
        print("%-7s %-5d %-24s %5d  %.3f [%.2f,%.2f]  %-12s %-12s %6s %6s %7s %6s %9s" % (
            rnd, ang, name, len(rs), rec["final"], rec["final_min"], rec["final_max"],
            f"{f(rec['t80'])} ({len(t80)})", f"{f(rec['u80'])} ({len(u80)})", f(rec["s200"], "%.3f"),
            f(rec["s400"], "%.3f"), f(rec["ms"]),
            f(rec["updates"]), f(rec["gnorm"], "%.3g")))
    if out:
        json.dump(recs, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
