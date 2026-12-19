"""Simulation vs learning time per update from an nsys sqlite export over the trainer's PROFILE range (timing/
nabla_runs.sh mode nsys: stage timers on, so each stage is an NVTX range). Kernels are split by name: the engine's
(NablaEngine kernels, names starting with k_) count as simulation, every other kernel (networks, optimizers, critic,
XLA glue) as learning. Per stage: wall time, engine kernel time, other kernel time, GPU idle; all in ms per update.
  python winsplit.py run.sqlite N_UPDATES"""
import json
import sqlite3
import sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1]); nup = int(sys.argv[2])
S = dict(db.execute("select id, value from StringIds").fetchall())
nv = db.execute("select start, end, coalesce(text, (select value from StringIds where id = textId)) from NVTX_EVENTS "
                "where end is not null").fetchall()
prof = [(s, e) for s, e, t in nv if t == "PROFILE"]
p0, p1 = prof[0]
NAMES = {"collector", "actor_step", "critic", "stats", "sampler", "task_update", "ema", "wm_fit"}   # the learner's stages
stages = [(s, e, t) for s, e, t in nv if t in NAMES and s >= p0 and e <= p1]   # (XLA's own thunk ranges left out)
K = db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL where start >= ? and end <= ?", (p0, p1)).fetchall()
out = defaultdict(lambda: {"wall": 0.0, "engine": 0.0, "other": 0.0})
top = defaultdict(float)
stages.sort()
for s, e, t in stages:
    out[t]["wall"] += (e - s) / 1e6
for ks, ke, nm in K:
    name = S.get(nm, str(nm)); d = (ke - ks) / 1e6
    st = next((t for s, e, t in stages if s <= ks < e), "outside")
    out[st]["engine" if name.startswith("k_") else "other"] += d
    top[(st, name.split("(")[0][:40])] += d
res = {t: {k: round(v / nup, 2) for k, v in r.items()} for t, r in out.items()}
tot = {k: round(sum(r[k] for r in res.values()), 2) for k in ("wall", "engine", "other")}
print(json.dumps({"per_update_ms": res, "total_ms": tot, "profile_ms": round((p1 - p0) / 1e6 / nup, 2),
                  "top_kernels_ms": {f"{a}:{b}": round(v / nup, 2) for (a, b), v in sorted(top.items(), key=lambda x: -x[1])[:15]}}))
