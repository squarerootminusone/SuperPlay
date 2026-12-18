"""Does a recorded policy stop reaching goals as its episodes go on? python tools/stallend.py REC [PICKFILE]

REC is a tools/record.py rollout folder (record.npz + record.json, all worlds exported with --pick). Per world: goals,
time of the last goal, longest stretch without a new goal, and whether the episode ends in one of at least 10 s while
the tool is still up (an end stall). Also the goal rate in 20 s windows, so a slowdown towards the end shows. With
PICKFILE, writes 10 worlds to film: the first 2 with no goal, the 3 longest end stalls with the tool up, and 5 spread
over the goal counts of the rest."""
import json
import sys
from pathlib import Path

import numpy as np

rec = Path(sys.argv[1])
z, meta = np.load(rec / "record.npz"), json.loads((rec / "record.json").read_text())
dt = float(meta["dt"])
G = np.asarray(z["goals"], np.float64)                 # T x N, goals reached so far in the episode
q = np.asarray(z["qpos"])                              # T x N x nq; the tool's free joint is the last 7
T, N = G.shape
oz = q[:, :, -5]                                       # tool height
up = oz > oz[0] + 0.03                                 # lifted 3 cm above its start
inc = np.diff(G, axis=0) > 0                           # a new goal at step t + 1
resets = int((np.diff(G, axis=0) < 0).sum())
fps, ten = int(round(1 / dt)), int(round(10 / dt))

rows = []
for e in range(N):
    t = np.flatnonzero(inc[:, e]) + 1
    edges = np.concatenate([[0], t, [T - 1]])
    gaps = np.diff(edges)
    last = int(t[-1]) if len(t) else None
    tail = T - 1 - (last if last is not None else 0)
    end_up = float(up[-ten:, e].mean())                # share of the last 10 s with the tool up
    rows.append(dict(env=e, goals=int(G[-1, e]), last_goal_s=None if last is None else last * dt,
                     longest_gap_s=float(gaps.max() * dt), end_gap_s=float(tail * dt), end_up=end_up,
                     up_share=float(up[:, e].mean()),
                     end_stall=bool(len(t) and tail >= ten and end_up > 0.9)))
g = np.array([r["goals"] for r in rows])
w = int(round(20 / dt))
rate = [float(inc[i:i + w].sum() / N) for i in range(0, T - 1, w)]
held = np.array([r["end_up"] > 0.9 for r in rows])
out = dict(run=meta["run"], update=meta["update"], worlds=N, seconds=T * dt, resets_seen=resets,
           goals_mean=float(g.mean()), share_1_goal=float((g > 0).mean()), no_goal=int((g == 0).sum()),
           goals_per_world_per_20s=rate,
           end_stall_share=float(np.mean([r["end_stall"] for r in rows])),
           end_stall_of_goal_worlds=float(np.mean([r["end_stall"] for r in rows if r["goals"] > 0])),
           tool_up_in_last_10s=float(held.mean()),
           end_gap_s_median=float(np.median([r["end_gap_s"] for r in rows if r["goals"] > 0])),
           longest_gap_s_median=float(np.median([r["longest_gap_s"] for r in rows if r["goals"] > 0])))
print(json.dumps(out, indent=1))
(rec / "stallend.json").write_text(json.dumps(dict(summary=out, worlds=rows), indent=1))

if len(sys.argv) > 2:
    zero = [r["env"] for r in rows if r["goals"] == 0][:2]
    stall = [r["env"] for r in sorted(rows, key=lambda r: -r["end_gap_s"]) if r["end_stall"]][:3]
    rest = sorted((r for r in rows if r["env"] not in zero + stall), key=lambda r: r["goals"])
    spread = [rest[int(i)]["env"] for i in np.linspace(0, len(rest) - 1, 10 - len(zero) - len(stall))]
    pick = zero + stall + spread
    Path(sys.argv[2]).write_text(" ".join(map(str, pick)))
    for e in pick:
        r = rows[e]
        print("PICK", e, "goals", r["goals"], "last goal %s s" % (None if r["last_goal_s"] is None else round(r["last_goal_s"], 1)),
              "end gap %.1f s" % r["end_gap_s"], "tool up at end %.2f" % r["end_up"])
