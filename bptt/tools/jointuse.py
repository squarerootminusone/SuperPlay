"""How much each arm joint moves in recordings (tools/record.py rollout): per joint of the iiwa (bodies link1..link7),
over the first 20 s of each world up to where Play2Perfect's rule ends its episode (the tool 5 cm below its start
height, or 10 s without a goal, as tools/stat56.py), the mean speed |qdot| (rad/s), the share of steps faster than
0.4 rad/s (the targets move at most 0.5 rad/s), the median range an episode sweeps (rad) and the path per goal reached
(rad). Groups: shoulder and elbow 1, 2, 4; wrist 5, 6, 7; joint 3 (the arm's redundant turn) on its own.
  python tools/jointuse.py REC_DIR [REC_DIR ...]"""
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

T = 1000
for d in map(Path, sys.argv[1:]):
    z = np.load(d / "record.npz"); meta = json.loads((d / "record.json").read_text()); dt = float(meta["dt"])
    m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
    arm = []
    for j in range(m.njnt):
        b = m.body(m.jnt_bodyid[j]).name
        if re.fullmatch(r"link[1-7]", b) and m.jnt_type[j] == 3:
            arm.append((int(b[-1]), int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])))
    arm.sort(); assert [a[0] for a in arm] == list(range(1, 8)), arm
    fo = int([m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0][0])
    q, v, g = z["qpos"][:T + 1], z["qvel"][:T + 1], z["goals"][:T + 1]
    B = q.shape[1]; live = np.zeros((T, B), bool); ngoal = np.zeros(B)
    for e in range(B):
        zz = q[:, e, fo + 2]; low = np.flatnonzero(zz < zz[0] - 0.05); end = int(low[0]) if len(low) else T
        last = 0
        for t in range(1, T + 1):
            if g[t, e] > g[t - 1, e]: last = t
            if t - last >= 500: end = min(end, t); break
        live[:end, e] = True; ngoal[e] = g[min(end, T), e]
    out = {"dir": d.name, "worlds": B, "live_steps": int(live.sum()), "goals": round(float(ngoal.mean()), 2)}
    rows = {}
    for k, qa, da in arm:
        sp = np.abs(v[:T, :, da]); dq = np.abs(np.diff(q[:, :, qa], axis=0))
        rng = [np.ptp(q[:T, e, qa][live[:, e]]) for e in range(B) if live[:, e].any()]
        rows[k] = dict(speed=float(sp[live].mean()), fast=float((sp[live] > 0.4).mean()), range=float(np.median(rng)),
                       path_per_goal=float(dq[live].sum() / max(ngoal.sum(), 1)))
    out["joints"] = {k: {a: round(b, 3) for a, b in r.items()} for k, r in rows.items()}
    for nm, js in (("shoulder_elbow_124", (1, 2, 4)), ("joint3", (3,)), ("wrist_567", (5, 6, 7))):
        out[nm] = {a: round(float(np.mean([rows[j][a] for j in js])), 3) for a in ("speed", "fast", "range", "path_per_goal")}
    print(json.dumps(out), flush=True)
