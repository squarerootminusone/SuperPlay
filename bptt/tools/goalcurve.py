"""Goals and the share of episodes with a goal over the first 20 s, from a recording (tools/record.py), every 0.25 s, with
Play2Perfect's end rule as tools/stat56.py: an episode stops counting when the tool falls below -5 cm or 10 s (500 steps)
pass without a goal.
  python tools/goalcurve.py OUT.json REC_DIR [REC_DIR ...]"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np


def objz(x):
    p, Q, ob = x
    m = mujoco.MjModel.from_binary_path(p); d = mujoco.MjData(m); o = np.zeros(len(Q))
    for i, q in enumerate(Q):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); o[i] = d.xpos[ob, 2]
    return o


def curve(dr):
    z = np.load(dr + "/record.npz"); G = z["goals"][:1001]; Q = z["qpos"][:1001]; N = G.shape[1]
    m = mujoco.MjModel.from_binary_path(dr + "/model.mjb"); ob = [m.body(i).name for i in range(m.nbody)].index("obj")
    with ProcessPoolExecutor(64) as ex:
        zo = np.stack(list(ex.map(objz, [(dr + "/model.mjb", Q[:, e].astype(float), ob) for e in range(N)])), 1)
    C = np.zeros((1001, N))
    for e in range(N):
        ch = [t for t in range(1, 1001) if G[t, e] > G[t - 1, e]]; end, last = 1000, 0
        for t in ch + [2000]:
            if t - last >= 500:
                if last + 500 <= 1000: end = last + 500
                break
            last = t
        low = np.flatnonzero(zo[:, e] < -.05)
        if len(low) and low[0] <= end: end = int(low[0])
        for t in ch:
            if t <= end: C[t:, e] += 1
    ix = [round(k * 12.5) for k in range(81)]
    return dict(goals=[round(float(C[i].mean()), 3) for i in ix], share=[round(float((C[i] > 0).mean()), 4) for i in ix], n=N)


if __name__ == "__main__":
    out = {d.rstrip("/").split("/")[-1]: curve(d) for d in sys.argv[2:]}
    for k, v in out.items(): print("GOALCURVE", k, v["goals"][-1], v["share"][-1], flush=True)
    json.dump(out, open(sys.argv[1], "w"))
