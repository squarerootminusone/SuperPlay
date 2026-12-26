"""Touchable surface of every body: rays into the posed hand, three poses, in body frames. -> surf_<hand>.npz"""
import sys, time, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import os
from hand import *
OUT = os.environ["HS_WORK"]
for h in HANDS:
    t = time.time(); m = load(h); d = mujoco.MjData(m); ps = poses(m, None); rows = {}
    d.qpos[:] = ps["open"]; mujoco.mj_forward(m, d); X0 = d.xmat.reshape(-1, 3, 3).copy()
    for name, q in ps.items():
        d.qpos[:] = q; mujoco.mj_forward(m, d)
        P, N, B, _ = raycast(m, d, 72, 150)
        for b in np.unique(B):
            k = B == b; R = d.xmat[b].reshape(3, 3)
            rows.setdefault(int(b), []).append(((P[k] - d.xpos[b]) @ R, N[k] @ R))
    out = {}
    for b, r in rows.items():
        p, n = (np.concatenate(x) for x in zip(*r)); i = thin(p, 0.0012)
        nm = m.body(b).name; out[nm + "|p"], out[nm + "|n"] = p[i].astype(np.float32), n[i].astype(np.float32)
        out[nm + "|palmar"] = (n[i] @ X0[b].T)[:, 0].astype(np.float32)     # normal along the palm's outward axis, open hand
    np.savez(f"{OUT}/surf_{h}.npz", **out)
    print(h, round(time.time() - t, 1), "s", {k[:-2]: len(v) for k, v in out.items() if k.endswith("|p")}, flush=True)
