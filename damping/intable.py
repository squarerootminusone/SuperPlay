"""How deep the tool would sit in the table at the goals of recorded episodes (the unmet goal each got stuck on, and the
met ones): python intable.py REACH.json REC [REC ...]"""
import json, sys
from pathlib import Path
import mujoco, numpy as np
old = json.loads(Path(sys.argv[1]).read_text())
for rec in sys.argv[2:]:
    z = np.load(Path(rec) / "record.npz"); gp, gR = z["goal_pos"], z["goal_R"]; low = {True: [], False: []}; m = {}
    for c in old[Path(rec).name]:
        e, t = c["e"], c["t"]; m.setdefault(e, mujoco.MjModel.from_binary_path(str(Path(rec) / f"model_e{e}.mjb"))); mm = m[e]
        ob = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "obj"); R = gR[t, e].reshape(3, 3); L = []
        for k in range(mm.ngeom):
            if int(mm.geom_bodyid[k]) == ob and (mm.geom_contype[k] or mm.geom_conaffinity[k]):
                X = np.zeros(9); mujoco.mju_quat2Mat(X, mm.geom_quat[k]); s = mm.geom_size[k]
                up = np.abs((R @ X.reshape(3, 3))[2]); ty = mm.geom_type[k]
                if ty == mujoco.mjtGeom.mjGEOM_BOX:
                    ext = up @ s[:3]
                elif ty == mujoco.mjtGeom.mjGEOM_CAPSULE:          # axis z: half length plus the end cap
                    ext = up[2] * s[1] + s[0]
                else:                                             # cylinder, axis z
                    ext = up[2] * s[1] + s[0] * np.sqrt(max(1 - up[2] ** 2, 0.0))
                L.append((gp[t, e] + R @ mm.geom_pos[k])[2] - ext)
        low[c["met"]].append(min(L))
    for k in (False, True):
        v = np.array(low[k]); print("TABLE", Path(rec).name, "met" if k else "stuck", len(v), "in the table", round((v < 0).mean(), 3), "deeper than 2 cm", round((v < -.02).mean(), 3), flush=True)
