"""Does the arm hit the table in the episodes without a goal? From a recording (tools/record.py rollout), every control
step of every world in its first 20 s (and of the zero-goal worlds over the whole recording) is put through MuJoCo C
(mj_forward at the recorded qpos) and its contacts sorted into: arm link with the table, hand (palm or finger) with the
table, tool with the table. Arm bodies are the iiwa 14's links link0..link7 (handplay.scene).
Reports, for zero-goal and goal-reaching worlds: share with any arm-table contact, its first time, contact steps,
deepest penetration, and the tool kind.
  python tools/armtable.py REC_DIR [--procs 64]"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

G = {}


def init(d):
    m = mujoco.MjModel.from_binary_path(str(Path(d) / "model.mjb"))
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    table_b = {b for b, n in enumerate(names) if "table" in n.lower()}
    table_g = {g for g in range(m.ngeom) if m.geom_bodyid[g] in table_b or "table" in gname[g].lower()
               or (m.geom_bodyid[g] == 0 and m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE))}
    import re
    arm_b = {b for b, n in enumerate(names) if re.fullmatch(r"link[0-7]", n)}       # the iiwa 14's links (scene.arm)
    assert len(arm_b) >= 7, f"arm links not found among {names}"
    G.update(m=m, d=mujoco.MjData(m), obj=obj, table_g=table_g, arm_b=arm_b, names=names)
    return names, sorted(table_g), sorted(arm_b)


def scan(args):
    q, = args
    m, d = G["m"], G["d"]
    out = np.zeros((len(q), 4), np.float32)          # arm-table, hand-table, tool-table, deepest arm-table penetration (m)
    for i, x in enumerate(q):
        d.qpos[:] = x
        mujoco.mj_forward(m, d)
        for c in range(d.ncon):
            con = d.contact[c]
            g1, g2 = con.geom1, con.geom2
            if g1 in G["table_g"]:
                g1, g2 = g2, g1
            elif g2 not in G["table_g"]:
                continue
            b = m.geom_bodyid[g1]
            if b == G["obj"]:
                out[i, 2] = 1
            elif b in G["arm_b"]:
                out[i, 0] = 1
                out[i, 3] = max(out[i, 3], -con.dist)
            elif b != 0 and g1 not in G["table_g"]:
                out[i, 1] = 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--procs", type=int, default=64)
    a = ap.parse_args()
    d = Path(a.rec)
    names, tg, ab = init(d)
    z = np.load(d / "record.npz")
    q, goals = z["qpos"], z["goals"]
    eps = json.loads((d / "record.json").read_text())["episodes"]
    T, N = q.shape[0], q.shape[1]
    T20 = min(T, 1001)
    zero20 = goals[T20 - 1] == 0
    zero_all = goals[-1] == 0
    jobs = [(e, 0, T20 if not zero_all[e] else T) for e in range(N)]
    with Pool(a.procs, initializer=init, initargs=(str(d),)) as P:
        res = P.map(scan, [((q[s:t, e].astype(np.float64)),) for e, s, t in jobs], chunksize=1)
    dt = json.loads((d / "record.json").read_text())["dt"]

    def summ(sel, horizon):
        rows = []
        for e in np.flatnonzero(sel):
            r = res[e][:horizon]
            hit = np.flatnonzero(r[:, 0])
            rows.append(dict(e=int(e), kind=eps[e]["kind"], arm=bool(len(hit)), first_s=round(float(hit[0] * dt), 2) if len(hit) else None,
                             steps=int(len(hit)), pen_mm=round(float(1000 * r[:, 3].max()), 1), hand=int(r[:, 1].sum()),
                             goals=int(goals[min(horizon, T) - 1, e])))
        n = len(rows)
        return dict(n=n, arm_share=round(sum(r["arm"] for r in rows) / max(n, 1), 3),
                    median_arm_steps=float(np.median([r["steps"] for r in rows if r["arm"]])) if any(r["arm"] for r in rows) else 0,
                    median_first_s=float(np.median([r["first_s"] for r in rows if r["arm"]])) if any(r["arm"] for r in rows) else None,
                    rows=rows)
    out = {"dir": d.name, "envs": N, "steps": T, "arm_bodies": [names[b] for b in ab], "table_geoms": len(tg),
           "zero_goal_20s": summ(zero20, T20), "goal_20s": {k: v for k, v in summ(~zero20, T20).items() if k != "rows"},
           "zero_goal_whole": summ(zero_all, T)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
