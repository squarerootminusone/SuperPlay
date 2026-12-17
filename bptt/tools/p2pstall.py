"""What Play2Perfect's reward (task.reward=p2p) pays while a policy stalls, from recordings (tools/record.py) of chained goals,
first 20 s of each episode. Stall, as in tools/stat56.py: 10 s (500 steps) pass without a new goal; fall: the tool drops 5 cm
below the table top first. For the 10 s of each stall and for the stretches that end in a goal it gives
  lifted    share of steps after the 10 cm lift (closer can pay only then, reach and lift only before)
  paid      share of steps on which reach (before the lift) or closer (after it) pays more than 0: with task.p2p_progress=record
            these are the only steps where the reward has a gradient towards the goal; elsewhere its only gradient is the
            speed penalty's, towards holding still
  per_step  mean of each reward term per step
  above_cm  how far the farthest keypoint sits above its best distance since the last goal (median of the steps)
  kp_cm, rot_deg  the farthest keypoint's distance and the angle left, median of the steps
  tool_cm_s, joint_rad_s  the tool's speed and the joints' RMS speed, median of the steps
  python tools/p2pstall.py REC_DIR [REC_DIR ...]"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np


def stats(rows):
    if not rows:
        return {"n": 0}
    A = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "per_step"}
    out = {"n": len(rows), **{k: round(float(np.median(v)), 3) for k, v in A.items()}}
    out["per_step"] = {k: round(float(np.mean([r["per_step"][k] for r in rows])), 3) for k in rows[0]["per_step"]}
    return out


def one(d):
    d = Path(d)
    z, meta = np.load(d / "record.npz"), json.loads((d / "record.json").read_text())
    names = meta["term_names"]
    m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
    jo = [j for j in range(m.njnt) if m.jnt_bodyid[j] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")][0]
    qa, va = m.jnt_qposadr[jo], m.jnt_dofadr[jo]
    rob = [m.jnt_dofadr[j] for j in range(m.njnt) if m.jnt_type[j] in (2, 3)]      # hinge and slide joints: the robot
    T = 1001
    G, km, rot = z["goals"][:T], z["kpmax"][:T], np.degrees(z["rot"][:T])
    terms, oz = z["terms"][:T - 1], z["qpos"][:T, :, qa + 2]
    tsp = 100 * np.linalg.norm(z["qvel"][:T, :, va:va + 3], axis=-1)
    jsp = np.sqrt((z["qvel"][:T][:, :, rob] ** 2).mean(-1))
    lifted = np.maximum.accumulate(oz - oz[0] > 0.10, 0)
    ix = {k: names.index(k) for k in names}
    stall, good, kinds, ngoal = [], [], [], []
    for e in range(G.shape[1]):
        ch = [t for t in range(1, T) if G[t, e] > G[t - 1, e]]
        low = np.flatnonzero(oz[:, e] < -0.05)
        end, kind, last = T - 1, "running", 0
        for t in ch + [2 * T]:
            if t - last >= 500:
                if last + 500 <= T - 1:
                    end, kind = last + 500, "stall"
                break
            last = t
        if len(low) and low[0] <= end:
            end, kind = int(low[0]), "fall"
        kinds.append(kind)
        ngoal.append(sum(t <= end for t in ch))
        segs = [(a, c, "good") for a, c in zip([0] + ch, ch) if c <= end]
        if kind == "stall":
            segs.append((end - 500, end, "stall"))
        for a, c, k in segs:
            s = slice(a, c)
            rec = np.minimum.accumulate(km[a:c, e])        # a is the start or a goal: the records restart there
            L = lifted[s, e]
            pay = np.where(L, terms[s, e, ix["closer"]] > 0, terms[s, e, ix["reach"]] > 0)
            r = dict(lifted=float(L.mean()), paid=float(pay.mean()), above_cm=float(np.median(100 * (km[s, e] - rec))),
                     kp_cm=float(np.median(100 * km[s, e])), rot_deg=float(np.median(rot[s, e])),
                     tool_cm_s=float(np.median(tsp[s, e])), joint_rad_s=float(np.median(jsp[s, e])),
                     per_step={n: float(terms[s, e, ix[n]].mean()) for n in names})
            (stall if k == "stall" else good).append(r)
    kinds = np.array(kinds)
    return {"dir": str(d), "update": meta["update"], "episodes": len(kinds), "goals_20s": float(np.mean(ngoal)),
            "stall": float((kinds == "stall").mean()), "fall": float((kinds == "fall").mean()),
            "stalls": stats(stall), "to_a_goal": stats(good)}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(one(p)), flush=True)
