"""How a G1 policy lifts and holds tools, from tools/g1rollouts.py rollouts (the kept tool worlds).

  python tools/g1toolgrip.py ROLLOUT_DIR [ROLLOUT_DIR ...] [--every 5]

Per rollout, over the kept tool worlds' live frames (every --every-th): how the tool is off the table (free: its lowest
corner 1 cm or more above where it started; levered: its centre 2 cm or more up with its lowest corner still within
5 mm of the table; down: neither), its tilt (the handle's axis against the horizontal) in free and levered frames, and
from MuJoCo C's mj_forward at the recorded states (tight solver): the share of frames with the hand on the tool, where
the hand pushes (the normal force on the handle and on the head, and where along the handle: the contact point's
distance from the handle's centre over its half length, in thirds), the share through palms and fingers, the share of
frames with both hands on it, and the table's share of the tool's normal force in levered frames. Also the reward per
step and its terms over those worlds.
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import TIGHT  # noqa: E402
from g1palm import body_class  # noqa: E402


def corners(m, ob, q, oq):
    """(8 k, 3) world corners of the object's contact boxes at qpos q."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q[oq + 3:oq + 7])
    R = R.reshape(3, 3)
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    out = []
    for g in np.flatnonzero((m.geom_bodyid == ob) & (m.geom_contype + m.geom_conaffinity > 0)):
        sz = m.geom_size[g]
        if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            hz = sz[1] + (sz[0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)
            sz = np.array([sz[0], sz[0], hz])
        G = np.zeros(9)
        mujoco.mju_quat2Mat(G, m.geom_quat[g])
        out.append(m.geom_pos[g] + (s * sz) @ G.reshape(3, 3).T)
    return q[oq:oq + 3] + np.concatenate(out) @ R.T, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    for run in a.runs:
        run = Path(run)
        z = np.load(run / "rollout.npz")
        info = json.loads((run / "rollout.json").read_text())
        names, oq = info["term_names"], info["obj_q"]
        W = {w["world"]: w for w in info["worlds"]}
        n = dict(frames=0, free=0, levered=0, down=0, touch=0, both=0)
        tilt = dict(free=[], levered=[])
        F = dict(handle=0.0, head=0.0, palm=0.0, finger=0.0, other=0.0, h0=0.0, h1=0.0, h2=0.0, table_lev=0.0, hand_lev=0.0)
        rew, terms, steps, worlds = 0.0, np.zeros(len(names)), 0, 0
        for j, e in enumerate(z["world"]):
            if W[int(e)]["kind"] != "tool":
                continue
            worlds += 1
            live = z["live"][:, j].astype(bool)
            rew += float(z["rew"][live, j].sum())
            terms += z["terms"][live, j].sum(0)
            steps += int(live.sum())
            mk = mujoco.MjModel.from_binary_path(str(run / f"model_{e}.mjb"))
            for k, v in TIGHT.items():
                setattr(mk.opt, k, v)
            d = mujoco.MjData(mk)
            ob = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_BODY, "obj")
            gh = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_GEOM, "obj_handle")
            gc = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_GEOM, "obj_hcyl")
            handle = gc if mk.geom_contype[gc] + mk.geom_conaffinity[gc] > 0 else gh
            half = float(mk.geom_size[handle][1] if handle == gc else mk.geom_size[handle][0])
            q0 = z["qpos"][0, j]
            c0, _ = corners(mk, ob, q0, oq)
            low0, zc0 = c0[:, 2].min(), q0[oq + 2]
            for t in np.flatnonzero(live)[::a.every]:
                q = z["qpos"][t, j]
                c, R = corners(mk, ob, q, oq)
                up_low, up_c = c[:, 2].min() - low0, q[oq + 2] - zc0
                st = "free" if up_low >= 0.01 else "levered" if (up_c >= 0.02 and up_low < 0.005) else "down"
                n["frames"] += 1
                n[st] += 1
                if st != "down":
                    tilt[st].append(np.degrees(np.arcsin(min(1.0, abs(R[2, 0])))))
                d.qpos[:] = q
                d.qvel[:] = z["qvel"][t, j]
                if "ctrl" in z:
                    d.ctrl[:] = z["ctrl"][t, j]
                mujoco.mj_forward(mk, d)
                f6 = np.zeros(6)
                sides = set()
                for i in range(d.ncon):
                    con = d.contact[i]
                    g1, g2 = con.geom1, con.geom2
                    b1, b2 = mk.geom_bodyid[g1], mk.geom_bodyid[g2]
                    if ob not in (b1, b2):
                        continue
                    og, other = (g1, b2) if b1 == ob else (g2, b1)
                    nm = mujoco.mj_id2name(mk, mujoco.mjtObj.mjOBJ_BODY, other) or ""
                    mujoco.mj_contactForce(mk, d, i, f6)
                    fn = abs(f6[0])
                    if nm in ("world", "") or "table" in nm:
                        if st == "levered":
                            F["table_lev"] += fn
                        continue
                    if st == "levered":
                        F["hand_lev"] += fn
                    if "left" in nm:
                        sides.add("left")
                    elif "right" in nm:
                        sides.add("right")
                    F[body_class(nm)] += fn
                    if og == mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_GEOM, "obj_head"):
                        F["head"] += fn
                    else:
                        F["handle"] += fn
                        xb = (R.T @ (con.pos - q[oq:oq + 3]))[0]
                        F["h%d" % min(2, int(3 * abs(xb) / half))] += fn
                n["touch"] += bool(sides)
                n["both"] += len(sides) == 2
        fr = max(n["frames"], 1)
        part = F["handle"] + F["head"] or 1.0
        hand = F["palm"] + F["finger"] + F["other"] or 1.0
        med = lambda x: round(float(np.median(x)), 1) if x else None
        out = dict(run=str(run), worlds=worlds, frames=n["frames"],
                   state={k: round(n[k] / fr, 3) for k in ("free", "levered", "down")},
                   tilt_deg_median=dict(free=med(tilt["free"]), levered=med(tilt["levered"])),
                   touch=round(n["touch"] / fr, 3), both_hands=round(n["both"] / max(n["touch"], 1), 3),
                   force_on=dict(handle=round(F["handle"] / part, 3), head=round(F["head"] / part, 3)),
                   handle_thirds_from_centre=[round(F["h%d" % i] / (F["handle"] or 1.0), 3) for i in range(3)],
                   force_by=dict(palm=round(F["palm"] / hand, 3), finger=round(F["finger"] / hand, 3), other=round(F["other"] / hand, 3)),
                   table_share_levered=round(F["table_lev"] / ((F["table_lev"] + F["hand_lev"]) or 1.0), 3),
                   reward_per_step=round(rew / max(steps, 1), 3),
                   terms_per_step={k: round(float(v / max(steps, 1)), 3) for k, v in zip(names, terms)})
        print("G1TOOLGRIP " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
