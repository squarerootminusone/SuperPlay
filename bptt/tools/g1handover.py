"""Where G1 tool chains stall: per goal of the kept tool worlds of tools/g1rollouts.py rollouts.

  python tools/g1handover.py ROLLOUT_DIR [ROLLOUT_DIR ...] [--reach ../out/reach_main.npz] [--every 3]

A goal is a handover when the reach map puts it in one hand's own zone and the object's position when the goal was
set (the previous goal) in the other hand's own zone (the bank's definition: left only -> right only or back); for the
first goal, when it is in the own zone of the hand on the other side from the start (left on +y). Per goal: whether it was reached, which hand held the object when the goal was set (the hand touching it, from
MuJoCo C's mj_forward on the recorded states), whether the other hand touched it before the goal ended, the other
palm's closest approach to the object's centre, and the closest the object came to the goal (mean keypoint distance).
Prints, for handover goals and the rest: count, share reached, share with the second hand on the object, and medians.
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
from handplay import g1  # noqa: E402
from handplay.g1goals import Reach  # noqa: E402


def touching(m, d, ob):
    """The sides of the hands touching body ob."""
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if ob not in (b1, b2):
            continue
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2 if b1 == ob else b1) or ""
        if nm.startswith("left"):
            out.add("left")
        elif nm.startswith("right"):
            out.add("right")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--reach", default="../out/reach_main.npz")
    ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    reach = Reach(a.reach)
    for run in a.runs:
        run = Path(run)
        z = np.load(run / "rollout.npz")
        info = json.loads((run / "rollout.json").read_text())
        oq = info["obj_q"]
        W = {w["world"]: w for w in info["worlds"]}
        rows = []
        for j, e in enumerate(z["world"]):
            if W[int(e)]["kind"] != "tool":
                continue
            m = mujoco.MjModel.from_binary_path(str(run / f"model_{e}.mjb"))
            for k, v in TIGHT.items():
                setattr(m.opt, k, v)
            d = mujoco.MjData(m)
            ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
            ps = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(s)) for s in ("left", "right")}
            live = np.flatnonzero(z["live"][:, j])
            if not len(live):
                continue
            goals = z["goals"][live, j]
            # goal segments: from the step a goal is set to the step it is reached (or the episode's end)
            cuts = [0] + list(np.flatnonzero(np.diff(goals) > 0) + 1) + [len(live)]
            last_ex = 0
            for g0, g1_ in zip(cuts[:-1], cuts[1:]):
                ts = live[g0:g1_]
                if len(ts) < 2:
                    continue
                gp = z["goal_pos"][ts[0], j].astype(np.float64)
                p0 = z["qpos"][ts[0], j, oq:oq + 3].astype(np.float64)
                zg, z0 = int(reach.zone(gp[None])[0]), int(reach.zone(p0[None])[0])
                if g0 == 0:                            # from the start (on the table, in no hand's zone): the nearer hand's
                    last_ex = 1 if p0[1] > 0 else 2    # side (the left hand on +y)
                elif z0 in (1, 2):
                    last_ex = z0
                hand = (last_ex == 1 and zg == 2) or (last_ex == 2 and zg == 1)
                if zg in (1, 2):
                    last_ex = zg
                holder, seen, other_min = None, set(), np.inf
                for t in ts[::a.every]:
                    d.qpos[:] = z["qpos"][t, j]
                    d.qvel[:] = z["qvel"][t, j]
                    mujoco.mj_forward(m, d)
                    tch = touching(m, d, ob)
                    if holder is None and len(tch) == 1:
                        holder = next(iter(tch))
                    seen |= tch
                    if holder is not None:
                        other = "right" if holder == "left" else "left"
                        other_min = min(other_min, float(np.linalg.norm(d.site_xpos[ps[other]] - d.xpos[ob])))
                reached = g1_ < len(live) or (z["goals"][live[-1], j] > goals[g0])
                rows.append(dict(handover=hand, reached=bool(reached), first=g0 == 0, holder=holder,
                                 second=holder is not None and len(seen) == 2, other_cm=100 * other_min,
                                 closest_cm=float(100 * z["kp"][ts, j].min()), steps=len(ts)))
        out = dict(run=str(run), goals=len(rows))
        for name, sel in (("handover", lambda r: r["handover"]), ("other", lambda r: not r["handover"])):
            R = [r for r in rows if sel(r)]
            if not R:
                continue
            held = [r for r in R if r["holder"] is not None]
            med = lambda x: round(float(np.median(x)), 1) if len(x) else None
            out[name] = dict(n=len(R), reached=round(np.mean([r["reached"] for r in R]), 3),
                             first_goal_share=round(np.mean([r["first"] for r in R]), 3),
                             held=round(len(held) / len(R), 3),
                             second_hand_on=round(np.mean([r["second"] for r in held]), 3) if held else None,
                             other_palm_closest_cm=med([r["other_cm"] for r in held]),
                             closest_to_goal_cm=med([r["closest_cm"] for r in R]),
                             closest_to_goal_cm_unreached=med([r["closest_cm"] for r in R if not r["reached"]]))
        print("G1HANDOVER " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
