"""Where a G1 two-hand policy holds the object, and what each object kind pays, from tools/g1rollouts.py rollouts.

  python tools/g1palm.py ROLLOUT_DIR [ROLLOUT_DIR ...] [--every 5] [--lift_cm 2]

Per rollout and object kind, over the kept worlds' frames with the object lifted (>= --lift_cm above its start):
the share of the object's normal force (MuJoCo C mj_forward on the recorded states, tight solver) through the palms,
the fingers and the rest of the robot (wrists, forearms, torso), the share of such frames with a palm on the object,
and the share with both hands on it. From all worlds: the share lifted. From the kept worlds: the reward per step and
its terms (the recorded env.reward and its terms).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import TIGHT  # noqa: E402
FINGER = re.compile(r"thumb|index|middle|ring|pinky|finger|DP|MP|PP")


def body_class(name):
    """palm: the Sharpa's palm link (<side>_hand_C_MC) and its pinky metacarpal (<side>_pinky_MC, part of the palm);
    finger: the finger links; other: wrists, forearms, torso."""
    if name.endswith(("hand_C_MC", "pinky_MC")) or "palm" in name:
        return "palm"
    if FINGER.search(name):
        return "finger"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--lift_cm", type=float, default=2.0)
    a = ap.parse_args()
    seen = {}
    for run in a.runs:
        run = Path(run)
        z = np.load(run / "rollout.npz")
        info = json.loads((run / "rollout.json").read_text())
        names, oq = info["term_names"], info["obj_q"]
        W = {w["world"]: w for w in info["worlds"]}
        out = {}
        for kind in sorted({w["kind"] for w in info["worlds"]}):
            allw = [w for w in info["worlds"] if w["kind"] == kind]
            lifted = float(np.mean([w["lift_cm"] >= a.lift_cm for w in allw]))
            F = dict(palm=0.0, finger=0.0, other=0.0)
            held = palm_on = both = 0
            rew, terms, steps = 0.0, np.zeros(len(names)), 0
            for j, e in enumerate(z["world"]):
                if W[int(e)]["kind"] != kind:
                    continue
                live = z["live"][:, j].astype(bool)
                rew += float(z["rew"][live, j].sum())
                terms += z["terms"][live, j].sum(0)
                steps += int(live.sum())
                mk = mujoco.MjModel.from_binary_path(str(run / f"model_{e}.mjb"))
                for k, v in TIGHT.items():
                    setattr(mk.opt, k, v)
                d = mujoco.MjData(mk)
                ob = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_BODY, "obj")
                z0 = z["qpos"][0, j, oq + 2]
                for t in np.flatnonzero(live)[::a.every]:
                    q = z["qpos"][t, j]
                    if 100 * (q[oq + 2] - z0) < a.lift_cm:
                        continue
                    d.qpos[:] = q
                    d.qvel[:] = z["qvel"][t, j]
                    if "ctrl" in z:
                        d.ctrl[:] = z["ctrl"][t, j]
                    mujoco.mj_forward(mk, d)
                    held += 1
                    f6 = np.zeros(6)
                    got, sides = set(), set()
                    for i in range(d.ncon):
                        c = d.contact[i]
                        b1, b2 = mk.geom_bodyid[c.geom1], mk.geom_bodyid[c.geom2]
                        if ob not in (b1, b2):
                            continue
                        other = b2 if b1 == ob else b1
                        nm = mujoco.mj_id2name(mk, mujoco.mjtObj.mjOBJ_BODY, other) or ""
                        if nm in ("world", "") or "table" in nm:
                            continue
                        mujoco.mj_contactForce(mk, d, i, f6)
                        cl = body_class(nm)
                        seen[nm] = cl
                        F[cl] += abs(f6[0])
                        got.add(cl)
                        sides.add("left" if "left" in nm else "right" if "right" in nm else "?")
                    palm_on += "palm" in got
                    both += {"left", "right"} <= sides
            tot = sum(F.values()) or 1.0
            out[kind] = dict(worlds=len(allw), lifted=round(lifted, 3), held_frames=held,
                             force_share={k: round(v / tot, 3) for k, v in F.items()},
                             palm_on=round(palm_on / max(held, 1), 3), both_hands=round(both / max(held, 1), 3),
                             reward_per_step=round(rew / max(steps, 1), 3),
                             terms_per_step={n: round(float(v / max(steps, 1)), 3) for n, v in zip(names, terms)})
        print("G1PALM " + json.dumps(dict(run=str(run), kinds=out)), flush=True)
    print("BODIES " + json.dumps(seen), flush=True)


if __name__ == "__main__":
    main()
