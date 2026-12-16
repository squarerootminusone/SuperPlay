"""Play2Perfect's table (task.table=p2p, a box) against the endless plane in MuJoCo C: do the tools lie as still on it,
and do they fall off it. No engine, no GPU.

  python tools/tablecheck.py [--per 4] [--seconds 2]

Every pool distribution's first --per tools, lying at random yaw and +-6 cm (the task's starts), the arm held at its
start pose. rest: the tool's drift and tilt after --seconds. edge: the same tools with their centre 3 cm past each
side of the table; the share that ends more than 5 cm below the top, split by whether the centre of mass starts past the
edge (fell_com_off) or over the table (fell_com_on). One JSON line per table and test.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=2.0)
    a = ap.parse_args()
    import mujoco
    from handplay import p2p_objects, scene
    P = p2p_objects.pool(per_type=100, cylinders=True, types=p2p_objects.P2P_TYPES)
    b = scene.p2p_bounds(P)
    ids = np.concatenate([np.nonzero(P["dist"] == d)[0][:a.per] for d in np.unique(P["dist"])])
    kw = dict(timestep=0.02 / 3, arm="iiwa14", hand="sharpa", arm_x=-0.8, arm_z=-0.53, arm_table=False, cone="pyramidal", shape="p2p", p2p=b)
    q = None
    for name in ("plane", "p2p"):              # (arm against an endless plane: its links are below it, so it must not touch)
        xml = scene.p2p_arm_servo(scene.compose(**kw), None, scene.REAL_ARM_EFFORT)
        m = mujoco.MjModel.from_xml_string(scene.p2p_table(xml) if name == "p2p" else xml)
        L = scene.layout(m)
        if q is None:
            q = scene.pose0(m, L)
            q[L["base_q"]] = scene.arm_home(m, L, q, np.array([0.0, 0.0, 0.25]), scene.palm_down(),
                                            scene.P2P_ARM_POSE)[0]
            print(json.dumps({"forcerange": [m.actuator_forcerange[i, 1] for i in L["base_act"]]}))
        oq, ob = L["obj_q"], L["obj_body"]
        models = [scene.p2p_model(m, P, int(k)) for k in ids]
        for test in ("rest", "edge"):
            rng = np.random.default_rng(0)
            rows = []
            for k, mk in zip(ids, models):
                yaw = rng.uniform(-np.pi, np.pi)
                xy = rng.uniform(-0.06, 0.06, 2)
                if test == "edge":
                    side = rng.integers(4)
                    ax, sg = side // 2, 1 - 2 * (side % 2)
                    xy[ax] = sg * (scene.P2P_TABLE[ax] + 0.03)
                com = xy + P["com_x"][k] * np.array([np.cos(yaw), np.sin(yaw)])
                off = bool((np.abs(com) > np.array(scene.P2P_TABLE[:2])).any())
                d = mujoco.MjData(mk)
                d.qpos[:] = q
                d.qpos[oq:oq + 7] = [*xy, P["rest_z"][k] + 1e-3, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                d.ctrl[:] = L["read"] @ d.qpos
                n = []
                for _ in range(round(a.seconds / mk.opt.timestep)):
                    mujoco.mj_step(mk, d)
                    n.append(sum(ob in mk.geom_bodyid[d.contact[j].geom] for j in range(d.ncon)))
                R = d.xmat[ob].reshape(3, 3)
                rows.append((1e3 * np.linalg.norm(d.qpos[oq:oq + 2] - xy), np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0, 1))),
                             1e3 * (d.qpos[oq + 2] - P["rest_z"][k]), np.linalg.norm(d.qvel[L["obj_v"]:L["obj_v"] + 6]),
                             np.median(n), d.qpos[oq + 2] < -0.05, off))
            r = np.array(rows, float)
            cyl = P["cyl"][ids]
            out = {"table": name, "test": test, "tools": len(r)}
            if test == "edge":
                off = r[:, 6] > 0
                out.update(fell=float(r[:, 5].mean()), com_off=int(off.sum()), fell_com_off=float(r[off, 5].mean()),
                           fell_com_on=float(r[~off, 5].mean()))
            else:
                for nm, s in (("box_handles", ~cyl), ("cylinder_handles", cyl)):
                    out[nm] = {"drift_mm_p50_max": np.percentile(r[s, 0], [50, 100]).round(3).tolist(),
                               "tilt_deg_p50_max": np.percentile(r[s, 1], [50, 100]).round(3).tolist(),
                               "dz_mm_p50_min": np.percentile(r[s, 2], [50, 0]).round(3).tolist(),
                               "speed_max": round(float(r[s, 3].max()), 5), "contacts_p50": float(np.median(r[s, 4]))}
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
