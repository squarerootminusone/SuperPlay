"""The simulator side of the memo's bench test 5 for task.soft objects: the object rests on the table and a flat plate
on a vertical slide servo presses it down by a ramp to --depth, holds, and lifts off again. Prints the force against
deflection (plate force against plate travel past first contact), the loop's area (hysteresis), the set left after
release (the object's top height lost), and the peak force. MuJoCo C (float64); with --engine, also the full P2P scene
(Sharpa on the arm) with the object through the engine's capability check (nablaengine.model.capability).

  python tools/soft_squeeze.py OUT.json [--kinds tproll stressball spatula] [--depth 0.015] [--speed 0.01]
                               [--params tproll:k=300,floss=0.2 ...] [--engine]
"""
import argparse
import json
import xml.etree.ElementTree as ET

import numpy as np


def squeeze_xml(kind, p, plate_z, timestep):
    from handplay import soft_objects
    body, tendons = soft_objects.body_xml(kind, p)
    return f"""<mujoco><option timestep="{timestep}" integrator="implicitfast" cone="pyramidal"/>
<worldbody><geom name="table" type="plane" size="1 1 0.05" friction="0.5 0.005 0.0001" contype="0" conaffinity="3"/>
{body}
<body name="plate" pos="0 0 {plate_z}"><joint name="plate" type="slide" axis="0 0 1" damping="50"/>
<geom name="plate" type="box" size="0.12 0.12 0.005" mass="0.5" contype="1" conaffinity="2" friction="0.5 0.005 0.0001"/>
</body></worldbody>
<actuator><position name="plate" joint="plate" kp="20000" kv="400" ctrlrange="-1 1" forcerange="-500 500"/></actuator>
<sensor><actuatorfrc name="f" actuator="plate"/></sensor>
{f"<tendon>{tendons}</tendon>" if tendons else ""}</mujoco>"""


def top_height(m, d):
    """Highest point of the object's geoms (all but table and plate): each geom's extent along world z."""
    import mujoco
    G = mujoco.mjtGeom
    z = -1.0
    for g in range(m.ngeom):
        if m.geom(g).name in ("table", "plate"):
            continue
        R, s, t = d.geom_xmat[g].reshape(3, 3), m.geom_size[g], int(m.geom_type[g])
        if t == G.mjGEOM_SPHERE:
            e = s[0]
        elif t == G.mjGEOM_BOX:
            e = float(np.abs(R[2]) @ s)
        elif t == G.mjGEOM_CYLINDER:
            e = abs(R[2, 2]) * s[1] + (1 - R[2, 2] ** 2) ** 0.5 * s[0]
        else:
            e = float(m.geom_rbound[g])
        z = max(z, float(d.geom_xpos[g][2]) + e)
    return z


def run(kind, p, depth, speed, timestep=0.002, hold=1.0):
    import mujoco
    from handplay import soft_objects
    hx, hy, hz = soft_objects.half_sizes(kind, p)
    gap = 0.004
    z_top0 = 2 * hz if kind != "stressball" else 2 * p["radius"]
    plate0 = z_top0 + gap + 0.005
    m = mujoco.MjModel.from_xml_string(squeeze_xml(kind, p, plate0, timestep))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(int(1.0 / timestep)):                 # settle on the table, plate held up
        d.ctrl[0] = 0.0
        mujoco.mj_step(m, d)
    top0 = top_height(m, d)
    travel = gap + depth
    t_ramp = travel / speed
    rows, t = [], 0.0
    phases = (("down", t_ramp), ("hold", hold), ("up", t_ramp + gap / speed), ("rest", hold))
    for ph, dur in phases:
        for _ in range(int(dur / timestep)):
            if ph == "down":
                c = -speed * t
            elif ph == "hold":
                c = -travel
            elif ph == "up":
                c = -travel + speed * (t - t_ramp - hold)
            else:
                c = gap
            d.ctrl[0] = c
            mujoco.mj_step(m, d)
            t += timestep
            z = float(d.qpos[m.jnt_qposadr[m.joint("plate").id]])
            rows.append((ph, t, -z - gap, -float(d.sensordata[0])))
    top1 = top_height(m, d)
    defl = np.array([r[2] for r in rows])
    f = np.array([r[3] for r in rows])
    down = np.array([r[0] == "down" for r in rows])
    up = np.array([r[0] == "up" for r in rows])
    bins = np.linspace(0.0, depth, 7)[1:]
    curve = []
    for b in bins:
        i = np.argmin(np.abs(np.where(down, defl, 1e9) - b))
        j = np.argmin(np.abs(np.where(up, defl, 1e9) - b))
        curve.append(dict(defl_mm=round(1e3 * b, 2), f_down=round(float(f[i]), 3), f_up=round(float(f[j]), 3)))
    # hysteresis: the net work the plate puts in over the press-hold-release cycle (contact force only, f > 0)
    fc = np.maximum(f, 0.0)
    loop = float(np.sum(0.5 * (fc[1:] + fc[:-1]) * np.diff(defl)))
    return dict(kind=kind, params=p, depth_mm=1e3 * depth, speed_mm_s=1e3 * speed, curve=curve,
                peak_N=round(float(f.max()), 3), loop_mJ=round(1e3 * abs(loop), 4),
                set_mm=round(1e3 * (top0 - top1), 3), top0_mm=round(1e3 * top0, 2))


def engine_check(kind, params_text):
    """The P2P scene with the object: nablaengine's capability report (forest engine) and its sizes."""
    import dataclasses
    from handplay.task import HandplayConfig
    from nablaengine.model import capability
    from nablaengine.envs import convert
    cfg = dataclasses.replace(HandplayConfig(), hand="sharpa", arm="iiwa14", arm_x=-0.8, arm_z=-0.53, arm_pose="p2p",
                              arm_table=True, table="p2p", soft=kind, soft_params=params_text, cone="pyramidal")
    from handplay.env import HandPlay
    hp = HandPlay(cfg)
    xml, assets = hp.source()
    conv = convert.to_engine(xml, assets, **hp.convert_options())
    m = conv.model
    rep = capability.check_forest(m)
    print(rep.summary())
    print(rep.table())
    return dict(nbody=int(m.nbody), nv=int(m.nv), npair=int(m.npair), ntendon=int(m.ntendon), ok=rep.ok(),
                errors=[(f.code, f.what[:160]) for f in rep.errors()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--kinds", nargs="+", default=["tproll", "stressball", "spatula"])
    ap.add_argument("--depth", type=float, default=0.015)
    ap.add_argument("--speed", type=float, default=0.01)
    ap.add_argument("--params", nargs="*", default=[], help="kind:name=value,... overrides")
    ap.add_argument("--engine", action="store_true")
    a = ap.parse_args()
    from handplay import soft_objects
    over = dict(x.split(":", 1) for x in a.params)
    res = []
    for k in a.kinds:
        p = soft_objects.params(k, over.get(k, ""))
        depth = min(a.depth, 0.006) if k == "spatula" else a.depth
        for sp in (a.speed, a.speed / 4):
            r = run(k, p, depth, sp)
            print("SQUEEZE", json.dumps({x: r[x] for x in ("kind", "speed_mm_s", "peak_N", "loop_mJ", "set_mm")}),
                  json.dumps(r["curve"]))
            res.append(r)
        if a.engine:
            e = engine_check(k, over.get(k, ""))
            print("ENGINE", k, json.dumps(e))
            res.append(dict(kind=k, engine=e))
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
