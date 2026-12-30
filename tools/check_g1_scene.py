"""Checks of the G1 two-hand scene (handplay.g1) in MuJoCo C, without the engine (a login node):

  python tools/check_g1_scene.py [--out out/g1check.json]

1. The model compiles; bodies and dofs (raw, and as the engine's converter fuses jointless bodies), actuators, pairs.
2. The arms' home pose by inverse kinematics: both palms over the table, palm down; the residual.
3. Static hold: the servos hold the home pose for 2 s under gravity (no gravity compensation), the object out of the
   way; the sag at each palm, the largest share of a torque limit any arm servo uses.
4. Shapes in contact at home (penetration deeper than 1 mm), cross-side and with the table.
5. Each object kind on the table (scene.p2p_model's copy per pool object): rests at its rest height after 1.5 s.
6. Lift budget: for each object, the static torque one wrist pitch joint would need to hold it in the palm, against
   the 5 N m limit (a rough lower bound: the object's weight at its centre's distance from the wrist axis)."""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handplay import g1, scene, two_hand_objects as tho  # noqa: E402

HAND_KW = dict(timestep=1 / 150, self_pairs="env", hand_shapes="enclose", cone="pyramidal")
MU_REST, MU_TIP = 0.5, 1.0


def make(P, cross="tips", table=None, robot_x=g1.ROBOT_X, robot_z=g1.ROBOT_Z, lean=g1.LEAN,
         mount_roll=g1.MOUNT_ROLL, torso_col=False, base="welded", hand_shapes="enclose", leg_gains="mjlab",
         floor_geom="plane"):
    b = dict(scene.p2p_bounds(P), capsule=True)
    kw = dict(HAND_KW, hand_shapes=hand_shapes)
    hand = scene.set_friction(scene.compose(hand="sharpa", **kw), MU_REST, MU_TIP)
    extra = dict(base=base, leg_gains=leg_gains, floor_geom=floor_geom) if base != "welded" else {}
    xml = g1.build(scene.p2p_body(b, MU_REST), hand, mu=MU_REST, cross=cross, table=table, robot_x=robot_x,
                   robot_z=robot_z, lean=lean, mount_roll=mount_roll, torso_col=torso_col, **extra)
    if hand_shapes == "exact":
        from handplay import sharpa
        xml = sharpa.with_surfaces(xml, "sharpa", hand_shapes)
    return xml, mujoco.MjModel.from_xml_string(xml)


def hold_ctrl(m, d):
    """Servo targets that hold d's pose (joint servos read their joint; the pad servo 0)."""
    u = np.zeros(m.nu)
    for i in range(m.nu):
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            u[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
    return u


def put_obj(m, d, xyz, quat=(1, 0, 0, 0)):
    a = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
    v = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
    d.qpos[a:a + 3] = xyz
    d.qpos[a + 3:a + 7] = quat
    d.qvel[v:v + 6] = 0
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--cross", default="tips")
    ap.add_argument("--base", default="welded", choices=("welded", "free"))
    ap.add_argument("--hand_shapes", default="enclose")
    ap.add_argument("--torso_col", action="store_true")
    ap.add_argument("--elbow_down", action="store_true")
    ap.add_argument("--palm_y", type=float, default=0.15)
    ap.add_argument("--palm_x", type=float, default=-0.05)
    ap.add_argument("--palm_z", type=float, default=0.15)
    a = ap.parse_args()
    out = {}
    P = tho.pool()
    out["pool"] = tho.describe(P)
    xml, m = make(P, a.cross, torso_col=a.torso_col, base=a.base, hand_shapes=a.hand_shapes)
    out["counts"] = g1.counts(m)
    print("counts", out["counts"], flush=True)
    d = mujoco.MjData(m)
    if a.base == "free":
        q_st, z_stand, foot_z0 = g1.stand_qpos(m)
        d.qpos[:] = q_st
        out["stand"] = dict(z_stand=round(z_stand, 4), foot_z0=round(foot_z0, 4))
        print("stand", out["stand"], flush=True)
    put_obj(m, d, [0.0, 2.0, 0.5])                     # out of the way (it falls; the check ignores it)
    palm = {"left": [a.palm_x, a.palm_y, a.palm_z], "right": [a.palm_x, -a.palm_y, a.palm_z]}
    g1.home(m, d, palm, elbow_down=a.elbow_down)
    res = {}
    for side in g1.SIDES:
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(side))
        res[side] = dict(pos_err_mm=round(1e3 * float(np.linalg.norm(d.site_xpos[s] - palm[side])), 2),
                         q=[round(float(d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]]), 3)
                            for n in g1.arm_joints(side)])
    out["home"] = res
    print("home", res, flush=True)
    # contacts at home
    mujoco.mj_forward(m, d)
    pen = []
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist < -1e-3:
            pen.append((m.geom(c.geom1).name or str(c.geom1), m.geom(c.geom2).name or str(c.geom2), round(1e3 * float(c.dist), 2)))
    out["home_penetration_mm"] = pen[:40]
    print("penetrations at home", len(pen), pen[:10], flush=True)
    # static hold
    q0 = d.qpos.copy()
    d.ctrl[:] = hold_ctrl(m, d)
    sites = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(s)) for s in g1.SIDES}
    p0 = {s: d.site_xpos[sites[s]].copy() for s in g1.SIDES}
    arm_act = [i for i in range(m.nu) if m.actuator(i).name.startswith("A_")]
    lim = np.abs(m.actuator_forcerange[arm_act]).max(1)
    share = np.zeros(len(arm_act))
    n = int(round(2.0 / m.opt.timestep))
    for t in range(n):
        mujoco.mj_step(m, d)
        if t >= n - int(round(0.5 / m.opt.timestep)):     # the static share: the last 0.5 s
            share = np.maximum(share, np.abs(d.actuator_force[arm_act]) / lim)
    sag = {s: round(1e3 * float(np.linalg.norm(d.site_xpos[sites[s]] - p0[s])), 2) for s in g1.SIDES}
    worst = int(np.argmax(share))
    out["hold"] = dict(palm_sag_mm=sag, max_limit_share=round(float(share.max()), 3),
                       at=m.actuator(arm_act[worst]).name,
                       share=[(m.actuator(i).name, round(float(x), 3)) for i, x in zip(arm_act, share)])
    print("hold", out["hold"]["palm_sag_mm"], out["hold"]["max_limit_share"], out["hold"]["at"], flush=True)
    # each kind resting on the table, the palms raised and spread out of its way
    dh = mujoco.MjData(m)
    put_obj(m, dh, [0.0, 2.0, 0.5])
    g1.home(m, dh, {"left": [-0.1, 0.35, 0.40], "right": [-0.1, -0.35, 0.40]})
    q0 = dh.qpos.copy()
    rest = []
    for kind in range(len(tho.KINDS)):
        ks = np.flatnonzero(P["kind"] == kind)[:3]
        for k in ks:
            mk = scene.p2p_model(m, P, int(k))
            dk = mujoco.MjData(mk)
            dk.qpos[:] = q0
            dk.ctrl[:] = hold_ctrl(mk, dk)
            put_obj(mk, dk, [0.05, 0.0, float(P["rest_z"][k]) + 0.01])
            for _ in range(int(round(1.5 / mk.opt.timestep))):
                mujoco.mj_step(mk, dk)
            ob = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_BODY, "obj")
            rest.append(dict(kind=tho.KINDS[kind], k=int(k), rest_z=round(float(P["rest_z"][k]), 4),
                             z=round(float(dk.xpos[ob][2]), 4), xy_drift_mm=round(1e3 * float(np.linalg.norm(dk.xpos[ob][:2] - [0.05, 0])), 2),
                             speed=round(float(np.linalg.norm(dk.cvel[ob])), 4), ncon=int(dk.ncon)))
    out["rest"] = rest
    for r in rest:
        print("rest", r, flush=True)
    # lift budget for one wrist (pitch, 5 N m): weight x (palm-to-wrist 0.10 m + the object's half thickness)
    half_t = np.where(P["cyl"], P["cyl_size"][:, 0], P["box"].min(1))
    tau = P["mass"] * 9.81 * (0.10 + half_t)
    out["one_wrist_torque_Nm"] = {k: [round(float(np.percentile(tau[P["kind"] == i], q)), 2) for q in (5, 50, 95)]
                                  for i, k in enumerate(tho.KINDS) if (P["kind"] == i).any()}
    print("one-wrist static torque p5/p50/p95 (limit 5 N m)", out["one_wrist_torque_Nm"], flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
        Path(a.out).with_suffix(".xml").write_text(xml)
    print("G1CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
