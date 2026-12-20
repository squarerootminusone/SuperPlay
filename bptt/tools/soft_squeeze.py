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


LYING = "0.70710678 0 0.70710678 0"
SETTLE = 5.0           # s the object rests before the press (it must be still: soft_squeeze reports still_m_s)
OBJ_CONTACT = ""        # "SOLIMP[;SOLREF]" of the object's contacts, as P2P's task.obj_solimp / task.obj_solref


def squeeze_xml(kind, p, timestep):
    """The rig: the object and a plate (or, for the spatula, a narrow probe over the blade's tip) on a vertical slide
    servo, gravity-compensated. The toilet roll lies on its side (squeezed across, as a hand does), the stress ball sits
    on the table, the spatula's handle is clamped in the air (no free joint) and the probe bends the blade."""
    import re
    from handplay import soft_objects, scene
    body, tendons = soft_objects.body_xml(kind, p, scene.obj_contact(OBJ_CONTACT))
    if kind == "tproll":
        body = re.sub(r'<body name="obj" pos="[^"]*"', f'<body name="obj" pos="0 0 {p["r_out"]}" quat="{LYING}"', body, 1)
        plate = dict(size="0.12 0.12 0.005", x=0.0, top=2 * p["r_out"])
    elif kind == "stressball":
        if BALL_FACE_UP:   # an icosahedron face on the squeeze axis (its stable rest): three spokes per side from
            # first contact, the next three about 9 mm later per side
            body = re.sub(r'<body name="obj" pos="([^"]*)"',
                          r'<body name="obj" pos="\1" quat="0.45970084 -0.62796303 0.62796303 0"', body, 1)
        if BALL_HOLD:      # held to a vertical slide (a real round ball centred between plates does not roll)
            body = body.replace('<freejoint name="obj"/>', '<joint name="obj_z" type="slide" axis="0 0 1"/>')
        plate = dict(size="0.12 0.12 0.005", x=0.0, top=2 * p["radius"])
    else:
        body = body.replace('<freejoint name="obj"/>', "")
        body = re.sub(r'<body name="obj" pos="[^"]*"', '<body name="obj" pos="0 0 0.1"', body, 1)
        tip = p["handle_x"] + 2 * p["blade_x"] * p["n_blade"]
        plate = dict(size=f"0.004 {p['blade_y'] + 0.01} 0.003", x=tip - 0.008, top=0.1 + p["blade_z"])
    hz = float(plate["size"].split()[2])
    zp = plate["top"] + 0.01 + hz
    xml = f"""<mujoco><compiler angle="radian"/>{soft_objects.SIZE_USER if soft_objects.needs_user(p) else ""}<option timestep="{timestep}" integrator="implicitfast" cone="pyramidal"/>
<worldbody><geom name="table" type="plane" size="1 1 0.05" friction="0.5 0.005 0.0001" contype="0" conaffinity="3"/>
{body}
<body name="plate" pos="{plate['x']} 0 {zp}" gravcomp="1"><joint name="plate" type="slide" axis="0 0 1" damping="20"/>
<geom name="plate" type="box" size="{plate['size']}" mass="0.2" contype="1" conaffinity="2" friction="0.5 0.005 0.0001"/>
</body></worldbody>
<actuator><position name="plate" joint="plate" kp="20000" kv="300" ctrlrange="-1 1" forcerange="-1000 1000"/></actuator>
{f"<tendon>{tendons}</tendon>" if tendons else ""}</mujoco>"""
    return xml, zp - hz


def plate_force(m, d, pg):
    """Total normal force of the contacts on the plate geom pg, N."""
    import mujoco
    f6, tot = np.zeros(6), 0.0
    for j in range(d.ncon):
        c = d.contact[j]
        if pg in (c.geom1, c.geom2):
            mujoco.mj_contactForce(m, d, j, f6)
            tot += f6[0]
    return tot


def object_top(m, d, pg, x=None):
    """Highest point of the object's geoms (not the table or plate); with x, only geoms within 1 cm of x along x."""
    import mujoco
    G = mujoco.mjtGeom
    z = -1.0
    for g in range(m.ngeom):
        if g == pg or m.geom(g).name == "table":
            continue
        if x is not None and abs(float(d.geom_xpos[g][0]) - x) > 0.01 + float(m.geom_size[g][0]):
            continue
        R, sz, t = d.geom_xmat[g].reshape(3, 3), m.geom_size[g], int(m.geom_type[g])
        if t == G.mjGEOM_SPHERE:
            e = sz[0]
        elif t == G.mjGEOM_BOX:
            e = float(np.abs(R[2]) @ sz)
        elif t == G.mjGEOM_CYLINDER:
            e = abs(R[2, 2]) * sz[1] + max(0.0, 1 - R[2, 2] ** 2) ** 0.5 * sz[0]
        elif t == G.mjGEOM_CAPSULE:
            e = abs(R[2, 2]) * sz[1] + sz[0]
        else:
            e = float(m.geom_rbound[g])
        z = max(z, float(d.geom_xpos[g][2]) + e)
    return z


TIMESTEP = 0.002   # --timestep (P2P's substep: 1/150 s)
BALL_FACE_UP = False   # --ball_face_up: the stress ball rests on an icosahedron face (else on an edge, as built)
BALL_HOLD = False      # --ball_hold: the ball on a vertical slide instead of free


def run(kind, p, depth, speed, timestep=None, hold=1.0, gap=0.003, settle=None, on_step=None):
    """Press to depth past first contact at speed, hold, release, rest. Deflection is plate travel past the point
    where the contact force first exceeds 0.02 N. on_step(m, d, phase, plate bottom, plate force) after each press
    step (tools/soft_clips.py records clips with it)."""
    import mujoco
    timestep = TIMESTEP if timestep is None else timestep
    xml, bottom0 = squeeze_xml(kind, p, timestep)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    pg = m.geom("plate").id
    mujoco.mj_forward(m, d)
    for _ in range(int((SETTLE if settle is None else settle) / timestep)):   # settle, plate held up
        mujoco.mj_step(m, d)
    still = float(np.abs(d.qvel).max())                 # the object's fastest dof when the press starts
    xprobe = float(d.geom_xpos[pg][0]) if kind == "spatula" else None
    eta, k3 = float(p.get("eta", 0.0)), float(p.get("k3", 0.0))
    if eta > 0 or k3 > 0:     # friction loss proportional to the spring force, a hardening spring (soft_objects)
        sj = [j for j in range(m.njnt) if m.joint(j).name.startswith("soft_")]
        e_dof = np.array([m.jnt_dofadr[j] for j in sj])
        e_qad = np.array([m.jnt_qposadr[j] for j in sj])
        e_k = np.array([m.jnt_stiffness[j] for j in sj])
        e_f0 = m.dof_frictionloss[e_dof].copy()
        e_c0 = m.dof_damping[e_dof].copy()
        e_lo = np.array([m.jnt_range[j][0] if m.jnt_limited[j] else -np.inf for j in sj])
        e_hi = np.array([m.jnt_range[j][1] if m.jnt_limited[j] else np.inf for j in sj])
    def step():
        if eta > 0 or k3 > 0:
            q, v = d.qpos[e_qad].copy(), d.qvel[e_dof].copy()
            # the engine's soft spring (DK_SOFT_JOINT): backward Euler linearized at d_p = q + h v, force -F(d_p) and
            # h^2 k_t(d_p) in M + h D; MuJoCo's own spring -k q and the damping's extra -h k_t v are undone
            dp = np.clip(q + timestep * v, e_lo, e_hi)       # held inside the joint's range (the engine's)
            kt = e_k + 3 * k3 * dp ** 2
            d.qfrc_applied[e_dof] = -(e_k * dp + k3 * dp ** 3) + e_k * q + timestep * kt * v
            m.dof_damping[e_dof] = e_c0 + timestep * kt
            if eta > 0:
                m.dof_frictionloss[e_dof] = e_f0 + eta * np.abs(e_k * q + k3 * q ** 3)
        mujoco.mj_step(m, d)
    top0 = object_top(m, d, pg, xprobe)
    start = top0 + gap                                   # plate bottom heights: start, then down to top0 - depth
    q_of = lambda b: b - bottom0                         # slide position for a plate bottom height
    rows, t = [], 0.0
    # down until the plate is depth past its first contact (not past the highest geom: an object resting on a face
    # meets the plate a little below that), hold, then back up at the same speed
    t_cap = (gap + depth + 0.02) / speed
    b_hold, z_on = None, None
    for ph, dur in (("down", t_cap), ("hold", hold), ("up", None), ("rest", hold)):
        if ph == "up":
            dur = (start - b_hold) / speed
        for k in range(int(round(dur / timestep))):
            tt = k * timestep
            b = {"down": start - speed * tt, "hold": b_hold, "up": (b_hold or 0.0) + speed * tt, "rest": start}[ph]
            d.ctrl[0] = q_of(b)
            step()
            bot = bottom0 + float(d.qpos[m.jnt_qposadr[m.joint("plate").id]])
            fp = plate_force(m, d, pg)
            rows.append((ph, bot, fp))
            if on_step is not None:
                on_step(m, d, ph, bot, fp)
            if ph == "down":
                if z_on is None and fp > 0.02:
                    z_on = bot
                if z_on is not None and z_on - bot >= depth:
                    b_hold = b
                    break
            if ph == "hold" and k == int(round(dur / timestep)) - 1:   # the soft joints and contacts at the deepest point
                js = {m.joint(j).name: round(float(d.qpos[m.jnt_qposadr[j]]), 4) for j in range(m.njnt)
                      if m.joint(j).name.startswith("soft_")}
                cs = sorted({"/".join(sorted((m.geom(int(d.contact[i].geom1)).name, m.geom(int(d.contact[i].geom2)).name)))
                             for i in range(d.ncon)})
        if ph == "down" and b_hold is None:
            b_hold = b
    top1 = object_top(m, d, pg, xprobe)
    ph = np.array([r[0] for r in rows])
    bot = np.array([r[1] for r in rows])
    f = np.array([r[2] for r in rows])
    down, up = ph == "down", ph == "up"
    on = np.nonzero(down & (f > 0.02))[0]
    if not len(on):
        return dict(kind=kind, params=p, error="no contact during the press", top0_mm=1e3 * top0)
    z0 = bot[on[0]]
    defl = z0 - bot
    bins = np.linspace(0.0, depth, 7)[1:]
    dd, fd = defl[down], f[down]
    du, fu = defl[up][::-1], f[up][::-1]
    curve = [dict(defl_mm=round(1e3 * x, 2), f_down=round(float(np.interp(x, dd, fd)), 3),
                  f_up=round(float(np.interp(x, du, fu)), 3)) for x in bins]
    loop = float(np.sum(0.5 * (f[1:] + f[:-1]) * -np.diff(bot)))   # net work put in over the cycle
    raw = dict(down=np.c_[1e3 * dd, fd].round(4).tolist(), up=np.c_[1e3 * du, fu].round(4).tolist())
    return dict(kind=kind, params=p, depth_mm=1e3 * depth, speed_mm_s=1e3 * speed, curve=curve, raw=raw,
                peak_N=round(float(f.max()), 3), loop_mJ=round(1e3 * loop, 4), set_mm=round(1e3 * (top0 - top1), 3),
                contact_at_mm=round(1e3 * (z0 - top0), 3), joints_at_hold=js, contacts_at_hold=cs,
                still_m_s=round(still, 6))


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
    from handplay import soft_objects
    h = float(m.opt.timestep)
    wh, _ = soft_objects.stability(conv.original, h)
    print(f"stability: omega h = {wh:.3f} at the engine step {h:.5f} s")
    rep = capability.check_forest(m)
    print(rep.summary())
    print(rep.table())
    return dict(nbody=int(m.nbody), nv=int(m.nv), npair=int(m.npair), ntendon=int(m.ntendon), ok=rep.ok(), omega_h=round(wh, 3),
                errors=[(f.code, f.what[:160]) for f in rep.errors()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--kinds", nargs="+", default=["tproll", "stressball", "spatula"])
    ap.add_argument("--depth", type=float, default=0.015)
    ap.add_argument("--speed", type=float, default=0.01)
    ap.add_argument("--params", nargs="*", default=[], help="kind:name=value,... overrides")
    ap.add_argument("--settle", type=float, default=5.0, help="s the object rests before the press")
    ap.add_argument("--obj_contact", default="", help="SOLIMP[;SOLREF] of the object's contacts (P2P task.obj_solimp/solref)")
    ap.add_argument("--engine", action="store_true")
    ap.add_argument("--timestep", type=float, default=0.002, help="the rig's step (P2P: 1/150 s)")
    ap.add_argument("--ball_face_up", action="store_true", help="the stress ball rests on a face")
    ap.add_argument("--ball_hold", action="store_true", help="the stress ball on a vertical slide")
    a = ap.parse_args()
    from handplay import soft_objects
    over = dict(x.split(":", 1) for x in a.params)
    global OBJ_CONTACT, SETTLE, TIMESTEP, BALL_FACE_UP, BALL_HOLD
    OBJ_CONTACT, SETTLE, TIMESTEP = a.obj_contact, a.settle, a.timestep
    BALL_FACE_UP, BALL_HOLD = a.ball_face_up, a.ball_hold
    res = []
    for k in a.kinds:
        p = soft_objects.params(k, over.get(k, ""))
        depth = min(a.depth, 0.02) if k == "spatula" else min(a.depth, soft_objects.DEFAULTS[k]["travel"])
        for sp in (a.speed, a.speed / 4):
            r = run(k, p, depth, sp)
            print("SQUEEZE", json.dumps({x: r.get(x) for x in ("kind", "speed_mm_s", "peak_N", "loop_mJ", "set_mm",
                                                                 "contact_at_mm", "error")}), json.dumps(r.get("curve")))
            print("  at hold:", json.dumps(r.get("joints_at_hold")), json.dumps(r.get("contacts_at_hold")))
            res.append(r)
        if a.engine:
            e = engine_check(k, over.get(k, ""))
            print("ENGINE", k, json.dumps(e))
            res.append(dict(kind=k, engine=e))
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
