"""The scene: MuJoCo Menagerie's right Shadow hand (assets/shadow_right_hand.xml, Apache-2.0, commit 526cc49) palm
down on a six-joint servo base (three slides, three hinges), a table plane and one free box.

Changes to the published hand, all on the collision side, so that every contact pair is a box, capsule or sphere
against the box or the plane (the engine's exact routines, no convex iteration):
- the visual meshes and their assets are removed (no files are needed);
- the two fingertip meshes become capsules of about the same size;
- the forearm, the wrist and the knuckle hubs (a mesh and cylinders) do not collide;
- hand parts do not collide with each other unless self_collide is set.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HAND_XML = Path(__file__).parent / "assets" / "shadow_right_hand.xml"
BASE = (("x", "slide", "1 0 0"), ("y", "slide", "0 1 0"), ("z", "slide", "0 0 1"), ("rx", "hinge", "1 0 0"),
        ("ry", "hinge", "0 1 0"), ("rz", "hinge", "0 0 1"))
TIPS = ("rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal")
TIP_OFFSET = (0.0, 0.0, 0.02)          # a point near the pad of each distal link, in its frame
MOUNT_QUAT = "0.70710678 0 0.70710678 0"  # hand frame in the base frame: fingers along +x, palm down
FINGER_TIP = dict(type="capsule", size="0.0075 0.009", pos="0 0 0.0135")
THUMB_TIP = dict(type="capsule", size="0.0095 0.011", pos="0 0 0.0155")
NO_COLLIDE = ("rh_forearm", "rh_wrist", "rh_ffknuckle", "rh_mfknuckle", "rh_rfknuckle", "rh_lfknuckle")


def compose(half=0.03, mass=0.1, mu=1.0, timestep=0.002, iterations=50, self_collide=False, kp_lin=20000.0,
            kv_lin=800.0, kp_rot=400.0, kv_rot=20.0, lin_range=(0.35, 0.35, 0.5), rot_range=(0.8, 0.8, 1.6),
            obj_first=False):
    """MJCF text of the scene. The base joints are named base_<x|y|z|rx|ry|rz>, their servos base_a<...>, the object
    body, joint and geom `obj`, the palm site `grasp_site` (from the published model)."""
    root = ET.parse(HAND_XML).getroot()
    comp = root.find("compiler")
    comp.attrib.pop("meshdir", None)
    opt = root.find("option")
    opt.set("timestep", str(timestep))
    opt.set("integrator", "implicitfast")
    opt.set("iterations", str(iterations))
    opt.set("ls_iterations", "20")
    ET.SubElement(opt, "flag", nativeccd="disable")   # box-box through the separating-axis routine in both simulators
    for el in root.findall("asset"):
        root.remove(el)
    for d in root.iter("default"):                    # the mesh and visual defaults go with the meshes
        for el in d.findall("mesh"):
            d.remove(el)
        for el in d.findall("default"):
            if el.get("class") == "plastic_visual":
                d.remove(el)
    wb = root.find("worldbody")
    hand = wb.find("body")
    assert hand.get("name") == "rh_forearm"
    for body in hand.iter("body"):
        name = body.get("name")
        for g in list(body.findall("geom")):
            if g.get("class") == "plastic_visual":
                body.remove(g)
                continue
            if g.get("type") == "mesh":
                if name in TIPS:
                    g.attrib.pop("mesh")
                    g.attrib.update(THUMB_TIP if name == "rh_thdistal" else FINGER_TIP)
                else:
                    body.remove(g)
                    continue
            if name in NO_COLLIDE:
                g.set("contype", "0")
                g.set("conaffinity", "0")
            else:                                     # hand: collides with the object and the table
                g.set("contype", "1")
                g.set("conaffinity", "1" if self_collide else "0")
            g.set("rgba", "0.85 0.6 0.35 1")
            g.set("group", "0")
    wb.remove(hand)
    hand.set("pos", "0 0 0")
    hand.set("quat", MOUNT_QUAT)
    inert = dict(pos="0 0 0", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
    top = cur = None
    for n, typ, ax in BASE:
        b = ET.Element("body", name=f"base_{n}")
        ET.SubElement(b, "joint", name=f"base_{n}", type=typ, axis=ax, damping="0", armature="0.01", frictionloss="0")
        ET.SubElement(b, "inertial", **inert)
        if cur is None:
            top = b
        else:
            cur.append(b)
        cur = b
    cur.append(hand)
    wb.append(ET.fromstring('<light pos="0.3 -0.4 1.5" dir="-0.2 0.3 -1" diffuse="0.6 0.6 0.6"/>'))
    wb.append(ET.fromstring(f'<geom name="table" type="plane" size="1 1 0.05" friction="{mu} 0.005 0.0001" '
                            f'contype="0" conaffinity="3" rgba="0.75 0.77 0.8 1"/>'))
    wb.append(top)
    # obj_first: the cube's free joint leads the state (qpos 0:7), as NablaPO's world model requires
    (wb.append if not obj_first else (lambda el: wb.insert(0, el)))(ET.fromstring(
        f'<body name="obj" pos="0 0 {half}"><freejoint name="obj"/><geom name="obj" type="box" '
        f'size="{half} {half} {half}" mass="{mass}" condim="3" friction="{mu} 0.005 0.0001" contype="2" '
        f'conaffinity="1" rgba="0.2 0.5 0.85 1"/></body>'))
    act = root.find("actuator")
    for (n, typ, _), r in zip(BASE, tuple(lin_range) + tuple(rot_range)):
        lin = typ == "slide"
        lo = 0.0 if n == "z" else -r                  # the base origin stays above the table
        ET.SubElement(act, "position", name=f"base_a{n}", joint=f"base_{n}", kp=str(kp_lin if lin else kp_rot),
                      kv=str(kv_lin if lin else kv_rot), ctrlrange=f"{lo} {r}",
                      forcerange="-10000 10000")
    return ET.tostring(root, encoding="unicode")


def layout(m):
    """Index tables of the compiled scene (a mujoco.MjModel): joints, actuators, bodies, and for each actuator the
    joints its servo reads (the J0 servos read a tendon, the sum of two joints)."""
    import mujoco
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    read = np.zeros((m.nu, m.nq), np.float32)          # ctrl that holds a pose: read @ qpos
    for i, n in enumerate(names):
        if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
            t = int(m.actuator_trnid[i, 0])
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                read[i, m.jnt_qposadr[m.wrap_objid[w]]] = m.wrap_prm[w]
        else:
            read[i, m.jnt_qposadr[m.actuator_trnid[i, 0]]] = 1.0
    oj = jid("obj")
    hand_q = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if j != oj], np.int32)
    hand_v = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if j != oj], np.int32)
    base_act = [names.index(f"base_a{n}") for n, _, _ in BASE]
    return dict(names=names, read=read, obj_q=int(m.jnt_qposadr[oj]), obj_v=int(m.jnt_dofadr[oj]), hand_q=hand_q,
                hand_v=hand_v, base_q=np.array([m.jnt_qposadr[jid(f"base_{n}")] for n, _, _ in BASE], np.int32),
                base_act=np.array(base_act, np.int32), obj_body=bid("obj"), tip_bodies=[bid(t) for t in TIPS],
                palm_site=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site"),
                joint_names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)])


def rest(m, L):
    """At qpos0: the palm site and the palm's outward normal in the world (the base is at the origin)."""
    import mujoco
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return np.array(d.site_xpos[L["palm_site"]]), np.array(d.site_xmat[L["palm_site"]]).reshape(3, 3)
