"""Two hands: mirroring a robot through a plane, the Unitree G1 with two Sharpa hands, and scripted two-hand grasps.

Mirroring through the plane y = 0 (mirror_spec): positions and polar vectors (slide axes) map by S = diag(1, -1, 1),
rotations R -> S R S (quaternion (w, -x, y, -z)), axial vectors (hinge axes) by -S, inertias I -> S I S. A hinge angle
then keeps its value: the mirrored robot at the same joint angles is the mirror image, and its servos take the same
targets. A right Sharpa hand is the mirror of Play2Perfect's left one (its names without "left_", attached with the
prefix "right_").

The G1 (g1_xml): MuJoCo Menagerie's unitree_g1/g1_mjlab.xml (capsule and sphere collision shapes, 29 joints; its
visual meshes dropped), its rubber hands replaced by a left Sharpa and the mirrored right one at the wrists, position
servos on every joint (hoi scenes4's gains, arms stiffer and gravity compensated, as an arm under a manipulation
controller), a table in front and one Play2Perfect tool. The pelvis sits on a six-joint servo base (base="puppet", no
floor) or is free with the feet on the floor (base="free"). Collision: the hands touch the tool, the table and each
other (contype bits 16 / 32), the G1's own shapes touch the table (and the floor), not each other.

script_grasp: a closed-loop script in MuJoCo C (damped least squares on each arm's joints for its palm site, finger
targets from open to closed), whose recorded servo targets replay the motion open loop in both simulators."""
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from handplay import geom, scene

S = np.array([1.0, -1.0, 1.0])
G1_XML = Path(__file__).parent / "assets" / "g1" / "g1_mjlab.xml"
# joint-name part, kp, kv, armature, force limit (N m): nabla/hoi/scenes4.BODY_GAINS (the G1's armatures and limits)
G1_GAINS = (
    ("hip_pitch", 250.0, 12.0, 0.0102, 88.0), ("hip_roll", 400.0, 20.0, 0.0251, 139.0),
    ("hip_yaw", 250.0, 12.0, 0.0102, 88.0), ("knee", 400.0, 20.0, 0.0251, 139.0), ("ankle", 80.0, 4.0, 0.0072, 50.0),
    ("waist_yaw", 250.0, 12.0, 0.0102, 88.0), ("waist", 150.0, 10.0, 0.0072, 50.0),
    ("shoulder", 90.0, 5.0, 0.0036, 25.0), ("elbow", 90.0, 5.0, 0.0036, 25.0),
    ("wrist_roll", 60.0, 3.0, 0.0036, 25.0), ("wrist", 40.0, 2.0, 0.0043, 5.0),
)
ARM_KP = 5.0                     # arm servos this much stiffer than G1_GAINS (kv by its root), limits as the G1's
# Official Unitree G1 29-DoF arm gain presets:
# - 2-tuple: ((N5020 kp, kv), (W4010 kp, kv))
# - "viral": real-world 50 Hz RL heavy-hand tuning (VIRAL arXiv:2511.15200 Table 4: Sh P/R 100/5, Sh Y & Elbow 40/2, Wrists 20/2)
G1_ARM_PRESETS = {
    "sdk": ((60.0, 1.5), (60.0, 1.5)),           # unitree_sdk2_python g1_arm7_sdk_dds_example.py
    "rllab": ((40.0, 1.0), (20.0, 1.0)),         # unitree_rl_lab UNITREE_G1_29DOF_CFG
    "mjlab": ((14.2506, 0.9072), (16.7783, 1.0681)),  # mjlab g1_constants.py (10 Hz, zeta=2)
    "viral": {"shoulder_pitch": (100.0, 5.0), "shoulder_roll": (100.0, 5.0), "shoulder_yaw": (40.0, 2.0),
              "elbow": (40.0, 2.0), "wrist_roll": (20.0, 2.0), "wrist_pitch": (20.0, 2.0), "wrist_yaw": (20.0, 2.0)},
}
BASE6 = (("x", "slide", "1 0 0"), ("y", "slide", "0 1 0"), ("z", "slide", "0 0 1"),
         ("rz", "hinge", "0 0 1"), ("rx", "hinge", "1 0 0"), ("ry", "hinge", "0 1 0"))
# the hand at the wrist's end: the Sharpa's root frame in wrist_yaw_link (the rubber hand's place); the hand's own z
# (the flange axis on the KUKA) along the forearm (+x), turned about it so that the palm faces down with the arm forward
WRIST_MOUNT = (0.0415, 0.003, 0.0)
TABLE = dict(x=0.42, half=(0.18, 0.32, 0.38), top=0.76)   # the G1's table: centre x, half extents, top height (m)


def qref(q):
    q = np.asarray(q, np.float64)
    return np.array([q[0], -q[1], q[2], -q[3]])


def qmul(a, b):
    return geom.quat_mul(a, b)


def mirror_bodies(sp, bodies):
    """Mirror the given MjSpec bodies (and everything they hold) through y = 0, in place."""
    import mujoco
    for b in bodies:
        assert b.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT, b.name
        b.pos = S * np.asarray(b.pos)
        b.quat = qref(b.quat)
        b.ipos = S * np.asarray(b.ipos)
        b.iquat = qref(b.iquat)
        fi = np.asarray(b.fullinertia, np.float64)
        if np.isfinite(fi).all() and np.abs(fi).sum() > 0:
            b.fullinertia = fi * np.array([1, 1, 1, -1, 1, -1])
        for j in b.joints:
            j.pos = S * np.asarray(j.pos)
            if j.type == mujoco.mjtJoint.mjJNT_HINGE:
                j.axis = -S * np.asarray(j.axis)
            elif j.type == mujoco.mjtJoint.mjJNT_SLIDE:
                j.axis = S * np.asarray(j.axis)
            else:
                assert j.type == mujoco.mjtJoint.mjJNT_FREE, (b.name, j.type)
        for g in b.geoms:
            assert g.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT, g.name
            ft = np.asarray(g.fromto, np.float64)
            if np.isfinite(ft).all():
                g.fromto = np.concatenate([S * ft[:3], S * ft[3:]])
            g.pos = S * np.asarray(g.pos)
            g.quat = qref(g.quat)
            assert g.type != mujoco.mjtGeom.mjGEOM_MESH, f"{g.name}: a mesh would need its own mirrored copy"
        for s in b.sites:
            assert s.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT, s.name
            s.pos = S * np.asarray(s.pos)
            s.quat = qref(s.quat)
        assert not b.frames and not b.cameras, f"{b.name}: frames or cameras are not mirrored"


def mirror_spec(xml, gap=0.0):
    """A one-arm scene's robot and tool, moved by +gap along y and mirrored through y = 0, as an MjSpec whose world
    holds them (table, lights, pad bodies, tendons and the pad's servo removed), for attaching with a prefix."""
    import mujoco
    sp = mujoco.MjSpec.from_string(xml)
    for g in list(sp.worldbody.geoms):
        sp.delete(g)
    for li in list(sp.worldbody.lights):
        sp.delete(li)
    for b in list(sp.worldbody.bodies):
        if b.name.startswith("pad"):
            sp.delete(b)
    for a in list(sp.actuators):
        if a.name == "pad_ta":
            sp.delete(a)
    for t in list(sp.tendons):
        if t.name == "pad_t":
            sp.delete(t)
    for b in sp.worldbody.bodies:
        b.pos = np.asarray(b.pos) + np.array([0.0, gap, 0.0])
    mirror_bodies(sp, [b for b in sp.bodies if b.name != "world"])
    return sp


def sharpa_root(side, bits):
    """The Sharpa hand's MJCF (collision shapes only) as (root, hand body element): side "left" (Play2Perfect's) or
    "right" (its mirror image through the hand's own y = 0, names without "left_"; attach it with prefix "right_").
    bits = (contype, conaffinity) of every hand shape."""
    meta = json.loads(scene.SHARPA_META.read_text())
    text = scene.SHARPA_XML.read_text()
    root = ET.fromstring(text)
    root.remove(root.find("asset"))
    for b in root.iter("body"):
        for g in list(b.findall("geom")):
            if g.get("class") in ("sharpa_visual", "sharpa_enclose", "sharpa_self"):
                b.remove(g)
                continue
            g.set("contype", str(bits[0]))
            g.set("conaffinity", str(bits[1]))
            g.set("rgba", "0.85 0.6 0.35 1")
            g.set("group", "0")
    hand = root.find("worldbody").find("body")
    assert hand.get("name") == meta["root"]
    if side == "left":
        return root, hand
    import mujoco
    sp = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode").replace('"left_', '"').replace('"a_left_', '"a_'))
    mirror_bodies(sp, [b for b in sp.bodies if b.name != "world"])
    root = ET.fromstring(sp.to_xml())
    return root, root.find("worldbody").find("body")


def _strip_g1(root):
    """g1_mjlab.xml without its visual meshes, materials, sensors, camera and imu site."""
    for el in list(root):
        if el.tag in ("asset", "sensor"):
            root.remove(el)
    for b in root.iter("body"):
        for g in list(b.findall("geom")):
            if g.get("class") == "visual" or g.get("mesh"):
                b.remove(g)
        for el in list(b):
            if el.tag in ("camera", "site"):
                b.remove(el)


def _gains(joint, preset="default", arm_kp=1.0):
    nm, kp, kv, arma, lim = next(g for g in G1_GAINS if g[0] in joint)
    if preset != "default" and preset in G1_ARM_PRESETS:
        spec = G1_ARM_PRESETS[preset]
        if isinstance(spec, dict):
            kp, kv = next(v for k, v in spec.items() if k in joint)
        else:
            n5020, w4010 = spec
            kp, kv = w4010 if ("wrist_pitch" in joint or "wrist_yaw" in joint) else n5020
        return nm, kp, kv, arma, lim
    return nm, kp * arm_kp, kv * (arm_kp ** 0.5), arma, lim


def g1_xml(tool_body, base="puppet", timestep=0.02 / 3, iterations=50, cone="pyramidal", mu=1.0,
           mount_roll=-np.pi / 2, leg_kp=1.0):
    """MJCF text of the G1 with two Sharpa hands at a table with one tool (tool_body: an MJCF <body name="obj">).
    base: "puppet" (pelvis on a six-joint servo base, no floor) or "free" (free pelvis, floor). mount_roll: the hands'
    turn about the forearm (rad). leg_kp: the leg and waist servos this much stiffer (kv by its root)."""
    import mujoco
    root = ET.parse(G1_XML).getroot()
    _strip_g1(root)
    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(1, opt)
    for k, v in (("cone", cone), ("impratio", 10), ("timestep", timestep), ("integrator", "implicitfast"),
                 ("iterations", iterations), ("ls_iterations", 20)):     # Play2Perfect's training scene's options
        opt.set(k, str(v))
    ET.SubElement(opt, "flag", nativeccd="disable")    # box-box by separating axes, as the P2P scene
    if root.find("contact") is not None:
        root.remove(root.find("contact"))             # (its excludes were between G1 shapes, which no longer touch)
    wb = root.find("worldbody")
    pelvis = wb.find("body")
    assert pelvis.get("name") == "pelvis"
    for b in pelvis.iter("body"):                      # the G1's own shapes: the table and the floor only
        for g in b.findall("geom"):
            g.set("contype", "4")
            g.set("conaffinity", "0")
            g.set("group", "0")
            g.set("rgba", "0.55 0.6 0.65 1")
        name = b.get("name")
        if any(k in name for k in ("shoulder", "elbow", "wrist")):
            b.set("gravcomp", "1")
    # the hands
    roll = np.array([np.cos(mount_roll / 2), np.sin(mount_roll / 2), 0, 0])
    to_x = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])   # the hand's z onto the forearm's x
    q_left = qmul(roll, to_x)
    defaults = root.find("default")
    for side, bits in (("left", (1 | 16, 32)), ("right", (1 | 32, 16))):
        hroot, hand = sharpa_root(side, bits)
        for d in hroot.find("default"):
            defaults.append(d if side == "left" else _renamed_default(d))
        wrist = next(b for b in pelvis.iter("body") if b.get("name") == f"{side}_wrist_yaw_link")
        for g in list(wrist.findall("geom")):
            wrist.remove(g)
        inert = wrist.find("inertial")
        if inert is not None:
            inert.set("pos", "0.02 0 0")
            inert.set("quat", "1 0 0 0")
            inert.set("mass", "0.05")
            inert.set("diaginertia", "2e-5 2e-5 2e-5")
        p = np.array(WRIST_MOUNT) * (S if side == "right" else 1)
        q = q_left if side == "left" else qref(q_left)
        hand.set("pos", " ".join(f"{x:.9g}" for x in p))
        hand.set("quat", " ".join(f"{x:.9g}" for x in q))
        for hb in hand.iter("body"):
            hb.set("gravcomp", "1")
        if side == "right":
            _prefix(hand, "right_")
            hand.set("childclass", "right_sharpa")
            for el in hand.iter():
                if el.get("class"):
                    el.set("class", "right_" + el.get("class"))
        wrist.append(hand)
        act = root.find("actuator")
        if act is None:
            act = ET.SubElement(root, "actuator")
        for a in hroot.find("actuator"):
            a = copy.deepcopy(a)
            if side == "right":
                a.set("name", "right_" + a.get("name"))
                a.set("joint", "right_" + a.get("joint"))
            act.append(a)
    # the G1's servos (after the hands' in the actuator list: the hands' come first in the file order above)
    act = root.find("actuator")
    for j in pelvis.iter("joint"):
        n = j.get("name")
        if n.startswith(("left_", "right_")) and _is_hand_joint(n):
            continue
        if j.tag == "freejoint" or n == "floating_base_joint":
            continue
        _, kp, kv, arm, lim = _gains(n)
        if any(k in n for k in ("shoulder", "elbow", "wrist")):
            kp, kv = kp * ARM_KP, kv * ARM_KP ** 0.5
        else:
            kp, kv = kp * leg_kp, kv * leg_kp ** 0.5
        j.set("armature", str(arm))
        ET.SubElement(act, "position", name=f"A_{n}", joint=n, kp=f"{kp:g}", kv=f"{kv:g}", forcerange=f"{-lim} {lim}",
                      ctrlrange=j.get("range") or "-3.14 3.14")
    # the base
    if base == "puppet":
        fj = pelvis.find("freejoint")
        pelvis.remove(fj)
        top = cur = None
        for n, typ, ax in BASE6:
            b = ET.Element("body", name=f"base_{n}")
            ET.SubElement(b, "joint", name=f"base_{n}", type=typ, axis=ax, armature="0.01")
            ET.SubElement(b, "inertial", pos="0 0 0", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
            top = top if top is not None else b
            if cur is not None:
                cur.append(b)
            cur = b
        wb.remove(pelvis)
        cur.append(pelvis)
        top.set("pos", pelvis.get("pos"))
        pelvis.set("pos", "0 0 0")
        wb.insert(0, top)
        for n, typ, _ in BASE6:
            lin = typ == "slide"
            ET.SubElement(act, "position", name=f"base_a{n}", joint=f"base_{n}", kp="40000" if lin else "4000",
                          kv="2000" if lin else "200", ctrlrange="-1 1", forcerange="-100000 100000")
    else:
        assert base == "free", base
        wb.insert(0, ET.fromstring('<geom name="floor" type="plane" size="3 3 0.05" contype="0" conaffinity="7" '
                                   f'friction="{mu} 0.005 0.0001" rgba="0.8 0.82 0.85 1"/>'))
    tx, (hx, hy, hz), top_z = TABLE["x"], TABLE["half"], TABLE["top"]
    wb.append(ET.fromstring(f'<geom name="table" type="box" size="{hx} {hy} {hz}" pos="{tx} 0 {top_z - hz}" '
                            f'friction="{mu} 0.005 0.0001" contype="0" conaffinity="7" rgba="0.75 0.77 0.8 1"/>'))
    wb.append(ET.fromstring('<light pos="0.3 -0.4 2.5" dir="-0.2 0.3 -1" diffuse="0.6 0.6 0.6"/>'))
    tool = ET.fromstring(tool_body) if isinstance(tool_body, str) else tool_body
    tool.set("pos", f"{tx - 0.05} 0 {top_z + 0.05}")
    wb.append(tool)
    xml = ET.tostring(root, encoding="unicode")
    mujoco.MjModel.from_xml_string(xml)               # compiles
    return xml


def _is_hand_joint(n):
    return n != "obj" and not any(k in n for k in ("shoulder", "elbow", "wrist", "waist", "hip", "knee", "ankle"))


def _prefix(el, pre):
    for e in el.iter():
        if e.get("name"):
            e.set("name", pre + e.get("name"))


def _renamed_default(d):
    d = copy.deepcopy(d)
    for e in d.iter("default"):
        e.set("class", "right_" + e.get("class"))
    return d


def tool_body_xml(P, k, mu=1.0, capsule=True):
    """The MJCF body of pool tool k (scene.p2p_body at its own sizes, the geoms it lacks left out)."""
    att = f'condim="3" friction="{mu} 0.005 0.0001" contype="2" conaffinity="1"'
    g = []
    if P["cyl"][k]:
        r, hl = P["cyl_size"][k]
        g.append(f'<geom name="obj_hcyl" type="{"capsule" if capsule else "cylinder"}" size="{r} {hl}" '
                 f'quat="{scene.LYING}" {att} rgba="0.55 0.27 0.07 1"/>')
    else:
        b = P["box"][k]
        g.append(f'<geom name="obj_handle" type="box" size="{b[0]} {b[1]} {b[2]}" {att} rgba="0.55 0.27 0.07 1"/>')
    if P["head_on"][k]:
        h = P["head"][k]
        g.append(f'<geom name="obj_head" type="box" size="{h[0]} {h[1]} {h[2]}" pos="{P["head_x"][k]} 0 0" {att} '
                 'rgba="0.5 0.5 0.5 1"/>')
    m, I = float(P["mass"][k]), P["inertia"][k]
    return (f'<body name="obj"><freejoint name="obj"/><inertial pos="{P["com_x"][k]} 0 0" mass="{m}" '
            f'diaginertia="{I[0]} {I[1]} {I[2]}"/>' + "".join(g) + '</body>')


# ---------------------------------------------------------------------------------------------------------------------
# Scripted grasps

FINGER_OPEN = {"thumb_CMC_FE": 0.6, "MCP_FE": 0.3}
FINGER_CLOSED = {"thumb_MCP_FE": 0.9, "thumb_CMC_FE": 1.6, "thumb_CMC_AA": -0.3, "thumb_IP": 1.2,
                 "MCP_FE": 1.5, "PIP": 1.6, "DIP": 1.2}


def finger_targets(m, hand_prefix, frac):
    """{actuator id: target} for one hand's finger servos, frac 0 (open) .. 1 (closed)."""
    import mujoco
    out = {}
    for i in range(m.nu):
        n = m.actuator(i).name
        if not n.startswith(hand_prefix):
            continue
        j = m.actuator_trnid[i, 0]
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        o = (0.0 if ("thumb" in jn and jn.endswith("MCP_FE"))
             else next((v for k, v in FINGER_OPEN.items() if jn.endswith(k)), 0.0))
        c = next((v for k, v in FINGER_CLOSED.items() if jn.endswith(k)), o)
        lo, hi = m.jnt_range[j]
        out[i] = float(np.clip(o + frac * (c - o), lo, hi))
    return out


def ik(m, d, dofs, site, pos, R, w_rot=0.3, iters=8, damp=0.05, q0=None):
    """Joint positions of the given dofs (single-dof joints) that bring site to (pos, R), by damped least squares on
    a copy of d's state (d unchanged; the dofs start from q0 if given); limits respected."""
    import mujoco
    d2 = mujoco.MjData(m)
    d2.qpos[:] = d.qpos
    qadr = np.array([m.jnt_qposadr[m.dof_jntid[v]] for v in dofs])
    if q0 is not None:
        d2.qpos[qadr] = q0
    lim = np.array([m.jnt_range[m.dof_jntid[v]] for v in dofs])
    for _ in range(iters):
        mujoco.mj_kinematics(m, d2)
        mujoco.mj_comPos(m, d2)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d2, jp, jr, site)
        e_p = pos - d2.site_xpos[site]
        Rs = d2.site_xmat[site].reshape(3, 3)
        e_r = geom.rotvec(R @ Rs.T)
        J = np.vstack([jp[:, dofs], w_rot * jr[:, dofs]])
        e = np.concatenate([e_p, w_rot * e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + damp ** 2 * np.eye(6), e)
        q = np.clip(d2.qpos[qadr] + dq, lim[:, 0], lim[:, 1])
        d2.qpos[qadr] = q
    return d2.qpos[qadr].copy()


def rotz(a):
    return geom.rotz(a)


def script_grasp(m, d, hands, seconds, rate=0.06, lift=0.10, rec_at=None, rec=None):
    """Run a two-hand grasp in MuJoCo C from d's state and return the servo targets of every control step (T, nu).
    hands: dicts with prefix (finger actuators), dofs (arm dofs), site (palm site id), grasp (callable d -> (point
    on the tool in the world, palm orientation R), followed until t_close, kept from then), and t_close, t_lift (s):
    above the point 6 cm, down to it
    from t_close - 0.6 s, fingers closing until t_close + 0.5 s, then lifting `lift` from t_lift. The other actuators
    hold their targets. rate: largest change of an arm target per control step (rad). rec_at, rec: append (qpos, qvel)
    at the start of control step rec_at to the list rec."""
    import mujoco
    sub = int(round(0.02 / m.opt.timestep))
    T = int(round(seconds / 0.02))
    ctrl = np.array(d.ctrl)
    out = np.zeros((T, m.nu))
    for t in range(T):
        ts = t * 0.02
        if rec is not None and t == rec_at:
            rec.append((d.qpos.copy(), d.qvel.copy()))
        for h in hands:
            if ts < h["t_close"] or "frozen" not in h:        # the grasp point is kept once the fingers close
                h["frozen"] = h["grasp"](d)
            p, R = h["frozen"]
            down = np.clip((ts - (h["t_close"] - 0.6)) / 0.6, 0, 1)
            up = np.clip((ts - h["t_lift"]) / 0.8, 0, 1)
            tgt = p + np.array([0, 0, 0.06 * (1 - down) + lift * up])
            acts = h["arm_acts"]
            q = ik(m, d, h["dofs"], h["site"], tgt, R, q0=ctrl[acts])     # from the targets: servo lag not fed back
            ctrl[acts] = ctrl[acts] + np.clip(q - ctrl[acts], -rate, rate)
            frac = np.clip((ts - h["t_close"]) / 0.5, 0, 1)
            for i, v in finger_targets(m, h["prefix"], frac).items():
                ctrl[i] = v
        out[t] = ctrl
        d.ctrl[:] = ctrl
        for _ in range(sub):
            mujoco.mj_step(m, d)
    return out
