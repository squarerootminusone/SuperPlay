"""The scene: MuJoCo Menagerie's right Shadow hand (assets/shadow_right_hand.xml, Apache-2.0, commit 526cc49) palm
down on a six-joint servo base (three slides, three hinges), a table plane and one free box.

Changes to the published hand, all on the collision side, so that every contact pair is a box, capsule or sphere
against the box or the plane (the engine's exact routines, no convex iteration):
- the visual meshes and their assets are removed (no files are needed);
- the two fingertip meshes become capsules of about the same size;
- the forearm, the wrist and the knuckle hubs (a mesh and cylinders) do not collide;
- hand parts do not collide with each other unless self_collide is set.
"""
import dataclasses
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import geom
from .scene_objects import (
    LYING, P2P_GEOMS, P2P_IPOS0, SHAPES, add_socket, add_wall, box_inertia, lively_solref,
    lpeg_body, lpeg_boxes, obj_contact, obj_geom, p2p_block, p2p_body, p2p_bounds,
    p2p_geoms, p2p_model, parse_sizes, sized_models, socket_boxes,
)
from .sharpa import (
    MULTI_HANDS, SELF_PAIR_ATTR, SHARPA_META, SHARPA_XML, _compose_sharpa, _sharpa_mod,
    hand_files, hand_meta, sharpa_enclosing, sharpa_self_pairs,
)

HAND_XML = Path(__file__).parent / "assets" / "shadow_right_hand.xml"
# Play2Perfect's left Sharpa hand, converted by tools/build_sharpa_assets.py (primitive collision shapes, its servo gains);
# sharpa/ also holds the visual meshes of the hand and of the arm (drawing only, visual=True)
MESH_DIR = Path(__file__).parent / "assets" / "sharpa"
HANDS = ("shadow",) + MULTI_HANDS
ARM_TABLE_LINKS = ("link3", "link4", "link5", "link6", "link7")   # links whose spheres touch the table (arm_table)
ARM_XML = Path(__file__).parent / "assets" / "iiwa14.xml"   # MuJoCo Menagerie's KUKA LBR iiwa 14
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
ARM_ACTS = tuple(f"actuator{i}" for i in range(1, 8))
FLANGE = "0 0 0.045"                    # the arm's attachment site in link7; the hand's forearm starts there
BASE = (("x", "slide", "1 0 0"), ("y", "slide", "0 1 0"), ("z", "slide", "0 0 1"), ("rx", "hinge", "1 0 0"),
        ("ry", "hinge", "0 1 0"), ("rz", "hinge", "0 0 1"))
TIPS = ("rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal")
TIP_OFFSET = (0.0, 0.0, 0.02)          # a point near the pad of each distal link, in its frame
MOUNT_QUAT = "0.70710678 0 0.70710678 0"  # hand frame in the base frame: fingers along +x, palm down
FINGER_TIP = dict(type="capsule", size="0.0075 0.009", pos="0 0 0.0135")
THUMB_TIP = dict(type="capsule", size="0.0095 0.011", pos="0 0 0.0155")
NO_COLLIDE = ("rh_forearm", "rh_wrist", "rh_ffknuckle", "rh_mfknuckle", "rh_rfknuckle", "rh_lfknuckle")



def add_arm(root, hand, arm_x, arm_z, mount=(FLANGE, "1 0 0 0"), arm_table=False, visual=False):
    """Put the published iiwa 14 under the hand: its bodies, joints, inertias and position servos (gain 2000, damping
    200) as published. Its visual meshes are dropped and its collision spheres only draw the arm, unless arm_table:
    then the spheres of links 3 to 7 touch the table (not the object or the hand), so the arm cannot pass through it.
    visual: the arm drawn with Play2Perfect's link meshes (same link frames) and its spheres hidden. The arm links and
    the hand's root are gravity compensated, as the real arm's controller does. Returns the arm's base body."""
    aroot = ET.parse(ARM_XML).getroot()
    adef = aroot.find("default").find("default")
    assert adef.get("class") == "iiwa"
    for el in list(adef):
        if el.tag == "material" or el.get("class") == "visual":
            adef.remove(el)
    root.find("default").append(adef)
    base = aroot.find("worldbody").find("body")
    base.set("pos", f"{arm_x} 0 {arm_z}")
    link7 = None
    for body in base.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("class") == "visual":
                body.remove(g)
                continue
            touch = arm_table and body.get("name") in ARM_TABLE_LINKS
            g.set("contype", "4" if touch else "0")
            g.set("conaffinity", "0")
            g.set("group", "3" if visual else "0")
            g.set("rgba", "0.95 0.6 0.1 1")
        if visual:
            i = {"base": 0}.get(body.get("name"), None)
            i = int(body.get("name")[4:]) if i is None and body.get("name", "").startswith("link") else i
            if i is not None:
                ET.SubElement(body, "geom", type="mesh", mesh=f"iiwa_link_{i}", contype="0", conaffinity="0",
                              group="2", rgba="1 0.45 0.05 1" if i in (2, 4, 6) else "0.75 0.75 0.78 1")
        for st in list(body.findall("site")):
            body.remove(st)
        if body.get("name") != "base":
            body.set("gravcomp", "1")
        if body.get("name") == "link7":
            link7 = body
    hand.set("pos", mount[0])
    hand.set("quat", mount[1])
    hand.set("gravcomp", "1")                          # rigid on link7: one group for the engine's fused bodies
    link7.append(hand)
    act = root.find("actuator")
    for a in list(aroot.find("actuator")):
        act.append(a)
    if visual:
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        for i in range(8):
            ET.SubElement(asset, "mesh", name=f"iiwa_link_{i}", file=str(MESH_DIR / f"iiwa_link_{i}.stl"))
    return base


# Play2Perfect's arm drive (isaacsimenvs/tasks/play/robots.py arm_stiffness, arm_damping; torque limit: its URDF)
P2P_ARM_KP = (600.0, 600.0, 500.0, 400.0, 200.0, 200.0, 200.0)
P2P_ARM_KD = (27.027026473513512, 27.027026473513512, 24.672186769721083, 22.067474708266914, 9.752538131173853,
              9.147747263670984, 9.147747263670984)
P2P_ARM_EFFORT = 300.0
# Play2Perfect's start pose of the arm (robots.py arm_default_joint_pos), joint 1 turned by its robot's placement (there the
# table lies along -y of the base, here along +x)
P2P_ARM_POSE = (0.0, 1.571, 0.0, 1.376, 0.0, 1.485, 1.308)
REAL_ARM_EFFORT = (320.0, 320.0, 176.0, 176.0, 110.0, 40.0, 40.0)   # the iiwa 14's rated joint torques, N m
# Play2Perfect's table (assets/urdf/table_narrow.urdf: 0.475 x 0.4 x 0.3 m, the 0.4 m side towards the robot), turned to
# this scene (the arm along -x): half extents, the top at z = 0
P2P_TABLE = (0.2, 0.2375, 0.15)


def arm_inertia(xml, hand_z, seed=None, hand=None):
    """The arm's block (7, 7) of the mass matrix at the start pose (palm down, hand_z above the table centre), and
    that pose's joint angles (seed: arm_home's, hand: layout's)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    L = layout(m, hand)
    q0 = pose0(m, L)
    q, ep, er = arm_home(m, L, q0, np.array([0.0, 0.0, hand_z]), palm_down(), seed)
    assert ep < 2e-3 and er < 2e-2, (ep, er)
    q0[L["base_q"]] = q
    d = mujoco.MjData(m)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))                         # column by column: mj_fullM's arguments differ between versions
    for i, e in enumerate(np.eye(m.nv)):
        mujoco.mj_mulM(m, d, M[i], e)
    v = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS]
    return M[np.ix_(v, v)], q


def arm_modes(M, kp, kd):
    """Damping ratio and natural frequency (rad/s) of each oscillating mode of the arm on its servos (M x'' + D x' +
    K x = 0, all joints together), and the time constants (s) of the modes that do not oscillate."""
    n = len(M)
    Mi = np.linalg.inv(M)
    w = np.linalg.eigvals(np.block([[np.zeros((n, n)), np.eye(n)], [-Mi @ np.diag(kp), -Mi @ np.diag(kd)]]))
    osc = w[w.imag > 1e-9]
    return sorted((float(-x.real / abs(x)), float(abs(x))) for x in osc), sorted(float(-1 / x.real) for x in w if abs(x.imag) <= 1e-9)


def p2p_arm_servo(xml, kd_set=None, effort=None, kp_set=None):
    """The scene's MJCF text with Play2Perfect's arm servos in place of the published model's (kd_set: other
    dampings; effort: torque limits per joint in place of its 300 N m; kp_set: other gains)."""
    root = ET.fromstring(xml)
    acts = {a.get("name"): a for a in root.find("actuator")}
    for n, kp, kd, f in zip(ARM_ACTS, kp_set or P2P_ARM_KP, kd_set or P2P_ARM_KD, effort or (P2P_ARM_EFFORT,) * 7):
        a = acts[n]
        a.set("gainprm", f"{kp}")
        a.set("biasprm", f"0 {-kp} {-kd}")
        a.set("forcelimited", "true")
        a.set("forcerange", f"{-f} {f}")
    return ET.tostring(root, encoding="unicode")


def scale_finger_servo(xml, scale):
    """The scene's MJCF text with every hand position servo (a_left_*) at kp x scale and kv x sqrt(scale)."""
    root = ET.fromstring(xml)
    n = 0
    for a in root.find("actuator"):
        if (a.get("name") or "").startswith("a_left_") and a.tag == "position":
            a.set("kp", f"{float(a.get('kp')) * scale:.6g}")
            if a.get("kv") is not None:
                a.set("kv", f"{float(a.get('kv')) * scale ** 0.5:.6g}")
            n += 1
    assert n == 22, f"scale_finger_servo: {n} hand servos"
    return ET.tostring(root, encoding="unicode")


def set_tip_pad(xml, pad, hand="sharpa"):
    """The scene's MJCF text with soft pads on the five fingertip geoms: pad = (solref time constant, solimp dmin, dmax,
    width, torsional friction); condim 4 (a contact takes the larger condim, so the tool's contacts with the table keep
    3) and solmix 100 (a contact mixes its two geoms' solref and solimp by solmix: the pad's win)."""
    t, d0, d1, w, tor = pad
    root = ET.fromstring(xml)
    tips = set(hand_meta(hand)["tips"])
    seen = set()
    for b in root.find("worldbody").iter():
        if b.get("name") not in tips:
            continue
        for g in b.findall("geom"):
            if g.get("class") == "sharpa_visual" or (int(g.get("contype") or 0) & 1) == 0:
                continue
            g.set("solref", f"{t} 1")
            g.set("solimp", f"{d0} {d1} {w} 0.5 2")
            g.set("condim", "4")
            g.set("solmix", "100")
            f = (g.get("friction") or "1 0.005 0.0001").split()
            g.set("friction", f"{f[0]} {tor} {f[2] if len(f) > 2 else 0.0001}")
            seen.add(b.get("name"))
    assert seen == tips, f"set_tip_pad: no contact shape on {tips - seen}"
    return ET.tostring(root, encoding="unicode")


def set_friction(xml, rest, tip, hand="sharpa"):
    """The scene's MJCF text with sliding friction tip on the five fingertip bodies' geoms and rest on all others (MuJoCo
    gives a contact the larger value of its two geoms)."""
    root = ET.fromstring(xml)
    tips = set(hand_meta(hand)["tips"])
    seen = set()
    for b in root.find("worldbody").iter():
        for g in b.findall("geom"):
            if g.get("class") in ("sharpa_self", "sharpa_enclose") and g.get("contype") in (None, "0") or \
                    g.get("contype") == "0" and g.get("name", "").endswith(("_c", "_e")):   # shapes only in explicit
                continue                                                                  # (frictionless) self pairs
            on = b.get("name") in tips
            if on and g.get("class") != "sharpa_visual":
                seen.add(b.get("name"))
            g.set("friction", f"{tip if on else rest} 0.005 0.0001")
    assert seen == tips, f"fingertips without a contact shape: {tips - seen}"
    return ET.tostring(root, encoding="unicode")


def set_obj_condim(xml, condim, torsion, rolling):
    """The scene's MJCF text with the object geoms (obj, obj_*) at this contact dimension and torsional friction, at condim
    6 also this rolling friction (a contact takes the larger of its two geoms' condim and friction values)."""
    root = ET.fromstring(xml)
    n = 0
    for g in root.iter("geom"):
        nm = g.get("name") or ""
        if nm == "obj" or nm.startswith("obj_"):       # the L-peg's long arm is "obj", its short arm "obj_b"
            g.set("condim", str(condim))
            f = (g.get("friction") or "1 0.005 0.0001").split()
            roll = rolling if condim == 6 else f[2] if len(f) > 2 else 0.0001
            g.set("friction", f"{f[0]} {torsion} {roll}")
            n += 1
    assert n > 0, "set_obj_condim: no obj_ geoms"
    return ET.tostring(root, encoding="unicode")


def p2p_table(xml):
    """The scene's MJCF text with Play2Perfect's table (a box, P2P_TABLE) in place of the endless plane."""
    root = ET.fromstring(xml)
    g = next(g for g in root.iter("geom") if g.get("name") == "table")
    assert g.get("type") == "plane"
    g.set("type", "box")
    g.set("size", " ".join(map(str, P2P_TABLE)))
    g.set("pos", f"0 0 {-P2P_TABLE[2]}")
    return ET.tostring(root, encoding="unicode")


@dataclasses.dataclass(frozen=True)
class SceneSpec:
    """Typed specification for scene.compose (replaces 34-arg plumbing across compose / _compose_sharpa / _finish)."""
    half: float = 0.03
    mass: float = 0.1
    mu: float = 1.0
    timestep: float = 0.002
    iterations: int = 50
    self_collide: bool = False
    kp_lin: float = 20000.0
    kv_lin: float = 800.0
    kp_rot: float = 400.0
    kv_rot: float = 20.0
    lin_range: tuple = (0.35, 0.35, 0.5)
    rot_range: tuple = (0.8, 0.8, 1.6)
    obj_first: bool = False
    shape: str = "box"
    half_y: float = 0.0
    half_z: float = 0.0
    arm: str = ""
    arm_x: float = -1.1
    arm_z: float = 0.0
    cone: str = "elliptic"
    obj_solimp: str = ""
    hand: str = "shadow"
    arm_table: bool = False
    visual: bool = False
    p2p: object = None
    nativeccd: bool = False
    self_pairs: str = ""
    self_margin: float = 0.0
    hand_shapes: str = "fit"
    hand_proxy: bool = True
    hand_fine: bool = False
    hand_contact: str = ""
    self_contact: str = ""
    hand_margin: float = 0.0
    hand_pad: float = 0.0
    lpeg: object = None


def compose(spec=None, **kw):
    """MJCF text of the scene. Accepts a SceneSpec or keyword overrides (all SceneSpec fields).

    shape="lpeg" with lpeg=dict(la, w, lb, h): the L-peg (lpeg_body). self_pairs (Sharpa only): explicit hand-hand
    contact pairs (sharpa_self_pairs). nativeccd: MuJoCo's native CCD on (box-box and the cylinder pairs by GJK/EPA
    in both simulators); off (default): box-box by the separating-axis routine, but MuJoCo C then collides cylinder
    pairs with libccd while the engine always uses native CCD for them. shape="p2p" with p2p=p2p_bounds(pool):
    Play2Perfect's handle-and-head object body (p2p_body) at the pool's largest sizes, whose per-world sizes the
    engine sets. The base joints are named base_<x|y|z|rx|ry|rz>, their servos base_a<...>, the object body, joint
    and geom `obj`, the palm site `grasp_site` (from the published model). With arm="iiwa14" the hand sits on the
    flange of a KUKA iiwa 14 (joints joint1..7, servos actuator1..7) in place of the servo base. hand: "shadow"
    (Menagerie's right Shadow hand) or "sharpa" (Play2Perfect's left Sharpa hand). visual: the same scene with the
    visual meshes of the Sharpa and the arm and their collision shapes hidden (for drawing; state layout unchanged)."""
    s = SceneSpec(**kw) if spec is None else (dataclasses.replace(spec, **kw) if kw else spec)
    assert s.hand in HANDS, s.hand
    if s.hand != "shadow":
        return _compose_sharpa(s)
    assert not s.self_pairs and s.hand_shapes == "fit" and not s.hand_contact and not s.self_contact and not s.hand_margin and not s.hand_pad, \
        "self_pairs, hand_shapes, hand_contact, self_contact: the Sharpa hand only"
    root = ET.parse(HAND_XML).getroot()
    comp = root.find("compiler")
    comp.attrib.pop("meshdir", None)
    opt = root.find("option")
    opt.set("timestep", str(s.timestep))
    opt.set("integrator", "implicitfast")
    opt.set("iterations", str(s.iterations))
    opt.set("cone", s.cone)                             # the published hand: elliptic (with impratio 10)
    opt.set("ls_iterations", "20")
    if not s.nativeccd:   # box-box through the separating-axis routine in both simulators
        ET.SubElement(opt, "flag", nativeccd="disable")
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
                g.set("conaffinity", "1" if s.self_collide else "0")
            g.set("rgba", "0.85 0.6 0.35 1")
            g.set("group", "0")
    wb.remove(hand)
    return _finish(root, wb, hand, (FLANGE, "1 0 0 0"), MOUNT_QUAT, s)


def _finish(root, wb, hand, mount, floating_quat, s):
    """The parts both hands share: the arm or the servo base, the table, the object and the base servos."""
    if s.arm:
        assert s.arm == "iiwa14", s.arm
        top = add_arm(root, hand, s.arm_x, s.arm_z, mount, s.arm_table, s.visual)
    else:
        hand.set("pos", "0 0 0")
        hand.set("quat", floating_quat)
        inert = dict(pos="0 0 0", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
        top = cur = None
        for n, typ, ax in BASE:
            b = ET.Element("body", name=f"base_{n}")
            ET.SubElement(b, "joint", name=f"base_{n}", type=typ, axis=ax, damping="0", armature="0.01",
                          frictionloss="0")
            ET.SubElement(b, "inertial", **inert)
            if cur is None:
                top = b
            else:
                cur.append(b)
            cur = b
        cur.append(hand)
    wb.append(ET.fromstring('<light pos="0.3 -0.4 1.5" dir="-0.2 0.3 -1" diffuse="0.6 0.6 0.6"/>'))
    wb.append(ET.fromstring(f'<geom name="table" type="plane" size="1 1 0.05" friction="{s.mu} 0.005 0.0001" '
                            f'contype="0" conaffinity="{7 if s.arm_table else 3}" rgba="0.75 0.77 0.8 1"/>'))
    wb.append(top)
    # obj_first: the cube's free joint leads the state (qpos 0:7), as NablaPO's world model requires
    if s.shape == "p2p":
        assert s.p2p is not None and not s.obj_first, "shape p2p: needs p2p bounds, not with obj_first"
        wb.append(ET.fromstring(p2p_body(s.p2p, s.mu, s.obj_solimp)))
        return _actuators(root, s)
    if s.shape == "lpeg":
        assert s.lpeg is not None and not s.obj_first, "shape lpeg: needs the peg's sizes, not with obj_first"
        wb.append(ET.fromstring(lpeg_body(s.lpeg, s.mass, s.mu, s.obj_solimp)))
        return _actuators(root, s)
    geom, rest_z = obj_geom(s.shape, s.half, s.half_y, s.half_z)
    (wb.append if not s.obj_first else (lambda el: wb.insert(0, el)))(ET.fromstring(
        f'<body name="obj" pos="0 0 {rest_z}"><freejoint name="obj"/><geom name="obj" {geom} '
        f'mass="{s.mass}" condim="3" friction="{s.mu} 0.005 0.0001" contype="2" '
        f'conaffinity="1" rgba="0.2 0.5 0.85 1"'
        + obj_contact(s.obj_solimp) + '/></body>'))
    return _actuators(root, s)


def _actuators(root, s):
    act = root.find("actuator")
    for (n, typ, _), r in zip(() if s.arm else BASE, tuple(s.lin_range) + tuple(s.rot_range)):
        lin = typ == "slide"
        lo = 0.0 if n == "z" else -r                  # the base origin stays above the table
        ET.SubElement(act, "position", name=f"base_a{n}", joint=f"base_{n}", kp=str(s.kp_lin if lin else s.kp_rot),
                      kv=str(s.kv_lin if lin else s.kv_rot), ctrlrange=f"{lo} {r}",
                      forcerange="-10000 10000")
    return ET.tostring(root, encoding="unicode")


def layout(m, hand=None):
    """Index tables of the compiled scene (a mujoco.MjModel): joints, actuators, bodies, and for each actuator the
    joints its servo reads (the J0 servos read a tendon, the sum of two joints). hand: which of HANDS; not given: the Shadow
    or the Sharpa W01, by their body names (the W02's are the W01's)."""
    import mujoco
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    read = geom.act_read_matrix(m)
    oj = jid("obj")
    pad = {j for j in range(m.njnt) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("pad")}
    hand_q = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if j != oj and j not in pad], np.int32)
    hand_v = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if j != oj and j not in pad], np.int32)
    hand = hand or ("sharpa" if bid("left_index_DP") >= 0 else "shadow")
    meta = dict(tips=TIPS, tip_offset=TIP_OFFSET) if hand == "shadow" else hand_meta(hand)   # the tips and their pad offsets
    tips, tip_offset = meta["tips"], meta["tip_offset"]
    per_tip = dict(tip_offsets=np.array(meta["tip_offsets"], np.float32)) if "tip_offsets" in meta else {}
    assert min(bid(t) for t in tips) >= 0, f"not the {hand} hand's scene"
    arm = jid(ARM_JOINTS[0]) >= 0                      # base_q, base_act: the arm's joints and servos, or the base's
    base_j = ARM_JOINTS if arm else [f"base_{n}" for n, _, _ in BASE]
    base_act = [names.index(n) for n in (ARM_ACTS if arm else [f"base_a{n}" for n, _, _ in BASE])]
    return dict(names=names, read=read, obj_q=int(m.jnt_qposadr[oj]), obj_v=int(m.jnt_dofadr[oj]), hand_q=hand_q,
                hand_v=hand_v, base_q=np.array([m.jnt_qposadr[jid(n)] for n in base_j], np.int32), arm=arm,
                base_act=np.array(base_act, np.int32), obj_body=bid("obj"), tip_bodies=[bid(t) for t in tips],
                tip_offset=np.array(tip_offset, np.float32), hand=hand, **per_tip,
                palm_site=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site"),
                joint_names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)])


def rest(m, L):
    """At qpos0: the palm site and the palm's outward normal in the world (the base is at the origin)."""
    import mujoco
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return np.array(d.site_xpos[L["palm_site"]]), np.array(d.site_xmat[L["palm_site"]]).reshape(3, 3)


def pose0(m, L):
    """The start pose before noise: qpos0 with the four fingers bent a little and the thumb opposed."""
    return geom.finger_pose0(m, L["joint_names"], L["hand"])


def arm_home(m, L, q0, pos, mat, pose=None):
    """Arm joint angles that put the palm site at pos with orientation mat (3, 3), by least squares inside the joint
    limits from several starts, or only from pose where given (its arm configuration is then kept). Returns the angles, the position error (m) and the orientation error (rad)."""
    import mujoco
    from scipy.optimize import least_squares
    d = mujoco.MjData(m)
    qa, site = L["base_q"], L["palm_site"]
    lim = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM_JOINTS])
    mid = np.array([0.0, 0.6, 0.0, -1.6, 0.0, 0.9, 0.0])

    def fk(x):
        d.qpos[:] = q0
        d.qpos[qa] = x
        mujoco.mj_kinematics(m, d)
        return np.array(d.site_xpos[site]), np.array(d.site_xmat[site]).reshape(3, 3)

    def res(x, seed):
        p, R = fk(x)
        return np.concatenate([p - pos, 0.2 * (R - mat).ravel(), 1e-3 * (x - seed)])
    best = None
    for s2 in (1.0, -1.0) if pose is None else (1.0,):
        for s7 in (0.0, 1.57, -1.57, 3.0, -3.0) if pose is None else (0.0,):
            seed = (mid * np.array([1, s2, 1, s2, 1, s2, 1]) + np.array([0, 0, 0, 0, 0, 0, s7]) if pose is None
                    else np.array(pose))
            seed = np.clip(seed, lim[:, 0] + 0.15, lim[:, 1] - 0.15)
            r = least_squares(res, seed, args=(seed,), bounds=(lim[:, 0] + 0.1, lim[:, 1] - 0.1))
            p, R = fk(r.x)
            ep = float(np.linalg.norm(p - pos))
            er = float(geom.rot_angle(R, mat))
            margin = float(np.min(np.minimum(r.x - lim[:, 0], lim[:, 1] - r.x)))
            score = (round(ep + 0.1 * er, 4), -margin)
            if best is None or score < best[0]:
                best = (score, r.x, ep, er)
    return best[1].astype(np.float32), best[2], best[3]


def palm_down():
    """Orientation of the palm site in the scene without an arm (fingers along +x, palm down)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(compose())
    return rest(m, layout(m))[1]


def palm_up():
    """Orientation of the palm site turned face up (rotated 180 deg about the fingers' x-axis)."""
    return np.diag([1.0, -1.0, -1.0]) @ palm_down()


def cup_fingers(m, L, cmd):
    """Servo targets of the Sharpa hand for (finger MCP, finger PIP/DIP, thumb CMC, thumb MCP/IP), rad."""
    u = np.zeros(m.nu, np.float64)
    for i, n in enumerate(L["names"]):
        if "thumb" in n:
            u[i] = cmd[2] if n.endswith("CMC_FE") else cmd[3] if n.endswith(("MCP_FE", "IP")) else 0.0
        elif n.endswith("MCP_FE"):
            u[i] = cmd[0]
        elif n.endswith(("PIP", "DIP")):
            u[i] = cmd[1] * (1.0 if n.endswith("PIP") else 0.7)
    return np.clip(u, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])


def settle_cup(m, L, x=-0.05, z=0.30, half=0.0335):
    """Find an open palm-up cup pose that stably holds a ball of radius `half` in MuJoCo C, plus a slightly more
    open receiving pose for catching."""
    import mujoco
    q_up = pose0(m, L).astype(np.float64)
    mat_up = palm_up()
    a, ep, er = arm_home(m, L, q_up, np.array([x, 0.0, z]), mat_up)
    assert ep < 2e-3 and er < 2e-2, f"no palm-up arm pose reaches ({x}, 0, {z}): {ep:.4f} m, {er:.4f} rad"
    q_up[L["base_q"]] = a
    base_set = set(L["base_act"].tolist())
    # Ordered from most open to snuggest so we pick the cleanest open cup on the first hit
    cands = [(0.3, 0.4, 0.7, 0.2), (0.4, 0.5, 0.8, 0.3), (0.4, 0.6, 0.9, 0.4),
             (0.5, 0.6, 1.0, 0.4), (0.6, 0.7, 1.1, 0.4), (0.6, 0.8, 1.2, 0.4),
             (0.8, 0.8, 1.3, 0.4)]
    d = mujoco.MjData(m)
    n_step = max(int(round(0.8 / m.opt.timestep)), 100)
    chosen = None
    for cmd in cands:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q_up
        u = cup_fingers(m, L, cmd)
        for i, n in enumerate(L["names"]):
            j = int(m.actuator_trnid[i, 0])
            if i not in base_set and not n.startswith("pad"):
                d.qpos[m.jnt_qposadr[j]] = u[i]
        u[L["base_act"]] = (L["read"] @ d.qpos)[L["base_act"]]
        d.ctrl[:] = u
        mujoco.mj_kinematics(m, d)
        ps = d.site_xpos[L["palm_site"]].copy()
        d.qpos[L["obj_q"]:L["obj_q"] + 7] = [ps[0], ps[1], ps[2] + half + 0.025, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_step(m, d, n_step)
        op = d.qpos[L["obj_q"]:L["obj_q"] + 3].copy()
        pp = d.site_xpos[L["palm_site"]].copy()
        pR = d.site_xmat[L["palm_site"]].reshape(3, 3).copy()
        dist = float(np.linalg.norm(op - pp))
        vel = float(np.linalg.norm(d.qvel[L["obj_v"]:L["obj_v"] + 3]))
        if dist < 0.09 and vel < 0.03 and op[2] > half + 0.05:
            chosen = dict(
                q_cup=d.qpos.astype(np.float32), u_cup=u.astype(np.float32),
                palm_p=pp.astype(np.float32), palm_R=pR.astype(np.float32),
                ball_local=(pR.T @ (op - pp)).astype(np.float32),
                palm_up_local=(pR.T @ np.array([0.0, 0.0, 1.0])).astype(np.float32),
                cmd=list(cmd), dist=dist, home=dict(q=a.tolist(), pos_err=ep, rot_err=er),
            )
            break
    assert chosen is not None, "settle_cup: no candidate finger cup held the ball stably"
    # Slightly more open receiving cup for incoming catch starts
    q_open = q_up.copy()
    u_open = cup_fingers(m, L, (0.2, 0.25, 0.55, 0.1))
    for i, n in enumerate(L["names"]):
        j = int(m.actuator_trnid[i, 0])
        if i not in base_set and not n.startswith("pad"):
            q_open[m.jnt_qposadr[j]] = u_open[i]
    u_open[L["base_act"]] = (L["read"] @ q_open)[L["base_act"]]
    chosen["q_open"] = q_open.astype(np.float32)
    chosen["u_open"] = u_open.astype(np.float32)
    return chosen
