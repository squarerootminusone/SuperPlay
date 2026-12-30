"""The Unitree G1's upper body with a Sharpa hand on each wrist, at a table with one object: the robot of two-hand play
(task.robot=g1).

The G1 is Menagerie's unitree_g1/g1_mjlab.xml (bimanual.G1_XML: capsule and sphere collision shapes, visual meshes
dropped) trimmed to what play on a table uses: the pelvis welded to the world (no free joint, no servo base), no legs,
and the waist locked (its three joints removed). Pelvis, waist and torso are then jointless bodies, which the engine's
converter fuses into the world, and so are the hands' root bodies into the wrists. Left are the two seven-joint arms:
14 arm dofs + 2 x 22 finger dofs + 6 of the object = 64 dofs, and 1 + 14 + 2 x 22 + 1 = 60 bodies once fused, inside
the engine's 64-dof, 64-body path.

The hands are the port's own Sharpa: the hand of the floating-hand scene (scene.compose(hand="sharpa") with the task's
hand settings: contact shapes, explicit self pairs, pads, servos, friction), the left one as Play2Perfect's and the
right one its mirror image (bimanual.mirror_bodies; its names without "left_", then prefixed "right_"), mounted where
the G1's rubber hands were (bimanual.WRIST_MOUNT).

The frame is the one-arm scene's: the table top's centre is the origin, x points away from the robot, z up. The pelvis
sits robot_x behind it and robot_z above the top.

Contacts (contype / conaffinity bits):
- 1: the robot's contact shapes (arm links and hands) touch the object and the table (conaffinity 3), not each other;
- 2: the object;
- 16 / 32: shapes of the left half (contype 16, conaffinity 32) against the right half's (32, 16): with cross="tips"
  the palms, the fingertips and the forearms' wrist links, with "all" every robot shape, with "none" nothing;
- the torso, pelvis and head shapes (now part of the world) touch the object only (contype 0, conaffinity 2), so a
  box can be held against the chest; the arms pass through them.
No gravity compensation: the arm servos hold arms, hands and object within the G1's torque limits (G1_GAINS)."""
import copy
import functools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from handplay import bimanual, geom, scene

SIDES = ("left", "right")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
WAIST = ("waist_yaw", "waist_roll", "waist_pitch")
# mjlab / NablaPO knees-bent standing pose and crisp foot / limit contact defaults (g1_base=free)
LEG_Q0 = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363}
MJLAB_OMEGA = 10.0 * 2.0 * np.pi
MJLAB_SOLREF = "0.02 1"
MJLAB_SOLIMP = "0.9 0.95 0.001 0.5 2"
TABLE_SLAB_HZ = 0.02                     # g1_base=free: 4 cm thick tabletop slab (open underneath for toes & knees)
# the table: half extents (m); its top's centre is the origin
TABLE = dict(half_x=0.15, half_y=0.50, half_z=0.38)
# pelvis 0.15 m behind the table's near edge, 3.3 cm above its top (as the standing G1 at a 0.76 m table), the locked
# torso leaning forward 20 deg: the arms (0.45 m from shoulder to palm) then reach the whole table at goal heights
# (tools/build_g1_reach_map.py: 1-4% of the table area unreached at 0.15-0.4 m above it; without the lean 10-30%)
ROBOT_X, ROBOT_Z, LEAN = -0.30, 0.033, 0.35
ROBOT_X_FREE = -0.25                     # g1_base=free: toes 4.1 cm under 4 cm tabletop, CoM centered, shoulders within 2 cm of welded
PELVIS_H = 0.793                         # the standing G1's pelvis height (g1_mjlab.xml)
FLOOR_Z = ROBOT_Z - PELVIS_H             # -0.760 m below the table top (origin z = 0)
# SET IN STONE: exact human neutral wrist mount (-pi/2 rad about forearm +x, mirrored on right).
# In left_wrist_yaw_link at q=0: palm_normal = -y (inward), thumb = +z (up), fingers = +x (forward),
# matching the real Unitree G1 rubber hand so +-90 deg wrist_roll reaches both palm-down and palm-up
# cleanly inside G1's +-113 deg wrist_roll range. Do not change.
MOUNT_ROLL = -np.pi / 2
RIM, RIM_T = 0.02, 0.01                  # a 2 cm rim, 1 cm thick, round the table (no rolling friction:
                                         # a ball let go anywhere would roll off a bare table)
HOME = {"left": (-0.08, 0.24, 0.30), "right": (-0.08, -0.24, 0.30)}   # palms at the start: above any object
HOME_ELBOW_DOWN = {"left": (0.05, 0.24, 0.30), "right": (0.05, -0.24, 0.30)}
# the start pose of the arms before the palms are placed (hoiscript's G1_POSE)
POSE = {"shoulder_pitch": -0.45, "left_shoulder_roll": 0.15, "right_shoulder_roll": -0.15, "elbow": 1.0}
# natural human elbow-down IK seed (elbows 13-17 cm below shoulders, wrist_roll pre-rotated near palm_down under -pi/2)
POSE_ELBOW_DOWN = {"shoulder_pitch": 0.0, "left_shoulder_roll": 0.25, "right_shoulder_roll": -0.25,
                   "shoulder_yaw": 0.0, "elbow": -0.30, "left_wrist_roll": 1.40, "right_wrist_roll": -1.40,
                   "wrist_pitch": 0.0, "wrist_yaw": 0.0}
CROSS_BODIES = ("hand_C_MC", "_DP", "wrist_yaw_link", "wrist_pitch_link")   # cross="tips": these bodies' shapes


def arm_joints(side):
    return [f"{side}_{n}_joint" for n in ARM]


def leg_joints(side):
    return [f"{side}_{n}_joint" for n in LEG]


def waist_joints():
    return [f"{n}_joint" for n in WAIST]


def body_joints():
    """The 15 lower-body and waist joints of the free-base G1 (left leg, right leg, waist)."""
    return leg_joints("left") + leg_joints("right") + waist_joints()


def _is_leg_body(name):
    return any(k in (name or "") for k in ("hip", "knee", "ankle"))


def _is_foot_geom(name):
    return "_foot" in (name or "")


def _leg_gains(joint, preset="mjlab"):
    """(kp, kv, armature, lim, widen_ctrlrange) for a leg or waist joint."""
    _, kp, kv, arma, lim = bimanual._gains(joint, preset="default", arm_kp=1.0)
    if preset == "mjlab":
        kp = arma * MJLAB_OMEGA ** 2
        kv = 4.0 * arma * MJLAB_OMEGA
        return kp, kv, arma, lim, True
    assert preset == "default", preset
    return kp, kv, arma, lim, False


def hand_prefix(side):
    """The hand's actuator name prefix in the composed model."""
    return "a_left_" if side == "left" else "right_a_"


def palm_site(side):
    return "grasp_site" if side == "left" else "right_grasp_site"


def tip_bodies(side, hand="sharpa"):
    tips = scene.hand_meta(hand)["tips"]
    return tips if side == "left" else ["right_" + t[len("left_"):] for t in tips]


def hand_root(side, hand="sharpa"):
    r = scene.hand_meta(hand)["root"]
    return r if side == "left" else "right_" + r[len("left_"):]


def _hand_parts(hand_xml, hand="sharpa"):
    """The left hand of a floating-hand scene's MJCF: (top-level default elements, hand body, its actuators, its
    explicit contact pairs, the option element)."""
    root = ET.fromstring(hand_xml)
    meta = scene.hand_meta(hand)
    hbody = next(b for b in root.iter("body") if b.get("name") == meta["root"])
    acts = [a for a in root.find("actuator") if a.get("joint") and not a.get("joint").startswith(("base_", "pad"))]
    con = root.find("contact")
    pairs = [p for p in (con if con is not None else []) if p.tag == "pair"]
    defaults = list(root.find("default")) if root.find("default") is not None else []
    return defaults, copy.deepcopy(hbody), [copy.deepcopy(a) for a in acts], [copy.deepcopy(p) for p in pairs], root.find("option")


def _mirrored_parts(defaults, hand, acts, pairs):
    """The right hand: the left one's parts with names without "left_", mirrored through the hand's own y = 0
    (MjSpec), then every name, class, joint and geom reference prefixed "right_"."""
    import mujoco
    mini = ET.Element("mujoco", model="hand")
    ET.SubElement(mini, "compiler", angle="radian")   # without it MjSpec reads the joint ranges as degrees
    if defaults:
        d = ET.SubElement(mini, "default")
        d.extend(copy.deepcopy(defaults))
    wb = ET.SubElement(mini, "worldbody")
    h = copy.deepcopy(hand)
    h.set("pos", "0 0 0")
    h.set("quat", "1 0 0 0")
    wb.append(h)
    a = ET.SubElement(mini, "actuator")
    a.extend(copy.deepcopy(acts))
    if pairs:
        c = ET.SubElement(mini, "contact")
        c.extend(copy.deepcopy(pairs))
    text = ET.tostring(mini, encoding="unicode").replace('"left_', '"').replace('"a_left_', '"a_')
    sp = mujoco.MjSpec.from_string(text)
    bimanual.mirror_bodies(sp, [b for b in sp.bodies if b.name != "world"])
    r = ET.fromstring(sp.to_xml())
    hand2 = r.find("worldbody").find("body")
    bimanual._prefix(hand2, "right_")
    for el in hand2.iter():
        if el.get("class"):
            el.set("class", "right_" + el.get("class"))
        if el.get("childclass"):
            el.set("childclass", "right_" + el.get("childclass"))
    defs = [bimanual._renamed_default(x) for x in (r.find("default") if r.find("default") is not None else [])]
    acts2 = []
    for x in (r.find("actuator") if r.find("actuator") is not None else []):
        x = copy.deepcopy(x)
        x.set("name", "right_" + x.get("name"))
        x.set("joint", "right_" + x.get("joint"))
        if x.get("class"):
            x.set("class", "right_" + x.get("class"))
        acts2.append(x)
    pairs2 = []
    for x in (r.find("contact") if r.find("contact") is not None else []):
        if x.tag != "pair":
            continue
        x = copy.deepcopy(x)
        for k in ("geom1", "geom2", "name"):
            if x.get(k):
                x.set(k, "right_" + x.get(k))
        if x.get("class"):
            x.set("class", "right_" + x.get("class"))
        pairs2.append(x)
    return defs, hand2, acts2, pairs2


def _strip(root, lean=0.0):
    """g1_mjlab.xml without visuals, sensors, camera, imu site, keyframes, its contact excludes, the legs, the free
    joint and the waist joints; the torso locked leaning forward by lean (rad, about the waist's pitch axis)."""
    bimanual._strip_g1(root)
    for tag in ("keyframe", "contact"):
        for el in root.findall(tag):
            root.remove(el)
    pelvis = root.find("worldbody").find("body")
    assert pelvis.get("name") == "pelvis"
    for el in list(pelvis):
        if el.tag == "freejoint" or (el.tag == "joint" and el.get("type") == "free"):
            pelvis.remove(el)
        elif el.tag == "body" and ("hip" in el.get("name") or "knee" in el.get("name") or "ankle" in el.get("name")):
            pelvis.remove(el)
    for b in pelvis.iter("body"):
        if b.get("name") in ("waist_yaw_link", "waist_roll_link", "torso_link"):
            for j in list(b.findall("joint")):
                b.remove(j)
            if b.get("name") == "torso_link" and lean:
                assert b.get("quat") is None and b.get("euler") is None, "torso_link has its own orientation"
                b.set("quat", f"{np.cos(lean / 2):.9g} 0 {np.sin(lean / 2):.9g} 0")
    return pelvis


def _strip_free(root):
    """g1_mjlab.xml without visuals, sensors, camera, imu site and keyframes, keeping freejoint, legs, waist and its
    contact excludes."""
    bimanual._strip_g1(root)
    for el in root.findall("keyframe"):
        root.remove(el)
    pelvis = root.find("worldbody").find("body")
    assert pelvis.get("name") == "pelvis"
    return pelvis


def _geom_con_defaults(root):
    """Map default class name -> effective (contype, conaffinity) inheriting from parent <default> elements."""
    table = {}

    def walk(el, ct, ca):
        gd = el.find("geom")
        if gd is not None:
            if gd.get("contype") is not None:
                ct = int(gd.get("contype"))
            if gd.get("conaffinity") is not None:
                ca = int(gd.get("conaffinity"))
        cls = el.get("class")
        if cls:
            table[cls] = (ct, ca)
        for ch in el.findall("default"):
            walk(ch, ct, ca)

    top = root.find("default")
    if top is not None:
        walk(top, 1, 1)
    return table


def _side(name):
    return "left" if name.startswith("left_") else "right" if name.startswith("right_") else None


def build(obj_body, hand_xml, mu=0.5, table=None, robot_x=ROBOT_X, robot_z=ROBOT_Z, cross="tips", arm_kp=bimanual.ARM_KP,
          mount_roll=MOUNT_ROLL, lean=LEAN, rim=RIM, visual=False, torso_col=False, hand="sharpa", fine=False,
          arm_gains="default", base="welded", leg_gains="mjlab", floor_geom="plane"):
    """MJCF text of the G1 with two Sharpa hands at the table with one object.

    obj_body: the object's MJCF <body name="obj"> (text or element), placed by the caller's state (here on the table at
    x = 0.05). hand_xml: a floating Sharpa scene's MJCF (scene.compose(hand="sharpa", ...), after scene.set_friction)
    whose hand, servos, explicit self pairs and option element are taken over. mu: sliding friction of the G1's shapes
    and the table (the object's own comes with obj_body). table: TABLE's keys. cross: "tips", "all" or "none" (the
    module's docstring). arm_kp: the arm servos this much stiffer than G1_GAINS (kv by its root). mount_roll: the hands'
    turn about the forearm (rad). lean: the locked torso's forward lean (rad, welded base only). rim: height of the rim
    round the table (m, 1 cm thick; 0: none), which keeps a dropped ball on the table. base: "welded" (fixed upper body,
    64 dofs, bitwise legacy default) or "free" (full 29-dof legged G1 with free pelvis, 4 cm open tabletop, foot-floor,
    leg-leg and body-table contacts, 85 dofs). leg_gains: "mjlab" (NablaPO 10 Hz zeta=2 + widened ctrlrange) or
    "default" (bimanual.G1_GAINS). floor_geom: "plane" (excludes smooth hand surfaces) or "box" (allows hand-floor)."""
    assert cross in ("tips", "all", "none"), cross
    assert base in ("welded", "free"), base
    assert leg_gains in ("mjlab", "default"), leg_gains
    assert floor_geom in ("plane", "box"), floor_geom
    assert not visual, "visual meshes of the G1: not yet"
    free = base == "free"
    tb = dict(TABLE, **(table or {}))
    root = ET.parse(bimanual.G1_XML).getroot()
    pelvis = _strip_free(root) if free else _strip(root, lean)
    rx = ROBOT_X_FREE if (free and robot_x == ROBOT_X) else robot_x
    pelvis.set("pos", f"{rx} 0 {robot_z}")
    # the floating-hand scene's option (timestep, integrator, iterations, cone, impratio, nativeccd flag)
    defaults_l, hand_l, acts_l, pairs_l, opt_h = _hand_parts(hand_xml, hand=hand)
    opt = root.find("option")
    if opt is not None:
        root.remove(opt)
    root.insert(1, copy.deepcopy(opt_h))
    # the G1's own shapes: arms against the object and the table; torso, pelvis, head (and legs when free) against
    # object, table, floor, cross-leg, and arm/hand _x proxies
    for b in pelvis.iter("body"):
        name = b.get("name")
        side = _side(name)
        is_leg = free and _is_leg_body(name)
        for g in b.findall("geom"):
            g.set("group", "0")
            g.set("rgba", "0.55 0.6 0.65 1")
            g.set("friction", f"{mu} 0.005 0.0001")
            if is_leg:
                sb, ob_ = (8, 128) if side == "left" else (128, 8)
                g.set("solref", MJLAB_SOLREF)
                g.set("solimp", MJLAB_SOLIMP)
                if _is_foot_geom(g.get("name")):
                    g.set("friction", "0.6 0.005 0.0001")
                    g.set("contype", str(4 | sb))
                    g.set("conaffinity", str(ob_))
                else:
                    g.set("contype", str(64 | sb))
                    g.set("conaffinity", str(2 | ob_))
            elif side is None:
                if free:
                    g.set("solref", MJLAB_SOLREF)
                    g.set("solimp", MJLAB_SOLIMP)
                    g.set("contype", "64")
                else:
                    g.set("contype", "64" if torso_col else "0")
                g.set("conaffinity", "2")
            else:
                g.set("contype", "1")
                arm_hit = torso_col and any(k in name for k in ("shoulder_yaw", "elbow", "wrist", "hand_C_MC"))
                g.set("conaffinity", "64" if arm_hit else "0")
    # the hands
    roll = np.array([np.cos(mount_roll / 2), np.sin(mount_roll / 2), 0, 0])
    to_x = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])     # the hand's z onto the forearm's x
    q_left = bimanual.qmul(roll, to_x)
    dflt = root.find("default")
    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")
    con = root.find("contact")
    if con is None:
        con = ET.SubElement(root, "contact")
    parts = {"left": (defaults_l, hand_l, acts_l, pairs_l)}
    parts["right"] = _mirrored_parts(defaults_l, hand_l, acts_l, pairs_l)
    for side in SIDES:
        defs, hbody, acts, pairs = parts[side]
        for d in defs:
            dflt.append(d)
        wrist = next(b for b in pelvis.iter("body") if b.get("name") == f"{side}_wrist_yaw_link")
        for g in list(wrist.findall("geom")):              # the rubber hand's shapes
            wrist.remove(g)
        # g1_mjlab.xml's wrist_yaw_link inertial (0.255 kg at x=+7.1 cm) includes the removed rubber hand;
        # replace with the bare wrist-yaw flange so it isn't double-counted on top of the Sharpa hand.
        inert = wrist.find("inertial")
        if inert is not None:
            inert.set("pos", "0.02 0 0")
            inert.set("quat", "1 0 0 0")
            inert.set("mass", "0.05")
            inert.set("diaginertia", "2e-5 2e-5 2e-5")
        p = np.array(bimanual.WRIST_MOUNT) * (bimanual.S if side == "right" else 1)
        q = q_left if side == "left" else bimanual.qref(q_left)
        hbody.set("pos", " ".join(f"{x:.9g}" for x in p))
        hbody.set("quat", " ".join(f"{x:.9g}" for x in q))
        hbody.attrib.pop("gravcomp", None)
        wrist.append(hbody)
        act.extend(acts)
        con.extend(pairs)
    # cross-side contacts and torso collision on forearm/wrist/hand bodies
    # Resolve effective (contype, conaffinity) through <default> classes and MuJoCo's (1, 1) built-in default:
    # MjSpec.to_xml() omits contype="1" on mirrored right-hand geoms when it matches the default.
    con_defaults = _geom_con_defaults(root)

    meta_h = scene.hand_meta(hand)
    if hand == "sharpa":
        cross_keys = CROSS_BODIES
        torso_keys = ("shoulder_yaw", "elbow", "wrist", "hand_C_MC", "_DP")
    else:
        hb = [n[len("left_"):] if n.startswith("left_") else n for n in meta_h.get("cross_bodies", [meta_h["root"]] + meta_h["tips"])]
        cross_keys = tuple(hb) + ("wrist_yaw_link", "wrist_pitch_link")
        torso_keys = ("shoulder_yaw", "elbow", "wrist") + tuple(hb)

    def _walk_cross(body, inherited_cls):
        cur_cls = body.get("childclass") or inherited_cls
        bname = body.get("name")
        side = _side(bname)
        if side is not None and not (free and _is_leg_body(bname)):
            do_cross = cross != "none" and (cross != "tips" or any(k in bname for k in cross_keys))
            do_torso = torso_col and any(k in bname for k in torso_keys)
            if do_cross or do_torso:
                ct, ca = (16, 32) if side == "left" else (32, 16)
                proxy = any((g.get("name") or "").endswith("_x") for g in body.findall("geom"))
                for g in body.findall("geom"):
                    if proxy:                                       # (hand_proxy) only the link's one proxy shape
                        one, x = (g.get("name") or "").endswith("_x"), do_cross and not fine
                        if one:
                            g.set("contype", str(ct if x else 0))
                            g.set("conaffinity", str((ca if x else 0) | (64 if do_torso else 0)))
                        elif fine and do_cross:                     # (hand_fine) the other hand meets the link's own shapes
                            own = con_defaults.get(g.get("class") or cur_cls, (1, 1))[0]
                            g.set("contype", str(int(g.get("contype", own)) | ct))
                            g.set("conaffinity", str(ca))
                        continue
                    gcls = g.get("class") or cur_cls
                    dct, dca = con_defaults.get(gcls, (1, 1))
                    ct0 = int(g.get("contype")) if g.get("contype") is not None else dct
                    ca0 = int(g.get("conaffinity")) if g.get("conaffinity") is not None else dca
                    if ct0 == 0 and ca0 == 0:
                        continue                                    # shapes only in explicit pairs (or drawing)
                    if do_cross:
                        g.set("contype", str(ct0 | ct))
                    else:
                        g.set("contype", str(ct0))
                    ca_cur = ca0 | (ca if do_cross else 0) | (64 if do_torso else 0)
                    g.set("conaffinity", str(ca_cur))
        for ch in body.findall("body"):
            _walk_cross(ch, cur_cls)

    _walk_cross(pelvis, None)
    # the arm servos (after the hands' in the actuator list)
    for side in SIDES:
        for n in arm_joints(side):
            j = next(x for x in pelvis.iter("joint") if x.get("name") == n)
            _, kp, kv, arma, lim = bimanual._gains(n, preset=arm_gains, arm_kp=arm_kp)
            j.set("armature", str(arma))
            ET.SubElement(act, "position", name=f"A_{n}", joint=n, kp=f"{kp:g}", kv=f"{kv:g}",
                          forcerange=f"{-lim} {lim}", ctrlrange=j.get("range") or "-3.14 3.14")
    if free:
        # leg and waist servos (after the arms', keeping indices 0..57 identical to welded G1)
        for n in body_joints():
            j = next(x for x in pelvis.iter("joint") if x.get("name") == n)
            kp, kv, arma, lim, widen = _leg_gains(n, preset=leg_gains)
            j.set("armature", str(arma))
            j.set("solreflimit", MJLAB_SOLREF)
            j.set("solimplimit", MJLAB_SOLIMP)
            jlo, jhi = (float(v) for v in (j.get("range") or "-3.14 3.14").split())
            ext = (lim / kp) if widen else 0.0
            ET.SubElement(act, "position", name=f"A_{n}", joint=n, kp=f"{kp:g}", kv=f"{kv:g}",
                          forcerange=f"{-lim} {lim}", ctrlrange=f"{jlo - ext:.9g} {jhi + ext:.9g}")
    # no inert tendon servo (the one-hand scene's pad_ta, scene._compose_sharpa): the engine takes a tendon servo only on
    # a dof without a joint servo, and the G1 has none to spare (64 dofs: 14 arm and 44 finger joints, all servoed, and
    # the object's); engine m18 builds no tendon code for a model without tendons (forest_engine.tendon.applies)
    # table, light, object
    wb = root.find("worldbody")
    hx, hy, hz = tb["half_x"], tb["half_y"], tb["half_z"]
    floor_z = robot_z - PELVIS_H
    if free:
        # 4 cm thick tabletop slab open underneath so toes and bent knees tuck naturally under the near edge
        shz = TABLE_SLAB_HZ
        wb.append(ET.fromstring(f'<geom name="table" type="box" size="{hx} {hy} {shz}" pos="0 0 {-shz}" '
                                f'friction="{mu} 0.005 0.0001" solref="{MJLAB_SOLREF}" solimp="{MJLAB_SOLIMP}" '
                                f'contype="0" conaffinity="71" rgba="0.75 0.77 0.8 1"/>'))
    else:
        wb.append(ET.fromstring(f'<geom name="table" type="box" size="{hx} {hy} {hz}" pos="0 0 {-hz}" '
                                f'friction="{mu} 0.005 0.0001" contype="0" conaffinity="3" rgba="0.75 0.77 0.8 1"/>'))
    if rim > 0:
        t = RIM_T / 2
        for nm, pos, size in (("rim_far", (hx + t, 0, rim / 2), (t, hy + 2 * t, rim / 2)),
                              ("rim_near", (-hx - t, 0, rim / 2), (t, hy + 2 * t, rim / 2)),
                              ("rim_left", (0, hy + t, rim / 2), (hx, t, rim / 2)),
                              ("rim_right", (0, -hy - t, rim / 2), (hx, t, rim / 2))):
            wb.append(ET.fromstring(f'<geom name="{nm}" type="box" size="{size[0]} {size[1]} {size[2]}" '
                                    f'pos="{pos[0]} {pos[1]} {pos[2]}" friction="{mu} 0.005 0.0001" contype="0" '
                                    f'conaffinity="3" rgba="0.6 0.62 0.66 1"/>'))
    if free:
        # floor at floor_z: crisp foot-floor friction (1.0 wins over foot 0.6); plane excludes hand surfaces (bit 1) to
        # satisfy NablaEngine surface.check(), while box allows hands to touch the floor (Phase 2/5 floor pickups)
        if floor_geom == "box":
            wb.append(ET.fromstring(f'<geom name="floor" type="box" size="4 4 0.05" pos="0 0 {floor_z - 0.05}" '
                                    f'friction="1.0 0.005 0.0001" solref="{MJLAB_SOLREF}" solimp="{MJLAB_SOLIMP}" '
                                    f'contype="0" conaffinity="71" rgba="0.82 0.84 0.86 1"/>'))
        else:
            wb.append(ET.fromstring(f'<geom name="floor" type="plane" size="4 4 0.05" pos="0 0 {floor_z}" '
                                    f'friction="1.0 0.005 0.0001" solref="{MJLAB_SOLREF}" solimp="{MJLAB_SOLIMP}" '
                                    f'contype="0" conaffinity="70" rgba="0.82 0.84 0.86 1"/>'))
    else:
        # the floor the G1 stands on (its legs removed): catches a dropped object (it touches the object only)
        wb.append(ET.fromstring(f'<geom name="floor" type="plane" size="2 2 0.05" pos="0 0 {floor_z}" '
                                f'friction="{mu} 0.005 0.0001" contype="0" conaffinity="2" rgba="0.82 0.84 0.86 1"/>'))
    wb.append(ET.fromstring('<light pos="0.0 -0.6 1.8" dir="0.1 0.4 -1" diffuse="0.6 0.6 0.6"/>'))
    ob = ET.fromstring(obj_body) if isinstance(obj_body, str) else copy.deepcopy(obj_body)
    ob.set("pos", "0.05 0 0.2")
    wb.append(ob)
    return ET.tostring(root, encoding="unicode")


G1_MESH_DIR = bimanual.G1_XML.parent / "assets"  # Menagerie's unitree_g1/assets STL files (not in git; drawing only)


def add_sharpa_visuals(root, bodies, hand_vis_xml, mount=False):
    """Attach both Sharpa hands' visual meshes (reflected on the right) to the XML tree `root` / `bodies`."""
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(2, asset)
    hv = ET.fromstring(hand_vis_xml)
    vis_default = next(d for d in hv.iter("default") if d.get("class") == "sharpa_visual").find("geom").attrib
    hfiles = {m.get("name"): m for m in hv.find("asset").findall("mesh") if m.get("file")}
    hused = set()
    for b in hv.iter("body"):
        for g in b.findall("geom"):
            if g.get("class") != "sharpa_visual" or (g.get("mesh") == "sharpa_mount" and not mount):
                continue
            rgba = g.get("rgba", vis_default.get("rgba", "0.82 0.82 0.85 1"))
            p = np.array([float(x) for x in g.get("pos", "0 0 0").split()])
            q = np.array([float(x) for x in g.get("quat", "1 0 0 0").split()])
            for side in SIDES:
                nm = b.get("name") if side == "left" else "right_" + b.get("name").replace("left_", "", 1)
                tgt = bodies.get(nm)
                assert tgt is not None, f"no body {nm} for the Sharpa visual {g.get('mesh')}"
                pp, qq = (p, q) if side == "left" else (p * bimanual.S, bimanual.qref(q))
                ET.SubElement(tgt, "geom", type="mesh", mesh=f"shv_{side}_{g.get('mesh')}",
                              pos=" ".join(f"{x:.9g}" for x in pp), quat=" ".join(f"{x:.9g}" for x in qq), rgba=rgba,
                              contype="0", conaffinity="0", group="2", density="0")
            hused.add(g.get("mesh"))
    for n in sorted(hused):
        m = hfiles[n]
        sc = np.array([float(x) for x in m.get("scale", "1 1 1").split()])
        for side in SIDES:
            ET.SubElement(asset, "mesh", name=f"shv_{side}_{n}", file=m.get("file"),
                          scale=" ".join(f"{x:.9g}" for x in (sc if side == "left" else sc * bimanual.S)))
def add_visuals(xml, hand_vis_xml, mesh_dir=G1_MESH_DIR, mount=False, g1_meshes=True, hand="sharpa"):
    """For drawing only: the scene's MJCF (build's text) with the visual meshes of the G1 (Menagerie's, from mesh_dir;
    not its rubber hands; skipped if g1_meshes=False) and of both Sharpa hands (hand_vis_xml:
    scene.compose(hand="sharpa", visual=True); the right hand's meshes reflected through its y = 0 like its bodies,
    mesh scale y -1, pos (x, -y, z), quat qref), and the robot's contact shapes in group 3 (hidden). The bodies,
    joints and state layout stay the scene's. mount: the Sharpa's KUKA mount plate too (off: it pokes into the G1's
    wrist)."""
    root = ET.fromstring(xml)
    bodies = {b.get("name"): b for b in root.iter("body")}
    pelvis = bodies["pelvis"]
    if g1_meshes:
        for b in pelvis.iter("body"):                  # hide all robot contact shapes when G1 meshes are present
            for g in b.findall("geom"):
                g.set("group", "3")
        asset = root.find("asset")
        if asset is None:
            asset = ET.Element("asset")
            root.insert(2, asset)
        g1x = ET.parse(bimanual.G1_XML).getroot()
        mat = {m.get("name"): m.get("rgba") for m in g1x.find("asset").findall("material")}
        files = {m.get("name"): m.get("file") for m in g1x.find("asset").findall("mesh")}
        used = set()
        for b in g1x.iter("body"):
            tgt = bodies.get(b.get("name"))
            if tgt is None or tgt.get("name").startswith(("left_hand_", "right_hand_")):
                continue
            for g in b.findall("geom"):
                if g.get("class") != "visual" or "rubber_hand" in g.get("mesh", ""):
                    continue
                used.add(g.get("mesh"))
                ET.SubElement(tgt, "geom", type="mesh", mesh="g1v_" + g.get("mesh"), pos=g.get("pos", "0 0 0"),
                              quat=g.get("quat", "1 0 0 0"), rgba=mat.get(g.get("material", "silver"), "0.7 0.7 0.7 1"),
                              contype="0", conaffinity="0", group="2", density="0")
        for n in sorted(used):
            ET.SubElement(asset, "mesh", name="g1v_" + n, file=str(Path(mesh_dir) / files[n]))
    else:                                              # keep G1 capsule limbs visible, hide only Sharpa hand contacts
        for side in SIDES:
            hroot = bodies.get(hand_root(side, hand=hand))
            if hroot is not None:
                for b in hroot.iter("body"):
                    for g in b.findall("geom"):
                        g.set("group", "3")
    add_sharpa_visuals(root, bodies, hand_vis_xml, mount=mount)
    return ET.tostring(root, encoding="unicode")


def counts(m):
    """Bodies and dofs as the engine sees them (jointless bodies fused into their parents), and the raw model's."""
    moving = [b for b in range(1, m.nbody) if m.body_jntnum[b] > 0]
    return dict(nbody=int(m.nbody), nbody_fused=1 + len(moving), nv=int(m.nv), nu=int(m.nu), ngeom=int(m.ngeom),
                npair=int(m.npair))


def stand_qpos(m, robot_x=ROBOT_X_FREE, floor_z=FLOOR_Z, waist_pitch=0.0):
    """Standing qpos (mjlab knees-bent pose) for a free-base G1 with lowest sole capsule flush on floor_z.
    Returns (qpos, z_stand, foot_z0)."""
    import mujoco
    d = mujoco.MjData(m)
    q = m.qpos0.copy()
    rj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    assert rj >= 0, "stand_qpos: requires free-base G1 (floating_base_joint)"
    ra = int(m.jnt_qposadr[rj])
    q[ra:ra + 7] = [robot_x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    for n in body_joints():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j < 0:
            continue
        val = waist_pitch if n == "waist_pitch_joint" else next((v for k, v in LEG_Q0.items() if k in n), 0.0)
        q[m.jnt_qposadr[j]] = val
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    low = np.inf
    fids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in SIDES]
    for b in fids:
        R = d.xmat[b].reshape(3, 3)
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) == b and int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                Rg = np.zeros(9)
                mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
                ax = Rg.reshape(3, 3)[:, 2] * float(m.geom_size[g, 1])
                r = float(m.geom_size[g, 0])
                for pt in (m.geom_pos[g] + ax, m.geom_pos[g] - ax):
                    z = float((d.xpos[b] + R @ pt)[2] - r)
                    if z < low:
                        low = z
    z_stand = float(floor_z - low)
    q[ra + 2] = z_stand
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    foot_z0 = float(d.xpos[fids[0]][2])
    return q.astype(np.float32), z_stand, foot_z0


def home(m, d, palm_pos, palm_R=None, iters=80, elbow_down=False):
    """In place: the arms' joints of d (start pose POSE or POSE_ELBOW_DOWN, then damped least squares per arm) placing
    each palm site at palm_pos[side] (with orientation palm_R[side] if given, else palm down with the fingers away from
    the robot)."""
    import mujoco
    seed = POSE_ELBOW_DOWN if elbow_down else POSE
    for j in range(m.njnt):
        n = m.joint(j).name
        if bimanual._is_hand_joint(n):
            continue
        for key, val in seed.items():
            if key in n:
                # When custom palm_R is supplied with elbow_down, keep wrist_roll neutral (0.0) so palm_in/palm_up
                # don't twist past wrist_roll limits.
                if elbow_down and palm_R is not None and "wrist_roll" in key:
                    d.qpos[m.jnt_qposadr[j]] = 0.0
                else:
                    d.qpos[m.jnt_qposadr[j]] = val
    for side in SIDES:
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_joints(side)]
        dofs = [int(m.jnt_dofadr[j]) for j in jid]
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, palm_site(side))
        R = palm_R[side] if palm_R is not None else palm_down(side)
        q = bimanual.ik(m, d, dofs, site, np.asarray(palm_pos[side], float), R, iters=iters)
        d.qpos[[m.jnt_qposadr[j] for j in jid]] = q
    mujoco.mj_forward(m, d)


@functools.lru_cache(maxsize=2)
def _palm_down_cached(side):
    import mujoco
    mf = mujoco.MjModel.from_xml_string(scene.compose(hand="sharpa"))
    df = mujoco.MjData(mf)
    mujoco.mj_forward(mf, df)
    R = df.site_xmat[mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")].reshape(3, 3).copy()
    return R if side == "left" else np.diag(bimanual.S) @ R @ np.diag(bimanual.S)


def palm_down(side):
    """The palm site's orientation with the palm facing down and the fingers pointing away from the robot (+x), from
    the floating Sharpa scene at rest; the right hand's is its mirror image."""
    return _palm_down_cached(side).copy()
def palm_orient(side, roll_in_rad=0.0):
    """Palm orientation rotated inward around the forearm (+x) from palm_down by roll_in_rad:
    0 = palm down, pi/2 = palm facing inward (thumbs up), 3*pi/4 = cupped 45 deg upward, pi = palm up."""
    ang = -float(roll_in_rad) if side == "left" else float(roll_in_rad)
    return geom.rotx(ang) @ palm_down(side)
