"""The scene: MuJoCo Menagerie's right Shadow hand (assets/shadow_right_hand.xml, Apache-2.0, commit 526cc49) palm
down on a six-joint servo base (three slides, three hinges), a table plane and one free box.

Changes to the published hand, all on the collision side, so that every contact pair is a box, capsule or sphere
against the box or the plane (the engine's exact routines, no convex iteration):
- the visual meshes and their assets are removed (no files are needed);
- the two fingertip meshes become capsules of about the same size;
- the forearm, the wrist and the knuckle hubs (a mesh and cylinders) do not collide;
- hand parts do not collide with each other unless self_collide is set.
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HAND_XML = Path(__file__).parent / "assets" / "shadow_right_hand.xml"
# Play2Perfect's left Sharpa hand, converted by tools/sharpa_mjcf.py (primitive collision shapes, its servo gains);
# sharpa/ also holds the visual meshes of the hand and of the arm (drawing only, visual=True)
SHARPA_XML = Path(__file__).parent / "assets" / "sharpa_left_hand.xml"
SHARPA_META = Path(__file__).parent / "assets" / "sharpa_left_hand.json"
MESH_DIR = Path(__file__).parent / "assets" / "sharpa"
HANDS = ("shadow", "sharpa")
ARM_TABLE_LINKS = ("link3", "link4", "link5", "link6", "link7")   # links whose spheres touch the table (arm_table)
ARM_XML = Path(__file__).parent / "assets" / "iiwa14.xml"   # MuJoCo Menagerie's KUKA LBR iiwa 14
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
ARM_ACTS = tuple(f"actuator{i}" for i in range(1, 8))
FLANGE = "0 0 0.045"                    # the arm's attachment site in link7; the hand's forearm starts there
LYING = "0.70710678 0 0.70710678 0"     # geom frame with its z axis along the body's x axis
SHAPES = ("box", "sphere", "capsule", "cylinder", "roll", "p2p", "lpeg")
BASE = (("x", "slide", "1 0 0"), ("y", "slide", "0 1 0"), ("z", "slide", "0 0 1"), ("rx", "hinge", "1 0 0"),
        ("ry", "hinge", "0 1 0"), ("rz", "hinge", "0 0 1"))
TIPS = ("rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal")
TIP_OFFSET = (0.0, 0.0, 0.02)          # a point near the pad of each distal link, in its frame
MOUNT_QUAT = "0.70710678 0 0.70710678 0"  # hand frame in the base frame: fingers along +x, palm down
FINGER_TIP = dict(type="capsule", size="0.0075 0.009", pos="0 0 0.0135")
THUMB_TIP = dict(type="capsule", size="0.0095 0.011", pos="0 0 0.0155")
NO_COLLIDE = ("rh_forearm", "rh_wrist", "rh_ffknuckle", "rh_mfknuckle", "rh_rfknuckle", "rh_lfknuckle")


def obj_geom(shape, half, half_y=0.0, half_z=0.0):
    """The object's geom attributes and the height of its centre when it rests on the table. box: half extents
    (half, half_y, half_z); sphere: radius half; capsule: radius half, lying along x with a cylinder part of half
    length half_z; cylinder: radius half and half height half_z, standing; roll: the same cylinder lying along x.
    A zero half_y or half_z means half."""
    hy, hz = half_y or half, half_z or half
    assert shape in SHAPES, shape
    if shape == "box":
        return f'type="box" size="{half} {hy} {hz}"', hz
    if shape == "sphere":
        return f'type="sphere" size="{half}"', half
    if shape == "capsule":
        return f'type="capsule" size="{half} {hz}" quat="{LYING}"', half
    if shape == "cylinder":
        return f'type="cylinder" size="{half} {hz}"', hz
    return f'type="cylinder" size="{half} {hz}" quat="{LYING}"', half


def parse_sizes(text):
    """Box half extents of several objects, "30x30x30+40x30x15" (mm, one object per '+'), as (K, 3) in metres."""
    s = np.array([[float(v) for v in t.split("x")] for t in text.split("+")], np.float32) * 1e-3
    assert s.ndim == 2 and s.shape[1] == 3 and (s > 0).all(), text
    return s


def box_inertia(mass, size):
    """Principal moments of a uniform box of half extents size (..., 3) about its centre, in its own axes."""
    x, y, z = size[..., 0] ** 2, size[..., 1] ** 2, size[..., 2] ** 2
    return mass / 3.0 * np.stack([y + z, x + z, x + y], -1)


def sized_models(m, sizes, mass, inertia=True):
    """Copies of the compiled scene whose object box has each of the half extents sizes (K, 3), with the box's own
    inertia (inertia=False: the scene's) and MuJoCo's derived constants (the models MuJoCo C steps for the worlds of
    a build with per-world sizes). The scene must have been compiled with a cube, so that the object's inertial
    frame is its body frame."""
    import copy
    import mujoco
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj")
    b = int(m.geom_bodyid[g])
    assert np.allclose(m.body_iquat[b], [1, 0, 0, 0]) and np.allclose(m.body_ipos[b], 0)
    out = []
    for s in np.asarray(sizes, np.float64):
        mk = copy.deepcopy(m)
        mk.geom_size[g] = s
        mk.geom_rbound[g] = float(np.linalg.norm(s))
        mk.geom_aabb[g] = np.concatenate([np.zeros(3), s])
        if inertia:
            mk.body_mass[b] = mass
            mk.body_inertia[b] = box_inertia(mass, s)
        mujoco.mj_setConst(mk, mujoco.MjData(mk))
        out.append(mk)
    return out


P2P_GEOMS = ("obj_handle", "obj_hcyl", "obj_head")   # handle cuboid, handle cylinder (lying along x), head cuboid
# the build's centre of mass along x: off the body origin, so that MuJoCo does not compile the body as "simple"
# (sameframe), which forbids changing body_ipos per world copy; the engine's per-world offset is relative to it
P2P_IPOS0 = 1e-3


def p2p_bounds(P):
    """The largest sizes of a Play2Perfect pool (handplay.p2p_objects.pool): handle box half extents, handle cylinder
    radius and half length (None without cylinder handles), head half extents, the largest head centre, the largest
    mass (for the build model's inertial)."""
    cyl = P["cyl_size"][P["cyl"]].max(0) if P["cyl"].any() else None
    box = P["box"][~P["cyl"]].max(0) if (~P["cyl"]).any() else np.full(3, 0.01)
    head = P["head"][P["head_on"]].max(0) if P["head_on"].any() else np.full(3, 0.01)
    return dict(box=tuple(float(x) for x in box), cyl=None if cyl is None else tuple(float(x) for x in cyl),
                head=tuple(float(x) for x in head), head_x=float(P["head_x"].max()), mass=float(P["mass"].max()))


def p2p_geoms(bounds):
    """The object geom names of a scene built with these bounds, in the engine's per-world block order."""
    return tuple(g for g in P2P_GEOMS if g != "obj_hcyl" or bounds["cyl"] is not None)


def lpeg_boxes(la, w, lb, h, grow=0.0):
    """The L-peg's two boxes in its body frame: [(centre, half extents)], the long arm along x (full length la, width
    w) centred on the origin and the short arm sticking out lb along +y at its +x end, both of height h. grow widens
    every box by this much on each side in x and y (the socket's hole at clearance grow)."""
    return [((0.0, 0.0, 0.0), (la / 2 + grow, w / 2 + grow, h / 2)),
            ((la / 2 - w / 2, w / 2 + lb / 2, 0.0), (w / 2 + grow, lb / 2 + grow, h / 2))]


def lpeg_body(lp, mass, mu, obj_solimp=""):
    """The L-peg body (two boxes, lpeg_boxes; mass split by volume) standing on the table, as the cube's."""
    att = f'condim="3" friction="{mu} 0.005 0.0001" contype="2" conaffinity="1"' + obj_contact(obj_solimp)
    boxes = lpeg_boxes(lp["la"], lp["w"], lp["lb"], lp["h"])
    vol = [8 * hx * hy * hz for _, (hx, hy, hz) in boxes]
    g = "".join(f'<geom name="{n}" type="box" size="{hx} {hy} {hz}" pos="{cx} {cy} {cz}" mass="{mass * v / sum(vol)}" '
                f'{att} rgba="0.2 0.5 0.85 1"/>'
                for n, ((cx, cy, cz), (hx, hy, hz)), v in zip(("obj", "obj_b"), boxes, vol))
    return f'<body name="obj" pos="0 0 {lp["h"] / 2}"><freejoint name="obj"/>{g}</body>'


def socket_boxes(lp, clear, depth, wall):
    """The socket for the L-peg standing at the origin (identity orientation): the solid around an L-shaped hole that is
    the peg's footprint widened by clear on every side, depth high on the table, walls wall thick, as five boxes
    [(centre, half extents)]: four walls round the hole's bounding box and the block in the L's notch."""
    la, w, lb, c, t = lp["la"], lp["w"], lp["lb"], clear, wall
    xlo, xhi, ylo, yhi = -la / 2 - c, la / 2 + c, -w / 2 - c, w / 2 + lb + c
    rects = [(xlo - t, xhi + t, ylo - t, ylo), (xlo - t, xhi + t, yhi, yhi + t), (xlo - t, xlo, ylo, yhi),
             (xhi, xhi + t, ylo, yhi), (xlo, la / 2 - w - c, w / 2 + c, yhi)]
    return [(((x0 + x1) / 2, (y0 + y1) / 2, depth / 2), ((x1 - x0) / 2, (y1 - y0) / 2, depth / 2))
            for x0, x1, y0, y1 in rects]


def add_socket(xml, lp, clear, depth, wall, at, mu, arm_table=False):
    """The scene's MJCF text with the socket (socket_boxes) at `at` (x, y) on the table: static boxes named socket0..4
    that collide with the hand and the object as the table does."""
    root = ET.fromstring(xml)
    wb = root.find("worldbody")
    i = list(wb).index(next(g for g in wb.iter("geom") if g.get("name") == "table"))
    for k, ((cx, cy, cz), (hx, hy, hz)) in enumerate(socket_boxes(lp, clear, depth, wall)):
        wb.insert(i + 1 + k, ET.fromstring(
            f'<geom name="socket{k}" type="box" size="{hx} {hy} {hz}" pos="{cx + at[0]} {cy + at[1]} {cz}" '
            f'friction="{mu} 0.005 0.0001" contype="0" conaffinity="{7 if arm_table else 3}" rgba="0.45 0.5 0.55 1"/>'))
    return ET.tostring(root, encoding="unicode")


def lively_solref(e, tc=0.012):
    """MuJoCo direct solref string (-stiffness, -damping) for restitution e and contact duration tc (s)."""
    z = -np.log(e) / np.hypot(np.pi, np.log(e))
    w = np.pi / tc / np.sqrt(1.0 - z * z)
    return f"{-w * w:.6g} {-2.0 * z * w:.6g}"


def add_wall(xml, wall_x, e=0.75, tc=0.012, mu=0.6, arm_table=False):
    """Add a vertical rebound wall whose front face lies at x = wall_x (priority 2 so wall-ball uses lively bounce
    while hand-ball keeps the object's soft-onset contact)."""
    root = ET.fromstring(xml)
    wb = root.find("worldbody")
    i = list(wb).index(next(g for g in wb.iter("geom") if g.get("name") == "table"))
    sr = lively_solref(e, tc)
    wb.insert(i + 1, ET.fromstring(
        f'<geom name="wall" type="box" size="0.05 0.6 0.6" pos="{wall_x + 0.05:.6g} 0 0.6" '
        f'friction="{mu} 0.005 0.0001" contype="0" conaffinity="{7 if arm_table else 3}" '
        f'priority="2" solimp="0 0.99 0.003 0.5 2" solref="{sr}" rgba="0.35 0.45 0.6 0.6"/>'))
    return ET.tostring(root, encoding="unicode")


def obj_contact(spec):
    """The object geoms' contact attributes from "SOLIMP[;SOLREF[;SOLMIX]]" (HandplayConfig.obj_solimp, obj_solref and
    obj_solmix, joined by env.py): priority 1, so that every contact of the object takes them, the hand's and the
    table's alike (friction and condim too); with SOLMIX, solmix instead (solref/solimp mixed SOLMIX : 1 towards the
    object's, friction and condim by the equal-priority rule)."""
    if not spec:
        return ""
    si, _, rest = spec.partition(";")
    sr, _, sm = rest.partition(";")
    return ((f' solmix="{sm}"' if sm else ' priority="1"') + (f' solimp="{si.replace(",", " ")}"' if si else "")
            + (f' solref="{sr.replace(",", " ")}"' if sr else ""))


def p2p_body(b, mu, obj_solimp=""):
    """The handle-and-head object body at the bounds' sizes: explicit inertial at (P2P_IPOS0, 0, 0) in the body's axes
    (identity orientation, as the engine's per-world inertia needs), every geom colliding with the hand and the table (as the cube)."""
    att = f'condim="3" friction="{mu} 0.005 0.0001" contype="2" conaffinity="1"' + obj_contact(obj_solimp)
    hz = max(b["box"][2], b["head"][2], b["cyl"][0] if b["cyl"] else 0.0)
    g = [f'<geom name="obj_handle" type="box" size="{b["box"][0]} {b["box"][1]} {b["box"][2]}" {att} '
         'rgba="0.55 0.27 0.07 1"/>']
    if b["cyl"] is not None:
        # capsule (bounds["capsule"]): Play2Perfect's own collision shape for these handles; the same radius and
        # half length (of the cylindrical part), as the Isaac Sim URDF importer makes from the cylinder
        typ = "capsule" if b.get("capsule") else "cylinder"
        g.append(f'<geom name="obj_hcyl" type="{typ}" size="{b["cyl"][0]} {b["cyl"][1]}" quat="{LYING}" {att} '
                 'rgba="0.55 0.27 0.07 1"/>')
    g.append(f'<geom name="obj_head" type="box" size="{b["head"][0]} {b["head"][1]} {b["head"][2]}" '
             f'pos="{b["head_x"]} 0 0" {att} rgba="0.5 0.5 0.5 1"/>')
    m = b["mass"]
    return (f'<body name="obj" pos="0 0 {hz}"><freejoint name="obj"/>'
            f'<inertial pos="{P2P_IPOS0} 0 0" mass="{m}" diaginertia="{m * 1e-3} {m * 1e-3} {m * 1e-3}"/>' + "".join(g) + '</body>')


def p2p_block(P, geoms, dtype=np.float32):
    """Per pool object, the engine's object_size block (N, 7 K) for the scene's object geoms (size, centre, on)
    and the body_inertial row (N, 7): mass, principal moments, centre-of-mass offset from the build's
    (com_x - P2P_IPOS0, 0, 0)."""
    N = len(P["mass"])
    blk = []
    for gname in geoms:
        if gname == "obj_handle":
            size, pos, on = P["box"], np.zeros((N, 3)), ~P["cyl"]
        elif gname == "obj_hcyl":
            size = np.concatenate([P["cyl_size"], np.zeros((N, 1))], 1)
            pos, on = np.zeros((N, 3)), P["cyl"]
        else:
            size, on = P["head"], P["head_on"]
            pos = np.stack([P["head_x"], np.zeros(N), np.zeros(N)], 1)
        blk.append((size, pos, on))
    mx = {g: (s[o].max(0) if o.any() else None) for g, (s, _, o) in zip(geoms, blk)}
    rows = []
    for gname, (size, pos, on) in zip(geoms, blk):
        # a geom that is off keeps the largest size (inside the build's bounds) and centre 0
        fill = mx[gname] if mx[gname] is not None else np.full(3, 0.01)
        size = np.where(on[:, None], size, fill[None])
        pos = np.where(on[:, None], pos, 0.0)
        rows.append(np.concatenate([size, pos, on[:, None].astype(np.float64)], 1))
    inert = np.concatenate([P["mass"][:, None], P["inertia"], P["com_x"][:, None] - P2P_IPOS0, np.zeros((N, 2))], 1)
    return np.concatenate(rows, 1).astype(dtype), inert.astype(dtype)


def p2p_model(m, P, k):
    """A copy of the compiled p2p scene (built at the pool's bounds) with pool object k: its geom sizes and head centre,
    the geoms it lacks switched off (contype and conaffinity 0), its mass, moments and centre of mass, and MuJoCo's
    derived constants (the model MuJoCo C steps for a world with object k)."""
    import copy
    import mujoco
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    b = int(m.geom_bodyid[gid("obj_handle")])
    mk = copy.deepcopy(m)

    def put(g, size, half, pos, on):
        mk.geom_size[g] = size
        mk.geom_rbound[g] = float(np.linalg.norm(half))
        mk.geom_aabb[g] = np.concatenate([np.zeros(3), half])
        mk.geom_pos[g] = pos
        if not on:
            mk.geom_contype[g] = mk.geom_conaffinity[g] = 0
    put(gid("obj_handle"), P["box"][k], P["box"][k], [0, 0, 0], not P["cyl"][k])
    if gid("obj_hcyl") >= 0:
        r, hl = P["cyl_size"][k]
        cap = m.geom_type[gid("obj_hcyl")] == mujoco.mjtGeom.mjGEOM_CAPSULE
        put(gid("obj_hcyl"), [r, hl, 0.0], [r, r, hl + r if cap else hl], [0, 0, 0], bool(P["cyl"][k]))
    else:
        assert not P["cyl"][k], "a cylinder-handle object in a scene without the cylinder geom"
    put(gid("obj_head"), P["head"][k], P["head"][k], [P["head_x"][k], 0, 0], bool(P["head_on"][k]))
    mk.body_mass[b] = P["mass"][k]
    mk.body_inertia[b] = P["inertia"][k]
    mk.body_ipos[b] = [P["com_x"][k], 0, 0]
    mk.body_iquat[b] = [1, 0, 0, 0]
    # the body's BVH (bvh_aabb) was compiled with the build's geoms (the head at head_x_max): MuJoCo's midphase would
    # prune this object's real head contacts with multi-geom bodies (the palm); all geom pairs are tested instead
    mk.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    # MuJoCo C with its native CCD (its default): the scene disables it for the engine's build (box-box by separating
    # axes, which C's native box-box matches), but C would then collide the cylinder pairs with libccd, while the
    # engine uses native CCD for them (objcheck23/25: with native CCD on, C matches the engine to its own floor)
    mk.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    mujoco.mj_setConst(mk, mujoco.MjData(mk))
    return mk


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


def arm_inertia(xml, hand_z, seed=None):
    """The arm's block (7, 7) of the mass matrix at the start pose (palm down, hand_z above the table centre), and
    that pose's joint angles (seed: arm_home's)."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    L = layout(m)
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


def set_tip_pad(xml, pad):
    """The scene's MJCF text with soft pads on the five fingertip geoms: pad = (solref time constant, solimp dmin, dmax,
    width, torsional friction); condim 4 (a contact takes the larger condim, so the tool's contacts with the table keep
    3) and solmix 100 (a contact mixes its two geoms' solref and solimp by solmix: the pad's win)."""
    t, d0, d1, w, tor = pad
    root = ET.fromstring(xml)
    tips = set(json.loads(SHARPA_META.read_text())["tips"])
    n = 0
    for b in root.find("worldbody").iter():
        if b.get("name") not in tips:
            continue
        for g in b.findall("geom"):
            if g.get("class") == "sharpa_visual":
                continue
            g.set("solref", f"{t} 1")
            g.set("solimp", f"{d0} {d1} {w} 0.5 2")
            g.set("condim", "4")
            g.set("solmix", "100")
            f = (g.get("friction") or "1 0.005 0.0001").split()
            g.set("friction", f"{f[0]} {tor} {f[2] if len(f) > 2 else 0.0001}")
            n += 1
    assert n == 5, f"set_tip_pad: {n} fingertip geoms"
    return ET.tostring(root, encoding="unicode")


def set_friction(xml, rest, tip):
    """The scene's MJCF text with sliding friction tip on the five fingertip bodies' geoms and rest on all others (MuJoCo
    gives a contact the larger value of its two geoms)."""
    root = ET.fromstring(xml)
    tips = set(json.loads(SHARPA_META.read_text())["tips"])
    n = 0
    for b in root.find("worldbody").iter():
        for g in b.findall("geom"):
            if g.get("class") in ("sharpa_self", "sharpa_enclose") and g.get("contype") in (None, "0") or \
                    g.get("contype") == "0" and g.get("name", "").endswith(("_c", "_e")):   # shapes only in explicit
                continue                                                                  # (frictionless) self pairs
            on = b.get("name") in tips
            n += on and g.get("class") != "sharpa_visual"
            g.set("friction", f"{tip if on else rest} 0.005 0.0001")
    assert n == 5, f"{n} fingertip geoms"
    return ET.tostring(root, encoding="unicode")


def set_obj_condim(xml, condim, torsion):
    """The scene's MJCF text with the object geoms (obj, obj_*) at this contact dimension and torsional friction (a contact
    takes the larger of its two geoms' condim and friction values)."""
    root = ET.fromstring(xml)
    n = 0
    for g in root.iter("geom"):
        nm = g.get("name") or ""
        if nm == "obj" or nm.startswith("obj_"):       # the L-peg's long arm is "obj", its short arm "obj_b"
            g.set("condim", str(condim))
            f = (g.get("friction") or "1 0.005 0.0001").split()
            g.set("friction", f"{f[0]} {torsion} {f[2] if len(f) > 2 else 0.0001}")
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


def compose(half=0.03, mass=0.1, mu=1.0, timestep=0.002, iterations=50, self_collide=False, kp_lin=20000.0,
            kv_lin=800.0, kp_rot=400.0, kv_rot=20.0, lin_range=(0.35, 0.35, 0.5), rot_range=(0.8, 0.8, 1.6),
            obj_first=False, shape="box", half_y=0.0, half_z=0.0, arm="", arm_x=-1.1, arm_z=0.0, cone="elliptic",
            obj_solimp="", hand="shadow", arm_table=False, visual=False, p2p=None, nativeccd=False, self_pairs="",
            self_margin=0.0, hand_shapes="fit", hand_contact="", self_contact="", hand_margin=0.0, hand_pad=0.0, lpeg=None):
    """MJCF text of the scene. shape="lpeg" with lpeg=dict(la, w, lb, h): the L-peg (lpeg_body). self_pairs (Sharpa only): explicit hand-hand contact pairs (sharpa_self_pairs). nativeccd: MuJoCo's native CCD on (box-box and the cylinder pairs by GJK/EPA in both
    simulators); off (default): box-box by the separating-axis routine, but MuJoCo C then collides cylinder pairs
    with libccd while the engine always uses native CCD for them. shape="p2p" with p2p=p2p_bounds(pool): Play2Perfect's handle-and-head object body
    (p2p_body) at the pool's largest sizes, whose per-world sizes the engine sets. The base joints are named base_<x|y|z|rx|ry|rz>, their servos base_a<...>, the object
    body, joint and geom `obj`, the palm site `grasp_site` (from the published model). With arm="iiwa14" the hand
    sits on the flange of a KUKA iiwa 14 (joints joint1..7, servos actuator1..7) in place of the servo base.
    hand: "shadow" (Menagerie's right Shadow hand) or "sharpa" (Play2Perfect's left Sharpa hand). visual: the same
    scene with the visual meshes of the Sharpa and the arm and their collision shapes hidden (for drawing; the
    state layout is the same)."""
    assert hand in HANDS, hand
    if hand == "sharpa":
        return _compose_sharpa(half, mass, mu, timestep, iterations, self_collide, kp_lin, kv_lin, kp_rot, kv_rot,
                               lin_range, rot_range, obj_first, shape, half_y, half_z, arm, arm_x, arm_z, cone,
                               obj_solimp, arm_table, visual, p2p, nativeccd, self_pairs, self_margin, hand_shapes,
                               hand_contact, self_contact, hand_margin, hand_pad, lpeg)
    assert not self_pairs and hand_shapes == "fit" and not hand_contact and not self_contact and not hand_margin and not hand_pad, \
        "self_pairs, hand_shapes, hand_contact, self_contact: the Sharpa hand only"
    root = ET.parse(HAND_XML).getroot()
    comp = root.find("compiler")
    comp.attrib.pop("meshdir", None)
    opt = root.find("option")
    opt.set("timestep", str(timestep))
    opt.set("integrator", "implicitfast")
    opt.set("iterations", str(iterations))
    opt.set("cone", cone)                             # the published hand: elliptic (with impratio 10)
    opt.set("ls_iterations", "20")
    if not nativeccd:   # box-box through the separating-axis routine in both simulators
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
                g.set("conaffinity", "1" if self_collide else "0")
            g.set("rgba", "0.85 0.6 0.35 1")
            g.set("group", "0")
    wb.remove(hand)
    return _finish(root, wb, hand, (FLANGE, "1 0 0 0"), MOUNT_QUAT, mu, kp_lin, kv_lin, kp_rot, kv_rot, lin_range,
                   rot_range, obj_first, shape, half, half_y, half_z, mass, arm, arm_x, arm_z, obj_solimp, arm_table,
                   visual, p2p, lpeg)


def _sharpa_mod(root):
    """Diagnostics only (the gradient check's bisection of the Sharpa model): HP_SHARPA_MOD, comma separated: nokv (the
    hand servos without velocity gain), noforce (without force limits), armature=X and damping=X (every hand joint).
    The integrator is set later: HP_SHARPA_MOD=euler there. Unset: the model as published."""
    import os
    mods = [x for x in os.environ.get("HP_SHARPA_MOD", "").split(",") if x]
    for m in mods:
        k, _, v = m.partition("=")
        for el in root.iter():
            if k == "nokv" and el.tag == "position":
                el.attrib.pop("kv", None)
            elif k == "noforce" and el.tag == "position":
                el.attrib.pop("forcerange", None)
                el.set("forcelimited", "false")
            elif k in ("armature", "damping") and el.tag == "joint":
                el.set(k, v)


# Hand-hand contacts of the Sharpa (task.self_pairs), as explicit pairs of its collision shapes, so that only the pairs
# that can meet are tested (self_collide=True instead turns on all 126 pairs, including ones that overlap in the open
# hand). Chosen from the visual meshes' overlaps on recorded frames of both policies (tools/selfgeom.py): the ring
# and pinky crossing, the thumb through the four fingers, thumb and fingertips into the palm and the pinky metacarpal.
# Left out: the pairs Play2Perfect filters (palm-thumb metacarpal, palm-proximal phalanges, pinky MC-pinky PP, thumb
# MC-thumb PP: they touch across the two-joint knuckles), jointed pairs, and the side-by-side index-middle and
# middle-ring pairs (their side-to-side joints move +-2 deg; meshes overlap there by at most 2.4 mm).
# Frictionless (condim 1): one constraint row per contact, and fingers slide past each other. self_margin: the pairs'
# contact margin; MuJoCo holds the shapes about that far apart, so soft-contact sag does not show as overlap.
SELF_PAIR_ATTR = dict(condim="1", solref="0.005 1", solimp="0.5 0.99 0.0001", margin="0", gap="0")




def sharpa_enclosing():
    """The shapes that enclose each Sharpa link's visual meshes: the <body>_e geoms of sharpa_left_hand.xml (class
    sharpa_enclose, fitted by tools/sharpa_mjcf.py), {body: dict(type, size, pos and quat | fromto)} in the body frame."""
    import xml.etree.ElementTree as ET
    out = {}
    for b in ET.parse(SHARPA_XML).getroot().iter("body"):
        for g in b.findall("geom"):
            if g.get("class") == "sharpa_enclose":
                v = lambda k: [float(x) for x in g.get(k).split()]
                out[b.get("name")] = dict(type=g.get("type"), size=v("size"),
                                          **(dict(pos=v("pos"), quat=v("quat")) if g.get("type") == "box"
                                             else dict(fromto=v("fromto"))))
    return out


def sharpa_self_pairs(mode):
    """(geom1, geom2) names of the hand-hand pairs. p2p: the fitted collision shapes (<body>_c), ring against pinky and
    the thumb against the rest. env: side-by-side fingers (every phalanx against the neighbour's but the proximal pair)
    by their side slabs (<body>_s), the proximal pairs, the palm against the pinky's knuckle and the pinky's metacarpal
    against the ring's knuckle by trimmed shapes (<body>_p, _k, _v, _c), the thumb (with its knuckle link) against the fingers,
    the palm and the pinky's metacarpal, and the fingers' MP and DP against the palm, by the shapes that enclose each
    link's visual meshes (<body>_e); both in sharpa_left_hand.xml."""
    assert mode in ("p2p", "env"), f"self_pairs={mode!r}: 'p2p' or 'env'"
    L = lambda f, p: f"left_{f}_{p}"
    F, PH = ("index", "middle", "ring", "pinky"), ("PP", "MP", "DP")
    c, e = (lambda b: f"{b}_c"), ((lambda b: f"{b}_e") if mode == "env" else (lambda b: f"{b}_c"))
    thumb = ("MC", "PP", "DP") + (("MCP_VL",) if mode == "env" else ())
    if mode == "env":    # side-by-side fingers, every phalanx against every phalanx of the neighbour but the proximal
        # pair, by their side slabs (<body>_s: the enclosing box at part of its height; the proximal phalanges sit
        # 1.7-2.2 mm apart in the open hand, where every box or capsule that encloses them already touches)
        s_ = lambda b: f"{b}_s"
        out = [(s_(L(f1, a)), s_(L(f2, b))) for f1, f2 in (("index", "middle"), ("middle", "ring"), ("ring", "pinky"))
               for a in PH for b in PH if (a, b) != ("PP", "PP")]
        # the pairs that sit within a millimetre or two in the open hand, by trimmed shapes (sharpa_mjcf.py): the
        # proximal phalanges side by side, the palm against the pinky's knuckle, the pinky's metacarpal against the
        # ring's knuckle
        out += [(L("index", "PP") + "_p", L("middle", "PP") + "_p"), (L("middle", "PP") + "_p", L("ring", "PP") + "_p"),
                (L("ring", "PP") + "_c", L("pinky", "PP") + "_c"), ("left_hand_C_MC_k", "left_pinky_MCP_VL_v"),
                ("left_pinky_MC_c", "left_ring_MCP_VL_v")]
    else:
        out = [(c(L("ring", a)), c(L("pinky", b))) for a in PH for b in PH]
    out += [(e(L("thumb", t)), e(L(f, p))) for t in thumb for f in F for p in PH]
    out += [(e(L("thumb", t)), e(x)) for t in ("PP", "DP") for x in ("left_hand_C_MC", "left_pinky_MC")]
    out += [(e(L(f, p)), e("left_hand_C_MC")) for f in F for p in ("MP", "DP")]
    out += [(e(L(f, p)), e("left_pinky_MC")) for f in ("ring", "pinky") for p in ("MP", "DP")]
    return out


def _compose_sharpa(half, mass, mu, timestep, iterations, self_collide, kp_lin, kv_lin, kp_rot, kv_rot, lin_range,
                    rot_range, obj_first, shape, half_y, half_z, arm, arm_x, arm_z, cone, obj_solimp, arm_table, visual,
                    p2p=None, nativeccd=False, self_pairs="", self_margin=0.0, hand_shapes="fit", hand_contact="",
                    self_contact="", hand_margin=0.0, hand_pad=0.0, lpeg=None):
    meta = json.loads(SHARPA_META.read_text())
    root = ET.parse(SHARPA_XML).getroot()
    _sharpa_mod(root)
    comp = root.find("compiler")
    comp.attrib.pop("meshdir", None)
    opt = root.find("option")
    opt.set("timestep", str(timestep))
    import os
    opt.set("integrator", "Euler" if "euler" in os.environ.get("HP_SHARPA_MOD", "").split(",") else "implicitfast")
    opt.set("iterations", str(iterations))
    opt.set("cone", cone)
    opt.set("ls_iterations", "20")
    if not nativeccd:
        ET.SubElement(opt, "flag", nativeccd="disable")
    asset = root.find("asset")
    for el in asset.findall("mesh"):
        if el.get("file") is None:                     # a convex hull given by its points (<body>_hull): kept
            continue
        if visual:
            el.set("file", str(MESH_DIR / el.get("file")))
        else:                                          # the visual meshes: drawing only
            asset.remove(el)
    if len(asset) == 0:
        root.remove(asset)
    wb = root.find("worldbody")
    hand = wb.find("body")
    assert hand.get("name") == meta["root"]
    for body in hand.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("class") == "sharpa_visual":
                if not visual:
                    body.remove(g)
                continue
            if g.get("class") in ("sharpa_enclose", "sharpa_self"):   # in no contact (but the explicit pairs) unless
                continue                                               # hand_shapes=enclose (below: the enclosing ones)
            g.set("contype", "1")                     # hand: collides with the object and the table
            g.set("conaffinity", "1" if self_collide else "0")
            g.set("rgba", "0.85 0.6 0.35 1")
            g.set("group", "3" if visual else "0")
    assert hand_shapes in ("fit", "enclose"), f"hand_shapes={hand_shapes!r}: 'fit' or 'enclose'"
    # shapes that enclose each link's visual meshes (<body>_e, class sharpa_enclose: in no contact). Unused (no env
    # pairs, hand_shapes=fit), they and their class leave the model, so it stays the model without them. hand_shapes=
    # enclose: they are the hand's contact shapes with the object and the table (the fitted <body>_c then touch nothing
    # but the explicit side-by-side pairs); fit: they serve only the self pairs
    enc = hand_shapes == "enclose"
    if self_pairs == "env" or enc:
        for body in hand.iter("body"):
            for g in body.findall("geom"):
                if g.get("class") == "sharpa_enclose" and enc:
                    g.attrib.update({"contype": "1", "conaffinity": "1" if self_collide else "0",
                                     "group": "3" if visual else "0", "rgba": "0.85 0.6 0.35 1"})
                elif g.get("name") == f"{body.get('name')}_c" and enc:
                    g.attrib.update(contype="0", conaffinity="0", group="4")
    else:
        for body in hand.iter("body"):
            for g in body.findall("geom"):
                if g.get("class") == "sharpa_enclose":
                    body.remove(g)
        for d in root.iter("default"):
            for k in list(d):
                if k.tag == "default" and k.get("class") == "sharpa_enclose":
                    d.remove(k)
    if self_pairs != "env":     # the side slabs (<body>_s, class sharpa_self) serve only the env pairs
        for body in hand.iter("body"):
            for g in body.findall("geom"):
                if g.get("class") == "sharpa_self":
                    body.remove(g)
        for d in root.iter("default"):
            for k in list(d):
                if k.tag == "default" and k.get("class") == "sharpa_self":
                    d.remove(k)
    if hand_pad > 0:            # the hand's contacts with the object and the table by copies of the enclosing shapes
        assert enc, "hand_pad needs hand_shapes=enclose"    # hand_pad (m) larger all round (<body>_w); the explicit self
        for body in hand.iter("body"):                      # pairs keep <body>_e, which then touch nothing else
            for g in list(body.findall("geom")):
                if g.get("class") != "sharpa_enclose":
                    continue
                w = ET.Element("geom", dict(g.attrib))
                w.set("name", g.get("name")[:-2] + "_w")
                sz = [float(x) for x in g.get("size").split()]
                if g.get("type") == "box":
                    sz = [x + hand_pad for x in sz]
                else:
                    assert g.get("type") in ("capsule", "sphere"), g.get("type")
                    sz[0] += hand_pad
                w.set("size", " ".join(f"{x:.6g}" for x in sz))
                g.attrib.update(contype="0", conaffinity="0", group="4")
                body.insert(list(body).index(g) + 1, w)
    if hand_margin > 0:         # the hand's contacts with the object and the table start hand_margin (m) before touch: the
        for g in hand.iter("geom"):     # soft contact's give happens in that gap, not in the shapes (that enclose the meshes)
            if g.get("contype") == "1":
                g.set("margin", f"{hand_margin:g}")
    if hand_contact:            # every contact of the hand (with the object and the table) takes the hand's solimp/solref
        si, _, sr = hand_contact.partition(";")
        for g in hand.iter("geom"):
            g.set("priority", "2")
            if si:
                g.set("solimp", si.replace(",", " "))
            if sr:
                g.set("solref", sr.replace(",", " "))
    if self_pairs:
        con = root.find("contact")
        if con is None:
            con = ET.SubElement(root, "contact")
        for g1, g2 in sharpa_self_pairs(self_pairs):
            at = SELF_PAIR_ATTR | dict(margin=f"{self_margin:g}")
            si, _, sr = self_contact.partition(";")
            at.update({k: v.replace(",", " ") for k, v in (("solimp", si), ("solref", sr)) if v})
            ET.SubElement(con, "pair", geom1=g1, geom2=g2, **at)
    # The engine reads its tendon-actuator table without checking that there is one: with no tendon actuator (the
    # Sharpa has none, the Shadow four) k_post reads address 0 (round a16, compute-sanitizer). A fixed tendon on an
    # inert pad joint with one weak servo avoids it; env.py gives that servo no action (dscale 0). Ported from 70d7a3f.
    ten = root.find("tendon")
    if ten is None:
        ten = ET.SubElement(root, "tendon")
    fx = ET.SubElement(ten, "fixed", name="pad_t")
    ET.SubElement(fx, "joint", joint="pad0", coef="1")
    ET.SubElement(root.find("actuator"), "position", name="pad_ta", tendon="pad_t", kp="1", ctrlrange="-0.001 0.001")
    wb.remove(hand)
    # Inert slide joints (no shape, no force, gravity compensated) bring the model to 36 DoF, as every Shadow scene
    # (the size tested to run). The first carries that tendon. layout() leaves them out of the policy's inputs.
    nv = 22 + (7 if arm else 6) + 6
    for k in range(max(1, 36 - nv)):
        b = ET.SubElement(wb, "body", name=f"pad{k}", pos=f"0 0 {-0.5 - 0.1 * k}", gravcomp="1")
        ET.SubElement(b, "joint", name=f"pad{k}", type="slide", axis="0 0 1", damping="1", armature="0.01")
        ET.SubElement(b, "inertial", pos="0 0 0", mass="0.01", diaginertia="1e-5 1e-5 1e-5")
    return _finish(root, wb, hand, (meta["mount_pos"], meta["mount_quat"]), meta["floating_quat"], mu, kp_lin, kv_lin,
                   kp_rot, kv_rot, lin_range, rot_range, obj_first, shape, half, half_y, half_z, mass, arm, arm_x,
                   arm_z, obj_solimp, arm_table, visual, p2p, lpeg)


def _finish(root, wb, hand, mount, floating_quat, mu, kp_lin, kv_lin, kp_rot, kv_rot, lin_range, rot_range, obj_first,
            shape, half, half_y, half_z, mass, arm, arm_x, arm_z, obj_solimp, arm_table, visual, p2p=None, lpeg=None):
    """The parts both hands share: the arm or the servo base, the table, the object and the base servos."""
    if arm:
        assert arm == "iiwa14", arm
        top = add_arm(root, hand, arm_x, arm_z, mount, arm_table, visual)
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
    wb.append(ET.fromstring(f'<geom name="table" type="plane" size="1 1 0.05" friction="{mu} 0.005 0.0001" '
                            f'contype="0" conaffinity="{7 if arm_table else 3}" rgba="0.75 0.77 0.8 1"/>'))
    wb.append(top)
    # obj_first: the cube's free joint leads the state (qpos 0:7), as NablaPO's world model requires
    if shape == "p2p":
        assert p2p is not None and not obj_first, "shape p2p: needs p2p bounds, not with obj_first"
        wb.append(ET.fromstring(p2p_body(p2p, mu, obj_solimp)))
        return _actuators(root, arm, kp_lin, kv_lin, kp_rot, kv_rot, lin_range, rot_range)
    if shape == "lpeg":
        assert lpeg is not None and not obj_first, "shape lpeg: needs the peg's sizes, not with obj_first"
        wb.append(ET.fromstring(lpeg_body(lpeg, mass, mu, obj_solimp)))
        return _actuators(root, arm, kp_lin, kv_lin, kp_rot, kv_rot, lin_range, rot_range)
    geom, rest_z = obj_geom(shape, half, half_y, half_z)
    (wb.append if not obj_first else (lambda el: wb.insert(0, el)))(ET.fromstring(
        f'<body name="obj" pos="0 0 {rest_z}"><freejoint name="obj"/><geom name="obj" {geom} '
        f'mass="{mass}" condim="3" friction="{mu} 0.005 0.0001" contype="2" '
        f'conaffinity="1" rgba="0.2 0.5 0.85 1"'
        + obj_contact(obj_solimp) + '/></body>'))
    return _actuators(root, arm, kp_lin, kv_lin, kp_rot, kv_rot, lin_range, rot_range)


def _actuators(root, arm, kp_lin, kv_lin, kp_rot, kv_rot, lin_range, rot_range):
    act = root.find("actuator")
    for (n, typ, _), r in zip(() if arm else BASE, tuple(lin_range) + tuple(rot_range)):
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
    pad = {j for j in range(m.njnt) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("pad")}
    hand_q = np.array([m.jnt_qposadr[j] for j in range(m.njnt) if j != oj and j not in pad], np.int32)
    hand_v = np.array([m.jnt_dofadr[j] for j in range(m.njnt) if j != oj and j not in pad], np.int32)
    sharpa = bid("left_index_DP") >= 0                 # which hand: the tips and their pad offsets
    tips = json.loads(SHARPA_META.read_text())["tips"] if sharpa else TIPS
    tip_offset = json.loads(SHARPA_META.read_text())["tip_offset"] if sharpa else TIP_OFFSET
    arm = jid(ARM_JOINTS[0]) >= 0                      # base_q, base_act: the arm's joints and servos, or the base's
    base_j = ARM_JOINTS if arm else [f"base_{n}" for n, _, _ in BASE]
    base_act = [names.index(n) for n in (ARM_ACTS if arm else [f"base_a{n}" for n, _, _ in BASE])]
    return dict(names=names, read=read, obj_q=int(m.jnt_qposadr[oj]), obj_v=int(m.jnt_dofadr[oj]), hand_q=hand_q,
                hand_v=hand_v, base_q=np.array([m.jnt_qposadr[jid(n)] for n in base_j], np.int32), arm=arm,
                base_act=np.array(base_act, np.int32), obj_body=bid("obj"), tip_bodies=[bid(t) for t in tips],
                tip_offset=np.array(tip_offset, np.float32), hand="sharpa" if sharpa else "shadow",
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
    q = np.array(m.qpos0, np.float32)
    for j in range(m.njnt):
        a, name = int(m.jnt_qposadr[j]), L["joint_names"][j]
        if L["hand"] == "shadow":
            if name.endswith("J3") and name[3:5] in ("FF", "MF", "RF", "LF"):
                q[a] = 0.3
            if name == "rh_THJ4":
                q[a] = 1.0
        else:
            if name.endswith("_MCP_FE") and "thumb" not in name:
                q[a] = 0.3
            if name == "left_1_thumb_CMC_FE":
                q[a] = 0.6
    return q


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
            er = float(np.arccos(np.clip((np.trace(R.T @ mat) - 1) / 2, -1, 1)))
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
